"""PyTorch shuttlepose hit detection, ported from Badminton-hit-detection.

Run: python test_predict.py --output-video
Optional court annotation: python test_predict.py --select-court
Inference requires torch, numpy, pandas and opencv-python, NOT TensorFlow.
The original checkpoint can be converted once with --convert-tf PREFIX
--tf-python PATH_TO_PYTHON_WITH_TENSORFLOW. No training is performed.

Each model input is 14 consecutive frames with 70 normalized coordinates.
Probabilities refer to a temporal window (a hit in its last 6 frames), NOT
an exact contact instant. Results are aligned to window-end frames (+13),
as in the original postprocessing notebook. Class -1 means unavailable.
Court filtering assumes singles and a fixed camera within the clip.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
CLASSES = ["nohit", "hit_near", "hit_far"]
SEQ_LEN = 14
HIT_OVERLAY_ALPHA = 0.30
POSE_COLS = [f"{i}_{axis}" for i in range(17) for axis in ("x", "y")]
BOX_COLS = ["x1", "y1", "x2", "y2"]
FEATURE_COLS = ["ball_x", "ball_y"] + [
    f"{side}_pose{i}_{axis}"
    for side in ("near", "far") for i in range(17) for axis in ("x", "y")
]
DEFAULT_WEIGHTS = ROOT / "models" / "shuttlepose_gru.pt"


class HitGRU(nn.Module):
    """Dense(70,32)/ReLU -> 2 GRU(32) layers -> dropout -> Dense(32,3)."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Linear(70, 32)
        self.gru = nn.GRU(32, 32, num_layers=2, batch_first=True)
        self.dropout = nn.Dropout(0.4)
        self.classifier = nn.Linear(32, 3)

    def forward(self, x):
        x, _ = self.gru(torch.relu(self.embedding(x)))
        return self.classifier(self.dropout(x[:, -1]))


# Runs ONLY in a separate Python process when conversion is explicitly requested.
TF_EXPORT = r'''
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import numpy as np
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
inputs = tf.keras.Input((14, 70))
x = tf.keras.layers.Dense(32, activation='relu')(inputs)
x = tf.keras.layers.GRU(32, return_sequences=True, reset_after=True)(x)
x = tf.keras.layers.GRU(32, reset_after=True)(x)
x = tf.keras.layers.Dropout(0.4)(x)
model = tf.keras.Model(inputs, tf.keras.layers.Dense(3, activation='softmax')(x))
status = model.load_weights(sys.argv[1])
status.assert_existing_objects_matched()
status.expect_partial()  # Optimizer slots are not needed for inference.
rng = np.random.default_rng(2026)
samples = rng.random((32, 14, 70), dtype=np.float32)
samples[:4] = 0
samples[4:8, :, 36:] = 0
if len(sys.argv) > 3:
    samples = np.concatenate((samples, np.load(sys.argv[3]).astype('float32')))
weights = {f'w{i}': w for i, w in enumerate(model.get_weights())}
np.savez(sys.argv[2], **weights, reference_inputs=samples,
         reference_probs=model(samples, training=False).numpy())
'''


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def convert_checkpoint(prefix, destination, tf_python, reference_windows=None):
    prefix = Path(prefix).resolve()
    if not Path(str(prefix) + ".index").is_file():
        raise ValueError(f"TensorFlow checkpoint prefix not found: {prefix}")
    with tempfile.TemporaryDirectory(prefix="hit_gru_convert_") as tmp:
        archive = Path(tmp) / "weights.npz"
        command = [str(tf_python), "-c", TF_EXPORT, str(prefix), str(archive)]
        if reference_windows is not None and len(reference_windows):
            reference_file = Path(tmp) / "reference.npy"
            np.save(reference_file, reference_windows[:128])
            command.append(str(reference_file))
        subprocess.run(command, check=True)
        model = HitGRU().eval()
        state = model.state_dict()
        with np.load(archive, allow_pickle=False) as data:
            weights = [data[f"w{i}"] for i in range(10)]
            state["embedding.weight"] = torch.from_numpy(weights[0].T.copy())
            state["embedding.bias"] = torch.from_numpy(weights[1].copy())
            # Keras gates: [update, reset, candidate]; PyTorch: [reset, update, new].
            order = np.r_[32:64, 0:32, 64:96]
            for layer, offset in enumerate((2, 5)):
                kernel, recurrent, bias = weights[offset:offset + 3]
                if bias.shape != (2, 96):
                    raise ValueError("Only Keras GRU reset_after=True is supported")
                state[f"gru.weight_ih_l{layer}"] = torch.from_numpy(kernel.T[order].copy())
                state[f"gru.weight_hh_l{layer}"] = torch.from_numpy(recurrent.T[order].copy())
                state[f"gru.bias_ih_l{layer}"] = torch.from_numpy(bias[0, order].copy())
                state[f"gru.bias_hh_l{layer}"] = torch.from_numpy(bias[1, order].copy())
            state["classifier.weight"] = torch.from_numpy(weights[8].T.copy())
            state["classifier.bias"] = torch.from_numpy(weights[9].copy())
            model.load_state_dict(state, strict=True)
            with torch.inference_mode():
                actual = model(torch.from_numpy(data["reference_inputs"])).softmax(-1).numpy()
            expected = data["reference_probs"]
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=2e-6)
            error = float(np.max(np.abs(actual - expected)))
            metadata = {
                "format_version": 1, "sequence_length": SEQ_LEN,
                "feature_columns": FEATURE_COLS, "classes": CLASSES,
                "source_checkpoint": str(prefix),
                "source_index_sha256": sha256(str(prefix) + ".index"),
                "source_data_sha256": sha256(str(prefix) + ".data-00000-of-00001"),
                "conversion_max_abs_error": error,
                "conversion_reference_count": len(actual),
            }
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), **metadata}, destination)
        print(f"Converted and verified {len(actual)} windows; max error={error:.3g}")
        print(f"PyTorch checkpoint: {destination}")


def read_csv(path, columns, unique_frames=False):
    df = pd.read_csv(path)
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if df.empty:
        raise ValueError(f"Empty CSV: {path}")
    values = df[columns].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: non-numeric, NaN or infinite values")
    frames = df["Frame"].to_numpy()
    if (frames < 0).any() or not np.equal(frames, np.floor(frames)).all():
        raise ValueError(f"{path}: Frame must contain nonnegative integers")
    df["Frame"] = frames.astype(np.int64)
    if unique_frames and df["Frame"].duplicated().any():
        raise ValueError(f"{path}: duplicate frame indices")
    return df.sort_values("Frame", kind="stable").reset_index(drop=True)


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        width, height = int(cap.get(3)), int(cap.get(4))
        count, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        if min(width, height, count, fps) <= 0 or not np.isfinite(fps):
            raise ValueError("Invalid video dimensions, frame count or FPS")
        return width, height, count, fps
    finally:
        cap.release()


def validate_court(points):
    points = np.asarray(points, dtype=np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("Court must contain four normalized [x,y] points: TL,TR,BR,BL")
    if (points < 0).any() or (points > 1).any():
        raise ValueError("Court points must be normalized to [0,1]")
    if not cv2.isContourConvex(points) or abs(cv2.contourArea(points)) < 0.001:
        raise ValueError("Court must be a nondegenerate convex quadrilateral")
    if points[:2, 1].mean() >= points[2:, 1].mean():
        raise ValueError("Court point order must be far-left, far-right, near-right, near-left")
    return points


def select_court(video, destination, width, height):
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError("Cannot read court reference frame")
    scale = min(1., 1280 / width, 800 / height)
    preview = cv2.resize(frame, (round(width * scale), round(height * scale)))
    points = []
    title = "Court: TL TR BR BL | Enter=save R=reset Esc=cancel"

    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append([x / preview.shape[1], y / preview.shape[0]])

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, click)
    try:
        while True:
            canvas = preview.copy()
            for i, (x, y) in enumerate(points):
                p = (round(x * canvas.shape[1]), round(y * canvas.shape[0]))
                cv2.circle(canvas, p, 5, (0, 0, 255), -1)
                cv2.putText(canvas, str(i + 1), p, cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 255), 2)
            cv2.imshow(title, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise ValueError("Court selection cancelled")
            if key == ord("r"):
                points.clear()
            if key in (10, 13) and len(points) == 4:
                points = validate_court(points)
                break
    finally:
        cv2.destroyWindow(title)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({
        "video": video.name, "width": width, "height": height,
        "points": points.tolist(), "source": "user-selected video frame 0",
    }, indent=2, ensure_ascii=False), encoding="utf-8")


def court_polygons(points, relax):
    # Same expansion and near-half construction as get_filtered_pose.ipynb.
    full = points.copy()
    full *= np.array([[1-relax, 1-relax], [1+relax, 1-relax],
                      [1+relax, 1+relax], [1-relax, 1+relax]], dtype=np.float32)
    near = full.copy()
    near[0] = (full[0] + full[3]) / 2
    near[1] = (full[1] + full[2]) / 2
    return full, near


def prepare_features(shuttle, pose, count, width, height, court, relax, max_gap):
    features = np.zeros((count, 70), dtype=np.float32)  # 70: Feature number
    ball = shuttle.set_index("Frame").reindex(range(count)) # Reindex df based on "Frame"
    visible = ball["Visibility"].to_numpy() > 0
    coords = ball[["X", "Y"]].to_numpy(dtype=np.float32)
    if ((coords[visible] < 0).any() or (coords[visible, 0] >= width).any()
            or (coords[visible, 1] >= height).any()):
        raise ValueError("Visible shuttle coordinates are outside the video dimensions")
    coords[~visible] = 0
    features[:, :2] = coords / np.array([width, height], dtype=np.float32)

    if court is not None:
        full, near_half = court_polygons(court, relax)
    groups = {int(frame): group for frame, group in pose.groupby("Frame")}
    previous = [None, None]
    age = [max_gap + 1, max_gap + 1]
    has_player = np.zeros(count, dtype=bool)
    player_rows = []
    for frame in range(count):
        group = groups[frame]
        candidates = group[group["bbox_conf"] > 0].sort_values("bbox_conf", ascending=False)
        if court is not None:
            candidates = candidates[candidates.apply(
                lambda row: cv2.pointPolygonTest(full, (float(row["16_x"]), float(row["16_y"])), False) >= 0,
                axis=1,
            )] if len(candidates) else candidates
        selected = [None, None]
        if len(candidates) >= 2:
            pair = candidates.iloc[:2].sort_values("16_y", ascending=False)
            selected = [pair.iloc[0], pair.iloc[1]]
        elif len(candidates) == 1:
            row = candidates.iloc[0]
            is_near = (cv2.pointPolygonTest(near_half, (float(row["16_x"]), float(row["16_y"])), False) >= 0
                       if court is not None else row["16_y"] >= 0.5)
            selected[0 if is_near else 1] = row
        has_player[frame] = any(row is not None for row in selected)
        for side in range(2):
            age[side] += 1
            if selected[side] is not None:
                previous[side] = selected[side]
                age[side] = 0
            # Bounded carry-forward for brief occlusions. Explicit empty frames
            # remain unavailable for classification, even if a pose is carried.
            row = previous[side] if has_player[frame] and age[side] <= max_gap else None
            box = np.zeros(4) if row is None else row[BOX_COLS].to_numpy(dtype=np.float32)
            points = np.zeros(34) if row is None else row[POSE_COLS].to_numpy(dtype=np.float32)
            features[frame, 2 + side*34:2 + (side+1)*34] = points
            player_rows.append([frame, side + 1, *box, *points])
    filtered = pd.DataFrame(player_rows, columns=["Frame", "id", *BOX_COLS, *POSE_COLS])
    return features, has_player, filtered


def maximise_hit_score(probs, fps, window_len=6):
    """Port the reference fixed-window DP, with O(N) backpointers/storage.

    Preserves its half-second spacing, alternating-player constraint, score
    offset and first/last nohit conventions. Does not claim exact contact times.
    """
    n = len(probs)
    if n < 2:
        return np.zeros(n, dtype=np.int64)
    scores = np.full((n, 3), -100000., dtype=np.float64)
    counts = np.zeros((n, 3), dtype=np.int64)
    last_frame = np.zeros((n, 3), dtype=np.int64)
    last_class = np.zeros((n, 3), dtype=np.int64)
    parents = np.zeros(n, dtype=np.int64)
    scores[0, 0] = 0
    tau = float(np.mean([np.mean(probs[:, 1]), np.mean(probs[:, 2])]))
    for frame in range(1, n):
        best = int(np.argmax(scores[frame-1]))
        parents[frame] = best
        scores[frame, 0] = scores[frame-1, best]
        counts[frame, 0] = counts[frame-1, best]
        last_frame[frame, 0] = last_frame[frame-1, best]
        last_class[frame, 0] = last_class[frame-1, best]
        for label in (1, 2):
            allowed = (frame - last_frame[frame-1, 0] > .5*fps
                       and counts[frame-1, 0] <= math.ceil(frame/fps) + 1
                       and last_class[frame-1, 0] != label)
            if allowed and frame >= window_len:
                scores[frame, label] = (scores[frame-window_len, 0]
                    + probs[frame-window_len+1:frame+1, label].sum() - window_len*tau)
                counts[frame, label] = counts[frame-1, 0] + 1
                last_frame[frame, label], last_class[frame, label] = frame, label
    labels = np.zeros(n, dtype=np.int64)
    frame, state = n-1, 0
    while frame > 0:
        if state == 0:
            state = int(parents[frame])
            frame -= 1
        else:
            labels[frame-window_len+1:frame+1] = state
            frame -= window_len
            state = 0
    return labels


def contiguous_runs(indices):
    return np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1) if len(indices) else []


def predict(model, features, has_player, fps, device, batch_size, postprocess):
    count = len(features)
    windows = np.lib.stride_tricks.sliding_window_view(features, SEQ_LEN, axis=0).transpose(0, 2, 1)
    valid = np.lib.stride_tricks.sliding_window_view(has_player, SEQ_LEN).all(axis=1)
    starts = np.flatnonzero(valid)
    probs = np.full((count, 3), np.nan, dtype=np.float32)
    model.to(device).eval()
    with torch.inference_mode():
        for offset in range(0, len(starts), batch_size):
            indices = starts[offset:offset + batch_size]
            batch = torch.from_numpy(windows[indices].copy()).to(device)
            probs[indices + SEQ_LEN-1] = model(batch).softmax(-1).cpu().numpy()
    raw = np.full(count, -1, dtype=np.int64)
    labels = raw.copy()
    endpoints = starts + SEQ_LEN-1
    raw[endpoints] = np.argmax(probs[endpoints], axis=1)
    for run in contiguous_runs(endpoints):
        labels[run] = maximise_hit_score(probs[run], fps) if postprocess == "max" else raw[run]
    status = np.full(count, "context_gap", dtype=object)
    status[:SEQ_LEN-1] = "warmup"
    status[~has_player] = "no_player"
    status[endpoints] = "predicted"
    return probs, raw, labels, status


def hit_events(labels, probs, fps):
    rows = []
    for label in (1, 2):
        for run in contiguous_runs(np.flatnonzero(labels == label)):
            peak = int(run[np.argmax(probs[run, label])])
            rows.append([int(run[0]), int(run[-1]), peak, peak/fps,
                         label, CLASSES[label], float(probs[peak, label])])
    return pd.DataFrame(rows, columns=["StartFrame", "EndFrame", "PeakWindowEndFrame",
        "TimeSeconds", "Class", "Label", "Probability"]).sort_values("StartFrame")


def render_video(video, destination, labels, fps, width, height):
    """Flash a translucent full-frame color for each predicted hit interval.

    OpenCV uses BGR: near hits are red, far hits are blue. No-hit and
    unavailable frames retain their original appearance, without annotations.
    """
    cap = cv2.VideoCapture(str(video))
    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    colors = {1: (0, 0, 255), 2: (255, 0, 0)}
    try:
        if not writer.isOpened():
            raise ValueError(f"Cannot write video: {destination}")
        for frame_number in range(len(labels)):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Video decoding failed at frame {frame_number}")
            label = int(labels[frame_number])
            if label in colors:
                overlay = np.empty_like(frame)
                overlay[:] = colors[label]
                frame = cv2.addWeighted(frame, 1 - HIT_OVERLAY_ALPHA,
                                        overlay, HIT_OVERLAY_ALPHA, 0)
            writer.write(frame)
    finally:
        cap.release()
        writer.release()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shuttle-csv", type=Path)
    parser.add_argument("--pose-csv", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--court-json", type=Path)
    parser.add_argument("--select-court", action="store_true")
    parser.add_argument("--player-selection", choices=["court", "confidence"], default="court")
    parser.add_argument("--court-relax", type=float, default=.15)
    parser.add_argument("--max-pose-gap", type=int, default=5)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:0")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--postprocess", choices=["max", "argmax"], default="max")
    parser.add_argument("--output-video", action="store_true")
    parser.add_argument("--convert-tf", type=Path, metavar="CHECKPOINT_PREFIX")
    parser.add_argument("--tf-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--convert-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_pose_gap < 0 or not 0 <= args.court_relax <= .5:
        parser.error("Invalid batch size, pose gap, or court relaxation")
    if args.convert_only and args.convert_tf is None:
        parser.error("--convert-only requires --convert-tf")
    return args


def main():
    args = arguments()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if args.convert_only:
        convert_checkpoint(args.convert_tf, args.weights, args.tf_python)
        return
    if args.shuttle_csv is None:
        matches = list((ROOT / "data/shuttlecock").glob("*_ball.csv"))
        if len(matches) != 1:
            raise ValueError("Specify --shuttle-csv when there is not exactly one *_ball.csv")
        args.shuttle_csv = matches[0]
    stem = args.shuttle_csv.stem.removesuffix("_ball")
    args.pose_csv = args.pose_csv or ROOT / "data/pose" / f"{stem}_pose_bbox.csv"
    args.video = args.video or ROOT / "data" / f"{stem}.mp4"
    args.output_dir = args.output_dir or ROOT / "data/hit_predictions" / stem
    args.court_json = args.court_json or ROOT / "data/court" / f"{stem}.json"
    width, height, count, fps = video_info(args.video)
    if count < SEQ_LEN:
        raise ValueError(f"The video must have at least {SEQ_LEN} frames")
    shuttle = read_csv(args.shuttle_csv, ["Frame", "Visibility", "X", "Y"], True)
    pose = read_csv(args.pose_csv, ["Frame", *BOX_COLS, "bbox_conf", *POSE_COLS])
    for name, df in (("shuttle", shuttle), ("pose", pose)):
        if not np.array_equal(np.sort(df["Frame"].unique()), np.arange(count)):
            raise ValueError(f"{name} CSV must cover every video frame 0..{count-1}; "
                             "rerun prediction on the same video (include zero rows for no detections)")
    if not shuttle["Visibility"].isin([0, 1]).all():
        raise ValueError("Shuttle Visibility must be 0 or 1")
    if not pose["bbox_conf"].between(0, 1).all():
        raise ValueError("Pose bbox_conf must be in [0,1]")
    # Small keypoint excursions outside the image are allowed, pixel-scale poses are not.
    if np.abs(pose[POSE_COLS + BOX_COLS].to_numpy()).max() > 2:
        raise ValueError("Pose coordinates must already be normalized, not pixels")
    court, court_metadata = None, None
    if args.select_court:
        select_court(args.video, args.court_json, width, height)
    if args.player_selection == "court":
        if not args.court_json.is_file():
            raise ValueError("Court JSON missing. Run with --select-court, supply --court-json, "
                             "or explicitly use --player-selection confidence for an approximate test")
        court_metadata = json.loads(args.court_json.read_text(encoding="utf-8"))
        if (court_metadata.get("video") != args.video.name
                or court_metadata.get("width") != width or court_metadata.get("height") != height):
            raise ValueError("Court JSON belongs to another video or resolution")
        court = validate_court(court_metadata["points"])
    else:
        print("WARNING: confidence-only selection can pick spectators instead of players")

    features, has_player, filtered = prepare_features(
        shuttle,
        pose,
        count,
        width,
        height,
        court,
        args.court_relax,
        args.max_pose_gap
    )
    if args.convert_tf:
        windows = np.lib.stride_tricks.sliding_window_view(features, SEQ_LEN, axis=0).transpose(0, 2, 1)
        convert_checkpoint(args.convert_tf, args.weights, args.tf_python, windows)
    if not args.weights.is_file():
        raise ValueError(f"Missing PyTorch checkpoint: {args.weights}. Use --convert-tf and --tf-python once")
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    if (checkpoint.get("feature_columns") != FEATURE_COLS
            or checkpoint.get("sequence_length") != SEQ_LEN or checkpoint.get("classes") != CLASSES):
        raise ValueError("Checkpoint feature schema, sequence length or classes do not match")
    model = HitGRU()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch installation; use --device cpu")
    print(f"Device: {device}; video: {count} frames, {fps:g} FPS; no-player frames: {(~has_player).sum()}")
    probs, raw, labels, status = predict(model, features, has_player, fps, device, args.batch_size, args.postprocess)
    result = pd.DataFrame({"Frame": np.arange(count), "TimeSeconds": np.arange(count)/fps,
        "Status": status, "PredictionAvailable": labels >= 0,
        "RawClass": raw, "RawLabel": [CLASSES[i] if i >= 0 else "unavailable" for i in raw],
        "Class": labels, "Label": [CLASSES[i] if i >= 0 else "unavailable" for i in labels],
        **{f"P_{name}": probs[:, i] for i, name in enumerate(CLASSES)}})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output_dir / "predictions.csv", index=False)
    events = hit_events(labels, probs, fps)
    events.to_csv(args.output_dir / "hit_events.csv", index=False)
    df_features = pd.DataFrame(features, columns=FEATURE_COLS)
    df_features.insert(0, "Frame", np.arange(count))
    df_features.to_csv(args.output_dir / "input_features.csv", index=False)
    filtered.to_csv(args.output_dir / "player_poses.csv", index=False)
    metadata = {"video": str(args.video.resolve()), "video_sha256": sha256(args.video),
        "shuttle_csv": str(args.shuttle_csv.resolve()), "shuttle_sha256": sha256(args.shuttle_csv),
        "pose_csv": str(args.pose_csv.resolve()), "pose_sha256": sha256(args.pose_csv),
        "weights": str(args.weights.resolve()), "weights_sha256": sha256(args.weights),
        "frames": count, "fps": fps, "width": width, "height": height,
        "device": device, "classes": CLASSES, "unavailable_class": -1,
        "sequence_length": SEQ_LEN, "window_end_offset": SEQ_LEN-1,
        "hit_label_training_range": "last 6 frames of each 14-frame window",
        "postprocess": args.postprocess, "player_selection": args.player_selection,
        "court": court_metadata, "court_relax": args.court_relax,
        "max_pose_gap": args.max_pose_gap, "unavailable_frames": int((labels < 0).sum()),
        "conversion_max_abs_error": checkpoint.get("conversion_max_abs_error"),
        "event_time_note": "PeakWindowEndFrame is a representative window endpoint, not verified racket contact"}
    (args.output_dir / "run_info.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.output_video:
        render_video(args.video, args.output_dir / "hit_prediction.mp4", labels, fps, width, height)
    print(f"Saved {count} frame rows, {(labels >= 0).sum()} predictions and {len(events)} hit intervals")
    print(f"Output: {args.output_dir}")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Error: {error}") from error
