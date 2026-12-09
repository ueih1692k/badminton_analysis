# -*- coding: utf-8 -*-
"""
# Created on 28 Nov 2026 17:56

@author: UeiH16
"""
import os
import time
import cv2

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed_data"
VIDEO_PATH = DATA_DIR / "YONEX Taipei Open 2026 ｜ Day 1 ｜ Court 3 ｜ Qualification⧸Round of 32.mp4"
OUTPUT_DIR = DATA_DIR / "frames_3"


def extract_frames(video_path, output_folder, target_fps=5):
  # Create output directory if it doesn't exist
  os.makedirs(output_folder, exist_ok=True)

  # Open the video file
  cap = cv2.VideoCapture(video_path)
  if not cap.isOpened():
    print("Error: Could not open video.")
    return

  # Get the original FPS of the video
  video_fps = cap.get(cv2.CAP_PROP_FPS)
  total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

  # Calculate the interval between frames to save
  # For example, if video is 30 FPS and target is 5 FPS, save every 6th frame
  frame_interval = round(video_fps / target_fps)
  if frame_interval == 0:
    frame_interval = 1

  frame_count = 0
  saved_count = 0
  last_progress_time = time.monotonic()
  print(f"Extracting frames at {target_fps} FPS from '{video_path}'...", flush=True)

  while True:
    ret, frame = cap.read()
    if not ret:
      break  # End of video

    # Save frame if it matches the interval
    if frame_count % frame_interval == 0:
      filename = os.path.join(output_folder, f"frame_{saved_count:04d}.jpg")
      cv2.imwrite(filename, frame)
      saved_count += 1

    frame_count += 1

    # Refresh the same line at most once per second, plus the final frame.
    now = time.monotonic()
    if now - last_progress_time >= 1 or frame_count == total_frames:
      if total_frames > 0:
        percent = min(frame_count / total_frames * 100, 100)
        progress = f"{percent:6.2f}% | Processed: {frame_count}/{total_frames} frames"
      else:
        progress = f"Processed: {frame_count} frames"
      print(f"\r{progress} | Saved: {saved_count} images", end="", flush=True)
      last_progress_time = now

  cap.release()
  print(f"\nDone! Processed {frame_count} frames. Extracted {saved_count} images to '{output_folder}'.")


# Example usage
extract_frames(VIDEO_PATH, OUTPUT_DIR, target_fps=0.25)

