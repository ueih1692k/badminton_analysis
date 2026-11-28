# -*- coding: utf-8 -*-
"""
# Created on 28 Nov 2026 16:00

@author: UeiH16
"""
import shutil
from pathlib import Path


import yt_dlp
from yt_dlp.version import __version__ as YT_DLP_VERSION


CONCURRENT_FRAGMENTS = 8
HTTP_CHUNK_SIZE = 10 * 1024 * 1024  # 10 MiB
MIN_SAFE_ARIA2_YT_DLP_VERSION = (2026, 6, 9)
COOKIE_BROWSER = "edge"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def _version_tuple(version):
    """Convert a yt-dlp date version to a tuple that can be compared."""
    numeric_parts = []
    for part in version.split(".")[:3]:
        digits = "".join(character for character in part if character.isdigit())
        numeric_parts.append(int(digits or 0))
    return tuple(numeric_parts + [0] * (3 - len(numeric_parts)))


def _enable_aria2_if_available(ydl_opts):
    """Use aria2c for direct HTTP downloads and native yt-dlp for manifests."""
    if not shutil.which("aria2c"):
        print(
            "Tip: install aria2c to enable multi-connection downloads for "
            "direct YouTube video streams."
        )
        return

    if _version_tuple(YT_DLP_VERSION) < MIN_SAFE_ARIA2_YT_DLP_VERSION:
        print(
            f"aria2c was found, but yt-dlp {YT_DLP_VERSION} is too old to use "
            "it safely. Update yt-dlp first."
        )
        return

    # aria2c speeds up direct HTTP files. yt-dlp's native downloader is faster
    # and more reliable for DASH/HLS fragment manifests.
    ydl_opts["external_downloader"] = {
        "default": "aria2c",
        "dash": "native",
        "m3u8": "native",
    }
    ydl_opts["external_downloader_args"] = {
        "aria2c": [
            "--continue=true",
            "--max-connection-per-server=16",
            "--split=16",
            "--min-split-size=1M",
            "--file-allocation=none",
        ]
    }
    print("Fast mode: aria2c (up to 16 HTTP connections).")


def download_max_res_video_only(url, output_folder: Path = "."):
    output_path = Path(output_folder).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    ydl_opts = {
        # 'bestvideo' selects the highest resolution video stream without audio
        # If you strictly want an MP4 file instead of WebM/MKV, use: 'bestvideo[ext=mp4]/bestvideo'
        "format": "bestvideo",
        "outtmpl": str(output_path / "%(title)s.%(ext)s"),
        "noplaylist": True,
        # Equivalent to the CLI option: --cookies-from-browser edge
        "cookies": "yt_cookies.txt",
        # Download DASH/HLS fragments in parallel instead of one at a time.
        "concurrent_fragment_downloads": CONCURRENT_FRAGMENTS,
        # Chunked HTTP requests can avoid server-side bandwidth throttling.
        "http_chunk_size": HTTP_CHUNK_SIZE,
        "buffersize": 1024 * 1024,
        "continuedl": True,
    }

    _enable_aria2_if_available(ydl_opts)

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])


if __name__ == "__main__":
    while True:
        video_url = input("Enter the YouTube URL (or q to quit): ").strip()
        if video_url.lower() in {"q", "quit", "exit"}:
            break
        if not video_url:
            continue
        download_max_res_video_only(url=video_url, output_folder=DATA_DIR)
