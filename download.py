"""Download the source video at report-usable resolution."""
from __future__ import annotations

from pathlib import Path
import shutil

import cv2

import config


def video_height(path: Path) -> int:
    capture = cv2.VideoCapture(str(path))
    try:
        return int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) if capture.isOpened() else 0
    finally:
        capture.release()


def existing_video() -> Path | None:
    candidates = sorted(config.VIDEO_DIR.glob("source_video.*"))
    return candidates[0] if candidates else None


def download_video(url: str, max_height: int = 1080, reuse_video: bool = False) -> tuple[Path, bool]:
    """Return ``(path, changed)`` and merge separate streams with bundled FFmpeg."""
    config.ensure_dirs()
    current = existing_video()
    if reuse_video and current is not None:
        print(f"[reuse] video: {current} ({video_height(current)}p)")
        return current, False

    for old in config.VIDEO_DIR.glob("source_video.*"):
        old.unlink()

    import imageio_ffmpeg
    import yt_dlp

    node_path = shutil.which("node")
    if not node_path:
        bundled_node = (
            Path.home()
            / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node.exe"
        )
        node_path = str(bundled_node) if bundled_node.exists() else None

    outtmpl = str(config.VIDEO_DIR / "source_video.%(ext)s")
    ydl_opts = {
        "format": (
            f"bestvideo[height<={max_height}]+bestaudio/"
            f"best[height<={max_height}]/best"
        ),
        "outtmpl": outtmpl,
        "noplaylist": True,
        "merge_output_format": "mp4",
        "ffmpeg_location": imageio_ffmpeg.get_ffmpeg_exe(),
        # web_safari exposes stable HLS variants up to 1080p for this source;
        # the default client currently exposes only the 360p progressive file.
        "extractor_args": {"youtube": {"player_client": ["web_safari"]}},
        "js_runtimes": {"node": {"path": node_path}} if node_path else {},
        "remote_components": ["ejs:github"],
        "quiet": False,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    downloaded = existing_video()
    if downloaded is None:
        raise RuntimeError("Video download completed without creating source_video.*")
    print(f"[downloaded] video: {downloaded} ({video_height(downloaded)}p)")
    return downloaded, True
