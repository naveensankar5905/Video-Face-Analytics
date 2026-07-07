"""Extract timestamped frames at a fixed sampling rate."""
from __future__ import annotations

import csv
from pathlib import Path

import cv2

import config
from util import FrameRecord, format_timestamp, reset_dir


def extract(video_path: Path, fps: float = 1.0) -> list[FrameRecord]:
    if fps <= 0:
        raise ValueError("fps must be greater than zero")

    reset_dir(config.FRAMES_DIR)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    source_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    duration = frame_count / source_fps if frame_count else 0.0
    records: list[FrameRecord] = []
    timestamp_seconds = 0.0
    step = 1.0 / fps

    while timestamp_seconds <= duration + 0.001:
        capture.set(cv2.CAP_PROP_POS_MSEC, timestamp_seconds * 1000.0)
        ok, frame = capture.read()
        if not ok:
            break
        index = len(records)
        timestamp = format_timestamp(timestamp_seconds)
        frame_path = config.FRAMES_DIR / f"frame_{index:05d}_{timestamp.replace(':', '-')}.jpg"
        cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 96])
        records.append(FrameRecord(index, round(timestamp_seconds, 3), timestamp, frame_path))
        timestamp_seconds += step
    capture.release()

    with config.FRAMES_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["frame_index", "timestamp_seconds", "timestamp", "frame_path"],
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "frame_index": record.frame_index,
                    "timestamp_seconds": record.timestamp_seconds,
                    "timestamp": record.timestamp,
                    "frame_path": str(record.path.resolve()),
                }
            )
    print(f"[extract] {len(records)} frames at {fps:g} FPS")
    return records

