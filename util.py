"""Pure helpers and shared records used by all pipeline stages."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import config


@dataclass
class FrameRecord:
    frame_index: int
    timestamp_seconds: float
    timestamp: str
    path: Path


@dataclass
class FaceRecord:
    face_index: int
    frame_index: int
    timestamp_seconds: float
    timestamp: str
    crop_path: Path
    bbox: tuple[int, int, int, int]
    confidence: float
    sharpness: float
    quality_score: float
    face_id: str = "unassigned"


def reset_dir(path: Path) -> None:
    resolved = path.resolve()
    if config.ROOT.resolve() not in resolved.parents:
        raise ValueError(f"Refusing to reset a directory outside the project: {resolved}")
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def format_timestamp(seconds: float) -> str:
    total = int(round(seconds))
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def short_timestamp(timestamp: str) -> str:
    hours, minutes, seconds = timestamp.split(":")
    return f"{int(minutes):02d}:{seconds}" if hours == "00" else timestamp


def crop_with_margin(
    image: np.ndarray,
    bbox: tuple[int, int, int, int],
    margin: float = 0.20,
) -> np.ndarray:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    mx, my = int(bw * margin), int(bh * margin)
    x1, y1 = max(0, x1 - mx), max(0, y1 - my)
    x2, y2 = min(width, x2 + mx), min(height, y2 + my)
    return image[y1:y2, x1:x2]


def sharpness_score(crop_bgr: np.ndarray) -> float:
    if crop_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def rejection_reason(
    bbox: tuple[int, int, int, int],
    sharpness: float,
    min_face_size: int,
    min_sharpness: float,
) -> str | None:
    x1, y1, x2, y2 = bbox
    if min(x2 - x1, y2 - y1) < min_face_size:
        return "small"
    if sharpness < min_sharpness:
        return "blurred"
    return None


def quality_score(bbox: tuple[int, int, int, int], confidence: float, sharpness: float) -> float:
    x1, y1, x2, y2 = bbox
    detail_size = float(np.sqrt(max(1, (x2 - x1) * (y2 - y1))))
    return detail_size * float(np.log1p(max(0.0, sharpness))) * max(confidence, 0.1)


def load_frames(path: Path = config.FRAMES_CSV) -> list[FrameRecord]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            FrameRecord(
                frame_index=int(row["frame_index"]),
                timestamp_seconds=float(row["timestamp_seconds"]),
                timestamp=row["timestamp"],
                path=Path(row["frame_path"]),
            )
            for row in csv.DictReader(handle)
        ]


def load_faces(path: Path = config.FACES_CSV) -> list[FaceRecord]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [
        FaceRecord(
            face_index=int(row["face_index"]),
            face_id=row.get("face_id", "unassigned"),
            frame_index=int(row["frame_index"]),
            timestamp_seconds=float(row["timestamp_seconds"]),
            timestamp=row["timestamp"],
            crop_path=Path(row["crop_path"]),
            bbox=(int(row["bbox_x1"]), int(row["bbox_y1"]), int(row["bbox_x2"]), int(row["bbox_y2"])),
            confidence=float(row["confidence"]),
            sharpness=float(row["sharpness"]),
            quality_score=float(row["quality_score"]),
        )
        for row in rows
    ]


def _state_path(stage: str) -> Path:
    return config.OUTPUTS / f".{stage}.state.json"


def stage_signature(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def stage_needs_run(stage: str, payload: dict[str, Any], outputs: list[Path], force: bool) -> bool:
    if force or not all(path.exists() for path in outputs):
        return True
    state = _state_path(stage)
    if not state.exists():
        return True
    try:
        saved = json.loads(state.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return True
    return saved.get("signature") != stage_signature(payload)


def mark_stage(stage: str, payload: dict[str, Any]) -> None:
    _state_path(stage).write_text(
        json.dumps({"signature": stage_signature(payload), "inputs": payload}, indent=2),
        encoding="utf-8",
    )


def file_fingerprint(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}

