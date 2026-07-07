"""Detect, quality-filter, crop, and embed faces from extracted frames."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

import config
from util import (
    FaceRecord,
    FrameRecord,
    crop_with_margin,
    quality_score,
    rejection_reason,
    reset_dir,
    sharpness_score,
)


class FaceBackend:
    name = "unknown"

    def detect_and_embed(
        self, image_bgr: np.ndarray
    ) -> list[tuple[tuple[int, int, int, int], float, np.ndarray]]:
        raise NotImplementedError


class InsightFaceBackend(FaceBackend):
    name = "InsightFace buffalo_l (SCRFD detection and ArcFace embeddings)"

    def __init__(self) -> None:
        from insightface.app import FaceAnalysis

        self.app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=config.DETECTION_INPUT_SIZE)

    def detect_and_embed(
        self, image_bgr: np.ndarray
    ) -> list[tuple[tuple[int, int, int, int], float, np.ndarray]]:
        height, width = image_bgr.shape[:2]
        results = []
        for face in self.app.get(image_bgr):
            x1, y1, x2, y2 = [int(value) for value in face.bbox]
            bbox = (
                max(0, x1),
                max(0, y1),
                min(width, x2),
                min(height, y2),
            )
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            embedding = np.asarray(face.normed_embedding, dtype=np.float32)
            results.append((bbox, float(face.det_score), embedding))
        return results


class OpenCVFallbackBackend(FaceBackend):
    name = "OpenCV Haar cascade and normalized visual descriptors"

    def __init__(self) -> None:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(str(cascade_path))
        if self.detector.empty():
            raise RuntimeError("Could not load OpenCV Haar cascade")

    def detect_and_embed(
        self, image_bgr: np.ndarray
    ) -> list[tuple[tuple[int, int, int, int], float, np.ndarray]]:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        boxes = self.detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(32, 32))
        results = []
        for x, y, width, height in boxes:
            crop = image_bgr[y : y + height, x : x + width]
            resized = cv2.resize(crop, (48, 48))
            descriptor = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32).ravel() / 255.0
            descriptor /= np.linalg.norm(descriptor) + 1e-8
            results.append(((int(x), int(y), int(x + width), int(y + height)), 1.0, descriptor))
        return results


def create_backend(fallback: bool = False) -> FaceBackend:
    if fallback:
        return OpenCVFallbackBackend()
    try:
        return InsightFaceBackend()
    except Exception as exc:
        raise RuntimeError(
            "InsightFace could not initialize. Install its model/runtime dependencies or rerun with --fallback."
        ) from exc


def _write_faces(records: list[FaceRecord]) -> None:
    fields = [
        "face_index",
        "face_id",
        "frame_index",
        "timestamp_seconds",
        "timestamp",
        "crop_path",
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
        "confidence",
        "sharpness",
        "quality_score",
    ]
    with config.FACES_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            x1, y1, x2, y2 = record.bbox
            writer.writerow(
                {
                    "face_index": record.face_index,
                    "face_id": record.face_id,
                    "frame_index": record.frame_index,
                    "timestamp_seconds": record.timestamp_seconds,
                    "timestamp": record.timestamp,
                    "crop_path": str(record.crop_path.resolve()),
                    "bbox_x1": x1,
                    "bbox_y1": y1,
                    "bbox_x2": x2,
                    "bbox_y2": y2,
                    "confidence": f"{record.confidence:.5f}",
                    "sharpness": f"{record.sharpness:.3f}",
                    "quality_score": f"{record.quality_score:.3f}",
                }
            )


def detect(
    frames: list[FrameRecord],
    min_face_size: int = 36,
    min_sharpness: float = 15.0,
    fallback: bool = False,
) -> tuple[list[FaceRecord], np.ndarray, dict[str, int | float | str]]:
    reset_dir(config.FACES_DIR)
    backend = create_backend(fallback=fallback)
    records: list[FaceRecord] = []
    embeddings: list[np.ndarray] = []
    stats: dict[str, int | float | str] = {
        "backend": backend.name,
        "candidate_detections": 0,
        "rejected_small": 0,
        "rejected_blurred": 0,
        "accepted_faces": 0,
        "min_face_size": min_face_size,
        "min_sharpness": min_sharpness,
    }

    for frame in frames:
        image = cv2.imread(str(frame.path))
        if image is None:
            continue
        for bbox, confidence, embedding in backend.detect_and_embed(image):
            stats["candidate_detections"] = int(stats["candidate_detections"]) + 1
            crop = crop_with_margin(image, bbox)
            sharpness = sharpness_score(crop)
            reason = rejection_reason(bbox, sharpness, min_face_size, min_sharpness)
            if reason == "small":
                stats["rejected_small"] = int(stats["rejected_small"]) + 1
                continue
            if reason == "blurred":
                stats["rejected_blurred"] = int(stats["rejected_blurred"]) + 1
                continue

            face_index = len(records)
            crop_path = config.FACES_DIR / f"face_{face_index:05d}_frame_{frame.frame_index:05d}.jpg"
            cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 98])
            records.append(
                FaceRecord(
                    face_index=face_index,
                    frame_index=frame.frame_index,
                    timestamp_seconds=frame.timestamp_seconds,
                    timestamp=frame.timestamp,
                    crop_path=crop_path,
                    bbox=bbox,
                    confidence=confidence,
                    sharpness=sharpness,
                    quality_score=quality_score(bbox, confidence, sharpness),
                )
            )
            embeddings.append(embedding)

    matrix = np.vstack(embeddings).astype(np.float32) if embeddings else np.empty((0, 0), dtype=np.float32)
    stats["accepted_faces"] = len(records)
    _write_faces(records)
    np.savez_compressed(
        config.EMBEDDINGS_FILE,
        face_indices=np.asarray([record.face_index for record in records], dtype=np.int32),
        embeddings=matrix,
    )
    config.DETECTION_STATS_FILE.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(
        "[detect] "
        f"{stats['candidate_detections']} candidates, {stats['accepted_faces']} accepted, "
        f"{stats['rejected_small']} small and {stats['rejected_blurred']} blurred rejected"
    )
    return records, matrix, stats

