"""Compute reproducible statistics, validation checks, and report inputs."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

import config
import report_visuals
from util import FaceRecord, FrameRecord


def cooccurrence_conflicts(records: list[FaceRecord]) -> int:
    seen: Counter[tuple[int, str]] = Counter((record.frame_index, record.face_id) for record in records)
    return sum(1 for count in seen.values() if count > 1)


def group_cohesion(records: list[FaceRecord], embeddings: np.ndarray) -> dict[str, float | int | None]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        grouped[record.face_id].append(index)
    scores: list[float] = []
    for indices in grouped.values():
        if len(indices) < 2:
            continue
        matrix = embeddings[indices].astype(np.float64)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
        similarities = matrix @ matrix.T
        upper = similarities[np.triu_indices(len(indices), k=1)]
        if upper.size:
            scores.append(float(upper.mean()))
    return {
        "groups_measured": len(scores),
        "mean_cosine_similarity": round(float(np.mean(scores)), 4) if scores else None,
        "minimum_group_mean_similarity": round(float(np.min(scores)), 4) if scores else None,
    }


def _video_metadata(video_path: Path) -> dict[str, int | float | str]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not inspect video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    metadata = {
        "path": str(video_path.resolve()),
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "source_fps": round(fps, 3),
        "duration_seconds": round(frames / fps, 2) if fps else 0.0,
    }
    capture.release()
    return metadata


def _tex_escape(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
    }
    for source, replacement in replacements.items():
        text = text.replace(source, replacement)
    return text


def _write_report_inputs(summary: dict, counts: dict[str, int]) -> None:
    most = summary["most_frequent_face"] or {"face_id": "None", "occurrences": 0}
    cohesion = summary["validation"]["group_cohesion"]["mean_cosine_similarity"]
    macros = {
        "ReportDate": "23 June 2026",
        "SourceURL": summary["dataset_url"],
        "VideoResolution": f"{summary['video']['width']}x{summary['video']['height']}",
        "SamplingRate": f"{summary['sampling_fps']:g}",
        "TotalFrames": summary["total_extracted_frames"],
        "CandidateDetections": summary["detection"]["candidate_detections"],
        "RejectedSmall": summary["detection"]["rejected_small"],
        "RejectedBlurred": summary["detection"]["rejected_blurred"],
        "AcceptedFaces": summary["total_accepted_faces"],
        "EstimatedGroups": summary["total_estimated_groups"],
        "RecurringGroups": summary["recurring_groups"],
        "MostFrequentFace": most["face_id"],
        "MostFrequentCount": most["occurrences"],
        "CooccurrenceConflicts": summary["validation"]["same_frame_identity_conflicts"],
        "MeanGroupCohesion": "Not available" if cohesion is None else f"{cohesion:.4f}",
        "PipelineBackend": summary["detection"]["backend"],
        "MinFaceSize": summary["parameters"]["min_face_size"],
        "MinSharpness": f"{summary['parameters']['min_sharpness']:g}",
        "ClusterEps": f"{summary['parameters']['eps']:g}",
    }
    lines = [f"\\newcommand{{\\{name}}}{{{_tex_escape(value)}}}" for name, value in macros.items()]
    config.REPORT_METRICS_TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rows = [f"{_tex_escape(face_id)} & {count} \\\\" for face_id, count in list(counts.items())[:10]]
    rows.append(r"\bottomrule")
    config.REPORT_TABLE_TEX.write_text("\n".join(rows) + "\n", encoding="utf-8")


def run(
    video_path: Path,
    frames: list[FrameRecord],
    records: list[FaceRecord],
    embeddings: np.ndarray,
    counts: dict[str, int],
    dataset_url: str,
    sampling_fps: float,
    eps: float,
    min_face_size: int,
    min_sharpness: float,
) -> dict:
    detection = json.loads(config.DETECTION_STATS_FILE.read_text(encoding="utf-8"))
    recurring = sum(1 for count in counts.values() if count >= config.RECURRING_MIN_OCCURRENCES)
    most = None
    if counts:
        face_id, occurrences = next(iter(counts.items()))
        most = {"face_id": face_id, "occurrences": occurrences}
    validation = {
        "ground_truth_accuracy": "Not measured - no independent labels were provided",
        "ground_truth_precision": "Not measured - no independent labels were provided",
        "ground_truth_recall": "Not measured - no independent labels were provided",
        "same_frame_identity_conflicts": cooccurrence_conflicts(records),
        "group_cohesion": group_cohesion(records, embeddings),
    }
    visuals = report_visuals.create_all(records, counts)
    summary = {
        "dataset_url": dataset_url,
        "video": _video_metadata(video_path),
        "sampling_fps": sampling_fps,
        "parameters": {
            "eps": eps,
            "min_face_size": min_face_size,
            "min_sharpness": min_sharpness,
            "recurring_min_occurrences": config.RECURRING_MIN_OCCURRENCES,
        },
        "detection": detection,
        "total_extracted_frames": len(frames),
        "total_accepted_faces": len(records),
        "total_estimated_groups": len(counts),
        "recurring_groups": recurring,
        "face_occurrence_statistics": counts,
        "most_frequent_face": most,
        "validation": validation,
        "visuals": visuals,
        "outputs": {
            "frames_csv": str(config.FRAMES_CSV.resolve()),
            "faces_csv": str(config.FACES_CSV.resolve()),
            "identities_csv": str(config.IDENTITIES_CSV.resolve()),
            "occurrences_csv": str(config.OCCURRENCES_CSV.resolve()),
            "embeddings": str(config.EMBEDDINGS_FILE.resolve()),
        },
    }
    config.SUMMARY_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_report_inputs(summary, counts)
    print(
        f"[analytics] {len(records)} accepted faces, {len(counts)} groups, "
        f"{recurring} recurring groups, {validation['same_frame_identity_conflicts']} same-frame conflicts"
    )
    return summary
