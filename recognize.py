"""Cluster accepted face embeddings into stable estimated identities."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_distances

import config
from detect_faces import _write_faces
from util import FaceRecord


def stable_face_ids(raw_labels: np.ndarray, records: list[FaceRecord]) -> list[str]:
    members: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(raw_labels.tolist()):
        members[int(label)].append(index)
    ordered_labels = sorted(
        members,
        key=lambda label: (
            -len(members[label]),
            min(records[index].timestamp_seconds for index in members[label]),
            label,
        ),
    )
    mapping = {label: f"Face_{rank:03d}" for rank, label in enumerate(ordered_labels, start=1)}
    return [mapping[int(label)] for label in raw_labels]


def group_embeddings(
    records: list[FaceRecord], embeddings: np.ndarray, eps: float = 0.55
) -> tuple[list[str], dict[str, int]]:
    if not records:
        return [], {}
    if embeddings.shape[0] != len(records):
        raise ValueError("Embedding count does not match accepted face records")
    distances = cosine_distances(embeddings)
    raw_labels = DBSCAN(eps=eps, min_samples=1, metric="precomputed").fit_predict(distances)
    face_ids = stable_face_ids(raw_labels, records)
    counts = Counter(face_ids)
    return face_ids, dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def cluster(records: list[FaceRecord], embeddings: np.ndarray, eps: float = 0.55) -> dict[str, int]:
    face_ids, counts = group_embeddings(records, embeddings, eps=eps)
    for record, face_id in zip(records, face_ids):
        record.face_id = face_id
    _write_faces(records)

    with config.IDENTITIES_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["face_index", "frame_index", "timestamp", "face_id"])
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "face_index": record.face_index,
                    "frame_index": record.frame_index,
                    "timestamp": record.timestamp,
                    "face_id": record.face_id,
                }
            )

    with config.OCCURRENCES_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["face_id", "occurrences"])
        writer.writeheader()
        for face_id, occurrences in counts.items():
            writer.writerow({"face_id": face_id, "occurrences": occurrences})

    print(f"[recognize] {len(counts)} estimated groups at eps={eps:g}")
    return counts

