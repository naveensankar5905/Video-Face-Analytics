from pathlib import Path

import numpy as np
import pytest

from analytics import cooccurrence_conflicts
from milestone2 import build_frame_face_map, search_records
from recognize import group_embeddings
from report_visuals import select_clear_samples
from util import (
    FaceRecord,
    crop_with_margin,
    format_timestamp,
    rejection_reason,
    sharpness_score,
)


def face(index: int, frame: int, time: float, quality: float = 10.0) -> FaceRecord:
    return FaceRecord(
        face_index=index,
        frame_index=frame,
        timestamp_seconds=time,
        timestamp=format_timestamp(time),
        crop_path=Path(f"face_{index}.jpg"),
        bbox=(10, 10, 60, 70),
        confidence=0.9,
        sharpness=50.0,
        quality_score=quality,
    )


def test_timestamp_formatting():
    assert format_timestamp(0) == "00:00:00"
    assert format_timestamp(61) == "00:01:01"
    assert format_timestamp(3661) == "01:01:01"


def test_crop_margin_clamps_to_image_bounds():
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    crop = crop_with_margin(image, (0, 0, 50, 60), margin=0.5)
    assert crop.shape[0] <= 100
    assert crop.shape[1] <= 120
    assert crop.shape[0] > 60 and crop.shape[1] > 50


def test_sharpness_detects_texture():
    flat = np.full((64, 64, 3), 127, dtype=np.uint8)
    textured = flat.copy()
    textured[::2] = 255
    assert sharpness_score(flat) == pytest.approx(0.0)
    assert sharpness_score(textured) > sharpness_score(flat)


def test_quality_rejection_reasons():
    assert rejection_reason((0, 0, 20, 50), 100.0, 36, 15.0) == "small"
    assert rejection_reason((0, 0, 50, 50), 5.0, 36, 15.0) == "blurred"
    assert rejection_reason((0, 0, 50, 50), 100.0, 36, 15.0) is None


def test_synthetic_grouping_and_stable_ids():
    records = [face(0, 0, 0), face(1, 1, 1), face(2, 2, 2)]
    embeddings = np.asarray([[1.0, 0.0], [0.999, 0.02], [0.0, 1.0]], dtype=np.float32)
    ids, counts = group_embeddings(records, embeddings, eps=0.10)
    assert ids == ["Face_001", "Face_001", "Face_002"]
    assert counts == {"Face_001": 2, "Face_002": 1}


def test_cooccurrence_conflict_check():
    records = [face(0, 4, 4), face(1, 4, 4), face(2, 5, 5)]
    records[0].face_id = "Face_001"
    records[1].face_id = "Face_001"
    records[2].face_id = "Face_002"
    assert cooccurrence_conflicts(records) == 1


def test_clear_sample_selection_uses_quality_and_time_diversity():
    records = [face(0, 0, 0.0, 100), face(1, 1, 0.2, 90), face(2, 2, 2.0, 80)]
    selected = select_clear_samples(records, limit=2, min_gap=1.0)
    assert [record.face_index for record in selected] == [0, 2]


def test_milestone2_face_ids_are_grouped_per_frame():
    records = [face(0, 4, 4), face(1, 4, 4), face(2, 5, 5)]
    records[0].face_id = "Face_002"
    records[1].face_id = "Face_001"
    records[2].face_id = "unassigned"
    assert build_frame_face_map(records) == {4: ["Face_001", "Face_002"]}


def test_milestone2_search_is_case_insensitive():
    records = [
        {"frame_id": "frame_00001", "ocr_text": "Welcome back"},
        {"frame_id": "frame_00002", "ocr_text": "Closing title"},
    ]
    assert [record["frame_id"] for record in search_records(records, "welcome")] == ["frame_00001"]
