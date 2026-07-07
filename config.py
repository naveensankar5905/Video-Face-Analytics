"""Shared configuration and artifact paths for the face analytics pipeline."""
from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
VIDEO_DIR = OUTPUTS / "video"
FRAMES_DIR = OUTPUTS / "frames"
FACES_DIR = OUTPUTS / "faces"
GROUPS_DIR = OUTPUTS / "groups"
REPORT_ASSETS_DIR = OUTPUTS / "report_assets"
SCREENSHOTS_DIR = ROOT / "screenshots"

FRAMES_CSV = OUTPUTS / "frames.csv"
FACES_CSV = OUTPUTS / "faces.csv"
IDENTITIES_CSV = OUTPUTS / "identities.csv"
OCCURRENCES_CSV = OUTPUTS / "face_occurrences.csv"
EMBEDDINGS_FILE = OUTPUTS / "embeddings.npz"
DETECTION_STATS_FILE = OUTPUTS / "detection_stats.json"
SUMMARY_FILE = OUTPUTS / "summary.json"
REPORT_METRICS_TEX = OUTPUTS / "report_metrics.tex"
REPORT_TABLE_TEX = OUTPUTS / "report_occurrence_rows.tex"
REPORT_PDF = OUTPUTS / "face_analysis_report.pdf"
FRAME_METADATA_JSON = OUTPUTS / "frame_metadata.json"
FRAME_METADATA_CSV = OUTPUTS / "frame_metadata.csv"
FRAME_METADATA_DB = OUTPUTS / "frame_metadata.sqlite"
MILESTONE2_ANALYSIS = OUTPUTS / "milestone2_technical_analysis.md"
SEARCH_RESULTS_DIR = OUTPUTS / "search_results"

DEFAULT_URL = "https://www.youtube.com/watch?v=d2g9HlwoC-s"
DEFAULT_FPS = 1.0
DEFAULT_EPS = 0.55
DEFAULT_MIN_FACE_SIZE = 36
DEFAULT_MIN_SHARPNESS = 15.0
DEFAULT_MAX_HEIGHT = 1080
DETECTION_INPUT_SIZE = (1024, 1024)
RECURRING_MIN_OCCURRENCES = 2


def ensure_dirs() -> None:
    for path in (
        OUTPUTS,
        VIDEO_DIR,
        FRAMES_DIR,
        FACES_DIR,
        GROUPS_DIR,
        REPORT_ASSETS_DIR,
        SCREENSHOTS_DIR,
        SEARCH_RESULTS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
