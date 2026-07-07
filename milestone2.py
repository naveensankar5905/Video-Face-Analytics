"""Milestone 2 OCR, captioning, metadata, and search pipeline."""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
from PIL import Image

import config
from util import FaceRecord, FrameRecord, file_fingerprint, load_faces, load_frames, mark_stage, stage_needs_run


DEFAULT_OCR_MODEL = "EasyOCR"
DEFAULT_CAPTION_MODEL = "Salesforce/blip-image-captioning-base"


@dataclass
class OcrResult:
    text: str
    confidence: float | None
    engine: str


@dataclass
class CaptionResult:
    caption: str
    engine: str


def frame_id(frame_index: int) -> str:
    return f"frame_{frame_index:05d}"


def build_frame_face_map(faces: Iterable[FaceRecord]) -> dict[int, list[str]]:
    grouped: dict[int, set[str]] = defaultdict(set)
    for face in faces:
        if face.face_id and face.face_id != "unassigned":
            grouped[face.frame_index].add(face.face_id)
    return {index: sorted(ids) for index, ids in grouped.items()}


class OcrEngine:
    def __init__(self, prefer: str = "easyocr", gpu: bool = False) -> None:
        self.prefer = prefer.lower()
        self.gpu = gpu
        self._easy_reader: Any | None = None

    def extract(self, image_path: Path) -> OcrResult:
        if self.prefer in {"easyocr", "auto"}:
            try:
                return self._extract_easyocr(image_path)
            except Exception as exc:
                print(f"[ocr:fallback] EasyOCR failed on {image_path.name}: {exc}")
        if self.prefer in {"tesseract", "auto", "easyocr"}:
            try:
                return self._extract_tesseract(image_path)
            except Exception as exc:
                print(f"[ocr:fallback] pytesseract failed on {image_path.name}: {exc}")
        return OcrResult(text="", confidence=None, engine="unavailable")

    def _extract_easyocr(self, image_path: Path) -> OcrResult:
        import easyocr

        if self._easy_reader is None:
            self._easy_reader = easyocr.Reader(["en"], gpu=self.gpu, verbose=False)
        results = self._easy_reader.readtext(str(image_path), detail=1, paragraph=False)
        words: list[str] = []
        confidences: list[float] = []
        for result in results:
            if len(result) >= 3:
                text = str(result[1]).strip()
                confidence = float(result[2])
                if text:
                    words.append(text)
                    confidences.append(confidence)
        mean_confidence = sum(confidences) / len(confidences) if confidences else None
        return OcrResult(text=" ".join(words), confidence=mean_confidence, engine="easyocr")

    def _extract_tesseract(self, image_path: Path) -> OcrResult:
        import pytesseract

        image = Image.open(image_path)
        text = pytesseract.image_to_string(image).strip()
        return OcrResult(text=" ".join(text.split()), confidence=None, engine="pytesseract")


class CaptionEngine:
    def __init__(
        self,
        model: str = DEFAULT_CAPTION_MODEL,
        device: str = "cpu",
        engine: str = "blip",
    ) -> None:
        self.model = model
        self.device = device
        self.engine = engine
        self._pipe: Any | None = None
        self._failed = False

    def caption(self, image_path: Path, face_ids: list[str], ocr_text: str) -> CaptionResult:
        if self.engine == "heuristic":
            return CaptionResult(
                caption=heuristic_caption(image_path, face_ids=face_ids, ocr_text=ocr_text),
                engine="opencv-heuristic",
            )
        if not self._failed:
            try:
                return self._caption_blip(image_path)
            except Exception as exc:
                self._failed = True
                print(f"[caption:fallback] BLIP captioning unavailable: {exc}")
        return CaptionResult(
            caption=heuristic_caption(image_path, face_ids=face_ids, ocr_text=ocr_text),
            engine="opencv-heuristic",
        )

    def _caption_blip(self, image_path: Path) -> CaptionResult:
        from transformers import pipeline

        if self._pipe is None:
            device_id = 0 if self.device == "cuda" else -1
            self._pipe = pipeline("image-to-text", model=self.model, device=device_id)
        output = self._pipe(str(image_path), max_new_tokens=40)
        caption = output[0].get("generated_text", "").strip()
        return CaptionResult(caption=caption, engine=self.model)


def heuristic_caption(image_path: Path, face_ids: list[str], ocr_text: str) -> str:
    image = cv2.imread(str(image_path))
    if image is None:
        base = "Frame image could not be loaded."
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        contrast = float(gray.std())
        tone = "bright" if brightness >= 150 else "dark" if brightness <= 75 else "moderately lit"
        detail = "high contrast" if contrast >= 55 else "low contrast" if contrast <= 25 else "balanced contrast"
        base = f"A {tone}, {detail} video frame"
    face_part = f" with {len(face_ids)} detected face(s)" if face_ids else " with no accepted face detections"
    text_part = f"; visible text includes: {ocr_text[:120]}" if ocr_text else "; no readable text was extracted"
    return f"{base}{face_part}{text_part}."


def build_records(
    frames: list[FrameRecord],
    frame_faces: dict[int, list[str]],
    ocr_engine: OcrEngine,
    caption_engine: CaptionEngine,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    selected = frames[:limit] if limit is not None else frames
    records: list[dict[str, Any]] = []
    for offset, frame in enumerate(selected, start=1):
        ids = frame_faces.get(frame.frame_index, [])
        ocr = ocr_engine.extract(frame.path)
        caption = caption_engine.caption(frame.path, face_ids=ids, ocr_text=ocr.text)
        records.append(
            {
                "frame_id": frame_id(frame.frame_index),
                "frame_index": frame.frame_index,
                "timestamp_seconds": frame.timestamp_seconds,
                "timestamp": frame.timestamp,
                "frame_path": str(frame.path),
                "face_ids": ids,
                "ocr_text": ocr.text,
                "ocr_confidence": ocr.confidence,
                "ocr_engine": ocr.engine,
                "caption": caption.caption,
                "caption_engine": caption.engine,
            }
        )
        print(f"[metadata] {offset}/{len(selected)} {frame_id(frame.frame_index)} {frame.timestamp}")
    return records


def write_json(records: list[dict[str, Any]], path: Path = config.FRAME_METADATA_JSON) -> None:
    path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(records: list[dict[str, Any]], path: Path = config.FRAME_METADATA_CSV) -> None:
    fields = [
        "frame_id",
        "frame_index",
        "timestamp_seconds",
        "timestamp",
        "frame_path",
        "face_ids",
        "ocr_text",
        "ocr_confidence",
        "ocr_engine",
        "caption",
        "caption_engine",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = dict(record)
            row["face_ids"] = ",".join(record["face_ids"])
            writer.writerow(row)


def write_sqlite(records: list[dict[str, Any]], path: Path = config.FRAME_METADATA_DB) -> None:
    with sqlite3.connect(path) as conn:
        conn.execute("DROP TABLE IF EXISTS frame_metadata")
        conn.execute(
            """
            CREATE TABLE frame_metadata (
                frame_id TEXT PRIMARY KEY,
                frame_index INTEGER NOT NULL,
                timestamp_seconds REAL NOT NULL,
                timestamp TEXT NOT NULL,
                frame_path TEXT NOT NULL,
                face_ids_json TEXT NOT NULL,
                ocr_text TEXT NOT NULL,
                ocr_confidence REAL,
                ocr_engine TEXT NOT NULL,
                caption TEXT NOT NULL,
                caption_engine TEXT NOT NULL
            )
            """
        )
        conn.executemany(
            """
            INSERT INTO frame_metadata VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    record["frame_id"],
                    record["frame_index"],
                    record["timestamp_seconds"],
                    record["timestamp"],
                    record["frame_path"],
                    json.dumps(record["face_ids"]),
                    record["ocr_text"],
                    record["ocr_confidence"],
                    record["ocr_engine"],
                    record["caption"],
                    record["caption_engine"],
                )
                for record in records
            ],
        )
        conn.execute("CREATE INDEX idx_frame_metadata_ocr ON frame_metadata(ocr_text)")


def write_analysis(records: list[dict[str, Any]], path: Path = config.MILESTONE2_ANALYSIS) -> None:
    nonempty_ocr = [record for record in records if record["ocr_text"]]
    sample_success = next((record for record in nonempty_ocr if len(record["ocr_text"]) >= 4), records[0] if records else None)
    sample_failure = next((record for record in records if not record["ocr_text"]), None)
    lines = [
        "# Milestone 2 Technical Analysis",
        "",
        "## OCR model selected",
        "",
        "EasyOCR was selected as the primary OCR engine because it works directly from Python, handles scene text in natural images, and does not require a separate desktop OCR binary. The implementation falls back to pytesseract when EasyOCR is unavailable.",
        "",
        "## Captioning model selected",
        "",
        f"The primary captioning model is `{DEFAULT_CAPTION_MODEL}` through Hugging Face Transformers. BLIP was selected because it is a compact, widely used image-to-text model that can generate general frame descriptions without task-specific training. If the model cannot be loaded, the pipeline records an OpenCV-based heuristic caption so the metadata repository remains complete.",
        "",
        "## Challenges encountered",
        "",
        "- Video frames often contain motion blur, small text, compression artifacts, and partial overlays, which can lower OCR confidence.",
        "- Caption generation is slower than frame extraction because each image must be passed through a vision-language model.",
        "- Face IDs come from accepted face crops only, so a frame may visually contain a face that is absent from the metadata if it was filtered as small or blurred in Milestone 1.",
        "- Some frames have no visible text; these are stored with an empty OCR field rather than guessed text.",
        "",
        "## Sample outputs",
        "",
    ]
    if sample_success:
        lines.extend(
            [
                "### Successful OCR/caption sample",
                "",
                f"- Frame: `{sample_success['frame_id']}` at `{sample_success['timestamp']}`",
                f"- Face IDs: `{', '.join(sample_success['face_ids']) or 'none'}`",
                f"- OCR text: `{sample_success['ocr_text'] or 'none'}`",
                f"- Caption: {sample_success['caption']}",
                "",
            ]
        )
    if sample_failure:
        lines.extend(
            [
                "### Failed or empty OCR sample",
                "",
                f"- Frame: `{sample_failure['frame_id']}` at `{sample_failure['timestamp']}`",
                "- OCR text: `none`",
                f"- Likely reason: no readable text, motion blur, low contrast, or text too small for the sampled frame.",
                f"- Caption: {sample_failure['caption']}",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "### Failed or empty OCR sample",
                "",
                "- No empty OCR output was present in the processed frame subset.",
                "- In full-video processing, failures are expected on frames with no readable text, motion blur, low contrast, or text too small for the sampled frame.",
                "",
            ]
        )
    lines.extend(
        [
            "## Repository outputs",
            "",
            f"- JSON: `{config.FRAME_METADATA_JSON}`",
            f"- CSV: `{config.FRAME_METADATA_CSV}`",
            f"- SQLite: `{config.FRAME_METADATA_DB}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_metadata(path: Path = config.FRAME_METADATA_JSON) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def search_records(records: list[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    needle = query.casefold()
    return [record for record in records if needle in record.get("ocr_text", "").casefold()]


def safe_name(text: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("_")
    return name or "query"


def write_search_html(matches: list[dict[str, Any]], query: str) -> Path:
    config.SEARCH_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.SEARCH_RESULTS_DIR / f"{safe_name(query)}.html"
    cards = []
    for record in matches:
        cards.append(
            f"""
            <article>
              <img src="{html.escape(Path(record['frame_path']).as_uri())}" alt="{html.escape(record['frame_id'])}">
              <div><strong>{html.escape(record['timestamp'])}</strong> {html.escape(record['frame_id'])}</div>
              <p>{html.escape(record.get('ocr_text', ''))}</p>
              <p>{html.escape(record.get('caption', ''))}</p>
            </article>
            """
        )
    body = "\n".join(cards) or "<p>No matching frames found.</p>"
    path.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>OCR search: {html.escape(query)}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; color: #202124; }}
    main {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 16px; }}
    article {{ border: 1px solid #d6d9de; border-radius: 8px; padding: 10px; }}
    img {{ width: 100%; height: auto; display: block; border-radius: 4px; }}
    p {{ overflow-wrap: anywhere; }}
  </style>
</head>
<body>
  <h1>OCR search: {html.escape(query)}</h1>
  <p>{len(matches)} matching frame(s)</p>
  <main>{body}</main>
</body>
</html>
""",
        encoding="utf-8",
    )
    return path


def run_build(args: argparse.Namespace) -> None:
    config.ensure_dirs()
    frames = load_frames()
    faces = load_faces()
    payload = {
        "frames": file_fingerprint(config.FRAMES_CSV),
        "faces": file_fingerprint(config.FACES_CSV),
        "ocr": args.ocr,
        "caption_engine": args.caption_engine,
        "caption_model": args.caption_model,
        "limit": args.limit,
    }
    outputs = [config.FRAME_METADATA_JSON, config.FRAME_METADATA_CSV, config.FRAME_METADATA_DB]
    if not stage_needs_run("milestone2", payload, outputs, args.force):
        print(f"[reuse] Milestone 2 metadata already exists at {config.FRAME_METADATA_JSON}")
        return
    frame_faces = build_frame_face_map(faces)
    ocr_engine = OcrEngine(prefer=args.ocr, gpu=args.gpu)
    caption_engine = CaptionEngine(
        model=args.caption_model,
        device=args.device,
        engine=args.caption_engine,
    )
    records = build_records(frames, frame_faces, ocr_engine, caption_engine, limit=args.limit)
    write_json(records)
    write_csv(records)
    write_sqlite(records)
    write_analysis(records)
    mark_stage("milestone2", payload)
    print(f"[done] Wrote {len(records)} frame records")
    print(f"[done] {config.FRAME_METADATA_JSON}")
    print(f"[done] {config.MILESTONE2_ANALYSIS}")


def run_search(args: argparse.Namespace) -> None:
    records = load_metadata(Path(args.metadata))
    matches = search_records(records, args.query)
    for record in matches:
        print(f"{record['timestamp']}  {record['frame_id']}  {record['frame_path']}")
    html_path = write_search_html(matches, args.query)
    print(f"[done] {len(matches)} match(es). HTML results: {html_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Milestone 2 OCR, captioning, metadata, and search")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="build OCR/caption metadata from Milestone 1 frames")
    build.add_argument("--ocr", choices=["auto", "easyocr", "tesseract"], default="easyocr")
    build.add_argument("--caption-engine", choices=["blip", "heuristic"], default="blip")
    build.add_argument("--caption-model", default=DEFAULT_CAPTION_MODEL)
    build.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    build.add_argument("--gpu", action="store_true", help="allow EasyOCR to use GPU")
    build.add_argument("--limit", type=int, help="process only the first N frames for smoke testing")
    build.add_argument("--force", action="store_true")
    build.set_defaults(func=run_build)

    search = subparsers.add_parser("search", help="search OCR text and create an HTML frame gallery")
    search.add_argument("query")
    search.add_argument("--metadata", default=str(config.FRAME_METADATA_JSON))
    search.set_defaults(func=run_search)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
