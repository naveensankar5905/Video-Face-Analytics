from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
REPORT = OUTPUTS / "technical_documentation.docx"


def set_run(run, size: int | None = None, bold: bool | None = None, color: str | None = None) -> None:
    run.font.name = "Calibri"
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    set_run(r, size=16 if level == 1 else 13, bold=True, color="2E74B5" if level == 1 else "1F4D78")


def add_bullet(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(4)
    set_run(p.add_run(text), size=11)


def add_body(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.1
    set_run(p.add_run(text), size=11)


def add_table(doc: Document, rows: list[tuple[str, str]]) -> None:
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    hdr[0].text = "Metric"
    hdr[1].text = "Value"
    for label, value in rows:
        cells = table.add_row().cells
        cells[0].text = label
        cells[1].text = value
    for row in table.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for run in p.runs:
                    set_run(run, size=10)
    doc.add_paragraph()


def disable_image_compression(doc: Document) -> None:
    """Tell Word to retain the pixels in the report-ready PNG galleries."""
    settings = doc.settings.element
    compat = settings.find(qn("w:compat"))
    if compat is None:
        compat = OxmlElement("w:compat")
        settings.append(compat)
    setting = OxmlElement("w:compatSetting")
    setting.set(qn("w:name"), "doNotCompressPictures")
    setting.set(qn("w:uri"), "http://schemas.microsoft.com/office/word")
    setting.set(qn("w:val"), "true")
    compat.append(setting)


def add_gallery(doc: Document, image_path: Path, caption: str) -> None:
    if not image_path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(image_path), width=Inches(6.35))
    caption_p = doc.add_paragraph()
    caption_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption_p.paragraph_format.space_after = Pt(8)
    set_run(caption_p.add_run(caption), size=9, color="555555")


def main() -> None:
    summary_path = OUTPUTS / "summary.json"
    if not summary_path.exists():
        raise SystemExit("Run src\\pipeline.py first; outputs\\summary.json was not found.")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    doc = Document()
    disable_image_compression(doc)
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Video Processing & Face Analysis")
    set_run(run, size=22, bold=True, color="0B2545")

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run(subtitle.add_run("Milestone 1 Technical Documentation"), size=12, color="555555")

    add_heading(doc, "Implementation Summary")
    add_body(
        doc,
        "The pipeline downloads the assigned YouTube video, samples one frame per second, records frame timestamps, "
        "detects visible faces in each sampled frame, rejects crops too small or blurred for reliable reporting, saves "
        "the usable crops, generates embeddings, clusters visually similar faces into identities, and exports occurrence "
        "statistics with grouped-face visualizations.",
    )
    add_table(
        doc,
        [
            ("Dataset URL", summary["dataset_url"]),
            ("Total extracted frames", str(summary["total_extracted_frames"])),
            ("Total detected face crops", str(summary["total_detected_faces"])),
            ("Total unique Face IDs", str(summary["total_unique_faces"])),
            ("Minimum report face size", f"{summary.get('quality_filter', {}).get('minimum_face_side_pixels', 28)} px per side"),
            (
                "Most frequent face",
                "None detected"
                if not summary["most_frequently_appearing_face"]
                else f"{summary['most_frequently_appearing_face']['face_id']} "
                f"({summary['most_frequently_appearing_face']['occurrences']} occurrences)",
            ),
        ],
    )

    add_heading(doc, "Face Detection Model Used")
    add_body(
        doc,
        "The preferred implementation uses InsightFace with the buffalo_l model pack. This provides a RetinaFace-style "
        "detector that returns face bounding boxes and confidence scores. Each detection is cropped with a small margin "
        "and evaluated for native pixel size and focus. Unreadable detections are removed before recognition; usable "
        "crops are saved at high JPEG quality so later stages do not introduce avoidable compression damage.",
    )

    add_heading(doc, "Face Recognition / Embedding Model Used")
    add_body(
        doc,
        "For recognition, the same InsightFace backend produces ArcFace-style normalized embeddings. These embeddings "
        "represent facial identity in a compact vector space where faces of the same person tend to have low cosine "
        "distance. The script also contains an OpenCV fallback path using Haar cascade detection and normalized crop "
        "descriptors so the extraction, mapping, and reporting workflow remains executable if model initialization fails.",
    )

    add_heading(doc, "Face Grouping Methodology")
    add_body(
        doc,
        "All face embeddings are compared with cosine distance and clustered using DBSCAN. DBSCAN is useful here because "
        "the number of people is not known in advance. The implementation uses min_samples=1 so every detected face is "
        "assigned to some Face ID, while the eps threshold controls how strict the grouping is. The resulting cluster "
        "labels are converted into stable identifiers such as Face_001, Face_002, and so on.",
    )
    add_bullet(doc, "frames.csv stores frame index, timestamp, and extracted frame path.")
    add_bullet(doc, "faces.csv maps every crop to frame index, timestamp, bounding box, confidence, and Face ID.")
    add_bullet(doc, "face_occurrences.csv and summary.json store total counts and the most frequent Face ID.")

    add_heading(doc, "Alternative Approaches Considered")
    add_body(
        doc,
        "Possible alternatives include MTCNN for face detection, dlib/face_recognition for 128-dimensional embeddings, "
        "OpenCV DNN face detectors, or manual key-frame selection instead of fixed 1 FPS sampling. For grouping, "
        "K-Means was avoided because it requires a predefined number of identities, while hierarchical clustering is a "
        "reasonable alternative when a dendrogram-style threshold review is desired.",
    )

    add_heading(doc, "Challenges Encountered")
    add_body(
        doc,
        "The main practical challenges are video-download reliability, variations in pose and lighting, small or blurred "
        "faces, duplicate detections across adjacent frames, and threshold selection for identity grouping. The report "
        "therefore excludes crops below the explicit size and focus gates instead of enlarging poor source material. A strict "
        "threshold can split the same person into multiple Face IDs, while a loose threshold can merge visually similar "
        "people. The generated grouped-face contact sheets are included to make this threshold easy to audit.",
    )

    add_heading(doc, "Output Artifacts")
    for key, value in summary["outputs"].items():
        add_bullet(doc, f"{key}: {value}")

    galleries = [Path(path) for path in summary.get("report_galleries", [])]
    if galleries:
        doc.add_page_break()
        add_heading(doc, "Clear Face Samples Used in the Report")
        add_body(
            doc,
            "The contact sheets below use native face crops selected by pixel size, focus and detection confidence. "
            "Low-detail thumbnails are excluded, timestamps are printed beneath each crop, and lossless PNG is used "
            "so the figures stay readable when inserted into the report.",
        )
        for number, gallery in enumerate(galleries, start=1):
            add_gallery(doc, gallery, f"Figure {number}. Clear grouped-face samples for {gallery.stem}")

    doc.save(REPORT)
    print(REPORT)


if __name__ == "__main__":
    main()
