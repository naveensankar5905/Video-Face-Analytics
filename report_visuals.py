"""Create lossless, report-ready diagrams and face visualizations."""
from __future__ import annotations

import math
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

import config
from util import FaceRecord, reset_dir, short_timestamp


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default(size=size)


def select_clear_samples(records: list[FaceRecord], limit: int = 15, min_gap: float = 1.0) -> list[FaceRecord]:
    if not records:
        return []
    best_quality = max(record.quality_score for record in records)
    # A report sheet should not become worse merely to fill every cell. Keep
    # samples reasonably close to the group's best native crop and leave the
    # remaining cells empty when the source does not contain enough detail.
    eligible = [
        record
        for record in records
        if record.quality_score >= best_quality * 0.50 and record.sharpness >= 20.0
    ]
    ranked = sorted(eligible or [max(records, key=lambda record: record.quality_score)], key=lambda record: record.quality_score, reverse=True)
    selected: list[FaceRecord] = []
    for record in ranked:
        if all(abs(record.timestamp_seconds - chosen.timestamp_seconds) >= min_gap for chosen in selected):
            selected.append(record)
        if len(selected) >= limit:
            break
    return sorted(selected, key=lambda record: record.timestamp_seconds)


def _face_tile(record: FaceRecord, size: tuple[int, int]) -> Image.Image:
    with Image.open(record.crop_path) as source:
        return ImageOps.contain(source.convert("RGB"), size, Image.Resampling.LANCZOS)


def create_group_galleries(records: list[FaceRecord]) -> dict[str, Path]:
    reset_dir(config.GROUPS_DIR)
    grouped: dict[str, list[FaceRecord]] = defaultdict(list)
    for record in records:
        grouped[record.face_id].append(record)

    paths: dict[str, Path] = {}
    label_font = _font(22)
    for face_id, group in grouped.items():
        samples = select_clear_samples(group, limit=10)
        tile_w, image_h, label_h = 220, 185, 34
        columns = min(5, len(samples))
        rows = math.ceil(len(samples) / columns)
        canvas = Image.new("RGB", (columns * tile_w, rows * (image_h + label_h)), "black")
        draw = ImageDraw.Draw(canvas)
        for index, record in enumerate(samples):
            image = _face_tile(record, (tile_w, image_h))
            cell_x = (index % columns) * tile_w
            cell_y = (index // columns) * (image_h + label_h)
            canvas.paste(image, (cell_x + (tile_w - image.width) // 2, cell_y + (image_h - image.height) // 2))
            draw.text((cell_x + 7, cell_y + image_h + 4), short_timestamp(record.timestamp), fill="white", font=label_font)
        path = config.GROUPS_DIR / f"{face_id}.png"
        canvas.save(path, format="PNG", optimize=True)
        paths[face_id] = path
    return paths


def create_architecture() -> Path:
    width, height = 1500, 1120
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font, box_font = _font(42, bold=True), _font(30, bold=True)
    body_font = _font(23)
    draw.text((width // 2, 35), "Modular Video Face Analytics Pipeline", fill="#12355B", font=title_font, anchor="ma")
    stages = [
        ("1. Video acquisition", "yt-dlp, up to 1080p"),
        ("2. Frame sampling", "OpenCV, 1 frame per second"),
        ("3. Face detection", "InsightFace SCRFD"),
        ("4. Quality filtering", "size, focus and confidence"),
        ("5. Face representation", "ArcFace normalized embeddings"),
        ("6. Identity grouping", "DBSCAN over cosine distance"),
        ("7. Analytics and reporting", "CSV, JSON, PNG and LaTeX outputs"),
    ]
    box_w, box_h, gap = 920, 105, 31
    x = (width - box_w) // 2
    y = 105
    for index, (heading, detail) in enumerate(stages):
        draw.rounded_rectangle((x, y, x + box_w, y + box_h), radius=18, fill="#EAF2F8", outline="#2E75B6", width=4)
        draw.text((width // 2, y + 28), heading, fill="#12355B", font=box_font, anchor="mm")
        draw.text((width // 2, y + 73), detail, fill="#333333", font=body_font, anchor="mm")
        if index < len(stages) - 1:
            mid_x = width // 2
            draw.line((mid_x, y + box_h, mid_x, y + box_h + gap - 8), fill="#2E75B6", width=5)
            draw.polygon(
                [(mid_x - 11, y + box_h + gap - 18), (mid_x + 11, y + box_h + gap - 18), (mid_x, y + box_h + gap - 2)],
                fill="#2E75B6",
            )
        y += box_h + gap
    path = config.REPORT_ASSETS_DIR / "architecture.png"
    canvas.save(path, format="PNG", optimize=True)
    return path


def create_featured_faces(records: list[FaceRecord], counts: dict[str, int]) -> Path:
    grouped: dict[str, list[FaceRecord]] = defaultdict(list)
    for record in records:
        grouped[record.face_id].append(record)
    recurring = [face_id for face_id, count in counts.items() if count >= config.RECURRING_MIN_OCCURRENCES]
    featured = sorted(
        recurring,
        key=lambda face_id: max(record.quality_score for record in grouped[face_id]),
        reverse=True,
    )[:12]
    columns, tile_w, image_h, label_h = 4, 300, 220, 58
    rows = max(1, math.ceil(len(featured) / columns))
    canvas = Image.new("RGB", (columns * tile_w, rows * (image_h + label_h)), "white")
    draw = ImageDraw.Draw(canvas)
    label_font = _font(24, bold=True)
    small_font = _font(20)
    for index, face_id in enumerate(featured):
        best = max(grouped[face_id], key=lambda record: record.quality_score)
        image = _face_tile(best, (tile_w - 20, image_h - 10))
        x = (index % columns) * tile_w
        y = (index // columns) * (image_h + label_h)
        canvas.paste(image, (x + (tile_w - image.width) // 2, y + (image_h - image.height) // 2))
        draw.text((x + tile_w // 2, y + image_h + 4), face_id, fill="#12355B", font=label_font, anchor="ma")
        draw.text((x + tile_w // 2, y + image_h + 31), f"{counts[face_id]} accepted frames", fill="#444444", font=small_font, anchor="ma")
    if not featured:
        draw.text((canvas.width // 2, canvas.height // 2), "No recurring identities", fill="#555555", font=label_font, anchor="mm")
    path = config.REPORT_ASSETS_DIR / "featured_faces.png"
    canvas.save(path, format="PNG", optimize=True)
    return path


def create_occurrence_distribution(counts: dict[str, int]) -> Path:
    values = list(counts.values())
    width, height = 1500, 760
    left, right, top, bottom = 120, 70, 100, 120
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font, axis_font, small_font = _font(38, bold=True), _font(24), _font(20)
    draw.text((width // 2, 35), "Accepted Face Occurrences by Estimated Identity", fill="#12355B", font=title_font, anchor="ma")
    plot_w, plot_h = width - left - right, height - top - bottom
    draw.line((left, top, left, top + plot_h), fill="#333333", width=3)
    draw.line((left, top + plot_h, left + plot_w, top + plot_h), fill="#333333", width=3)
    max_value = max(values, default=1)
    bar_gap = 3
    bar_w = max(2, (plot_w - bar_gap * max(0, len(values) - 1)) // max(1, len(values)))
    for index, value in enumerate(values):
        x1 = left + index * (bar_w + bar_gap)
        bar_h = int((value / max_value) * (plot_h - 15))
        draw.rectangle((x1, top + plot_h - bar_h, x1 + bar_w, top + plot_h), fill="#3778B3")
    threshold_y = top + plot_h - int((config.RECURRING_MIN_OCCURRENCES / max_value) * (plot_h - 15))
    draw.line((left, threshold_y, left + plot_w, threshold_y), fill="#D9534F", width=3)
    draw.text((left + plot_w - 5, threshold_y - 8), "recurring threshold", fill="#D9534F", font=small_font, anchor="rs")
    for tick in range(0, max_value + 1, max(1, math.ceil(max_value / 5))):
        y = top + plot_h - int((tick / max_value) * (plot_h - 15))
        draw.text((left - 15, y), str(tick), fill="#333333", font=small_font, anchor="rm")
    draw.text((left + plot_w // 2, height - 55), f"Identity rank ({len(values)} estimated groups)", fill="#333333", font=axis_font, anchor="ma")
    draw.text((left, top - 18), "Accepted frames", fill="#333333", font=axis_font, anchor="ls")
    path = config.REPORT_ASSETS_DIR / "occurrence_distribution.png"
    canvas.save(path, format="PNG", optimize=True)
    return path


def create_all(records: list[FaceRecord], counts: dict[str, int]) -> dict[str, str]:
    config.REPORT_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    gallery_paths = create_group_galleries(records)
    architecture = create_architecture()
    featured = create_featured_faces(records, counts)
    distribution = create_occurrence_distribution(counts)
    top_face_id = next(iter(counts), None)
    top_gallery = gallery_paths.get(top_face_id) if top_face_id else None
    if top_gallery:
        shutil.copy2(top_gallery, config.REPORT_ASSETS_DIR / "top_identity.png")

    screenshot_map = {
        architecture: config.SCREENSHOTS_DIR / "01_pipeline_architecture.png",
        featured: config.SCREENSHOTS_DIR / "02_featured_faces.png",
        distribution: config.SCREENSHOTS_DIR / "04_occurrence_distribution.png",
    }
    if top_gallery:
        screenshot_map[top_gallery] = config.SCREENSHOTS_DIR / "03_top_identity.png"
    for source, target in screenshot_map.items():
        shutil.copy2(source, target)

    return {
        "architecture": str(architecture.resolve()),
        "featured_faces": str(featured.resolve()),
        "top_identity": str((config.REPORT_ASSETS_DIR / "top_identity.png").resolve()) if top_gallery else "",
        "occurrence_distribution": str(distribution.resolve()),
    }
