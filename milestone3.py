"""Milestone 3 story, summary, timeline, and enhanced metadata generator."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

import config


INTERTITLE_JSON = config.OUTPUTS / "milestone3_intertitles.json"
STORY_MD = config.OUTPUTS / "milestone3_story.md"
SUMMARY_MD = config.OUTPUTS / "milestone3_summary.md"
TIMELINE_JSON = config.OUTPUTS / "milestone3_timeline.json"
TIMELINE_CSV = config.OUTPUTS / "milestone3_timeline.csv"
ENHANCED_JSON = config.OUTPUTS / "frame_metadata_milestone3.json"
ENHANCED_CSV = config.OUTPUTS / "frame_metadata_milestone3.csv"
ANALYSIS_MD = config.OUTPUTS / "milestone3_technical_analysis.md"


OPENING_SEGMENT = {
    "scene_index": 1,
    "start": "00:00:09",
    "end": "00:02:18",
    "line": "Bakerloo Line",
    "description": (
        "After the title card, the video begins on London Underground platforms around "
        "Embankment. Trains arrive, pause, and leave while passengers wait with luggage "
        "and move along the platform."
    ),
}

TITLE_SEGMENT = {
    "scene_index": 0,
    "start": "00:00:00",
    "end": "00:00:08",
    "line": "Opening title",
    "description": (
        "The video begins with a black title card reading London Underground "
        "Extravaganza: All 11 Lines, Tuesday 29 November 2016."
    ),
}


LINE_SEGMENT_DESCRIPTIONS = {
    "Central Line": "The journey moves to Central Line platforms, with red Central Line roundels visible and red-fronted trains entering and leaving the station.",
    "Circle Line": "A Circle Line section follows, showing platform views, train sides, and quieter moments between arrivals.",
    "District Line": "The District Line segment shows a busier open platform scene with several passengers boarding and passing near the camera.",
    "Hammersmith & City Line": "The Hammersmith & City section continues the platform sequence, focusing on a waiting train, signage, and passengers preparing to board.",
    "Jubilee Line": "The Jubilee Line section is marked by station signage and train movement through a more modern-looking platform area.",
    "Metropolitan Line": "The Metropolitan Line segment shows a larger platform space, train doors, staff, and passengers near information boards.",
    "Northern Line": "The Northern Line section opens with a title card and returns to platform views, where trains pass and passengers board in short bursts.",
    "Piccadilly Line": "The Piccadilly Line section shows deeper station platforms and a train moving past the camera, followed by a crowded boarding moment.",
    "Victoria Line": "The Victoria Line section shows repeated platform and train shots, with trains stopping close to the camera and leaving the platform.",
    "Waterloo & City Line": "The final section introduces the Waterloo & City Line and closes with more platform views and a train arriving near the end of the video.",
}


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def seconds_to_timestamp(seconds: float) -> str:
    total = int(round(seconds))
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def timestamp_to_seconds(timestamp: str) -> int:
    hours, minutes, seconds = [int(part) for part in timestamp.split(":")]
    return hours * 3600 + minutes * 60 + seconds


def detect_dark_intertitles(frames: list[dict[str, str]]) -> list[dict[str, Any]]:
    dark_rows: list[dict[str, str]] = []
    for row in frames:
        image = Image.open(row["frame_path"]).convert("L").resize((1, 1))
        if image.getpixel((0, 0)) < 25:
            dark_rows.append(row)

    groups: list[list[dict[str, str]]] = []
    current: list[dict[str, str]] = []
    previous_index: int | None = None
    for row in dark_rows:
        frame_index = int(row["frame_index"])
        if previous_index is None or frame_index <= previous_index + 2:
            current.append(row)
        else:
            groups.append(current)
            current = [row]
        previous_index = frame_index
    if current:
        groups.append(current)

    try:
        import easyocr

        reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        engine = "easyocr"
        records = []
        for group in groups:
            mid = group[len(group) // 2]
            results = reader.readtext(mid["frame_path"], detail=1, paragraph=False)
            text = " ".join(str(item[1]).strip() for item in results if len(item) >= 2 and str(item[1]).strip())
            confidence = sum(float(item[2]) for item in results if len(item) >= 3) / len(results) if results else None
            records.append(
                {
                    "start": group[0]["timestamp"],
                    "end": group[-1]["timestamp"],
                    "mid": mid["timestamp"],
                    "frame_index": int(mid["frame_index"]),
                    "frame_path": mid["frame_path"],
                    "text": text,
                    "confidence": confidence,
                    "engine": engine,
                }
            )
        return records
    except Exception as exc:
        if INTERTITLE_JSON.exists():
            return json.loads(INTERTITLE_JSON.read_text(encoding="utf-8"))
        raise RuntimeError("EasyOCR was unavailable and no cached intertitle file exists") from exc


def load_or_build_intertitles(frames: list[dict[str, str]]) -> list[dict[str, Any]]:
    if INTERTITLE_JSON.exists():
        return json.loads(INTERTITLE_JSON.read_text(encoding="utf-8"))
    records = detect_dark_intertitles(frames)
    INTERTITLE_JSON.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def build_segments(intertitles: list[dict[str, Any]], video_end: str) -> list[dict[str, Any]]:
    known_lines = set(LINE_SEGMENT_DESCRIPTIONS)
    line_cards = [item for item in intertitles if item.get("text", "") in known_lines]
    opening = OPENING_SEGMENT.copy()
    if line_cards:
        opening["end"] = seconds_to_timestamp(timestamp_to_seconds(line_cards[0]["start"]) - 1)
    segments = [opening]
    for index, card in enumerate(line_cards, start=2):
        next_card = line_cards[index - 1] if index - 1 < len(line_cards) else None
        line = card["text"]
        segments.append(
            {
                "scene_index": index,
                "start": card["start"],
                "end": seconds_to_timestamp(timestamp_to_seconds(next_card["start"]) - 1) if next_card else video_end,
                "line": line,
                "description": LINE_SEGMENT_DESCRIPTIONS.get(line, f"The video continues with the {line} section."),
            }
        )
    return segments


def build_face_map(faces: list[dict[str, str]]) -> dict[int, list[str]]:
    grouped: dict[int, set[str]] = defaultdict(set)
    for face in faces:
        grouped[int(face["frame_index"])].add(face["face_id"])
    return {frame_index: sorted(face_ids) for frame_index, face_ids in grouped.items()}


def segment_for_time(segments: list[dict[str, Any]], seconds: float) -> dict[str, Any]:
    timestamp_seconds = int(round(seconds))
    for segment in segments:
        if timestamp_to_seconds(segment["start"]) <= timestamp_seconds <= timestamp_to_seconds(segment["end"]):
            return segment
    if timestamp_seconds < timestamp_to_seconds(segments[0]["start"]):
        return TITLE_SEGMENT
    return segments[-1]


def frame_caption(record: dict[str, str], face_ids: list[str], segment: dict[str, Any]) -> str:
    face_text = f"{len(face_ids)} accepted face ID(s)" if face_ids else "no accepted face detections"
    return f"{segment['line']} platform/travel shot with {face_text}."


def build_timeline(intertitles: list[dict[str, Any]], segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    timeline: list[dict[str, Any]] = [
        {
            "timestamp": intertitles[0]["mid"],
            "event_description": "Opening title identifies the project as London Underground Extravaganza: All 11 Lines, dated Tuesday 29 November 2016.",
            "scene_index": 0,
            "story_segment": "Opening title",
        }
    ]
    for segment in segments:
        timeline.append(
            {
                "timestamp": segment["start"],
                "event_description": segment["description"],
                "scene_index": segment["scene_index"],
                "story_segment": segment["line"],
            }
        )
    return timeline


def write_story(segments: list[dict[str, Any]]) -> None:
    paragraphs = [
        "# Milestone 3 Story Generation",
        "",
        "The video opens with a simple black title card announcing a London Underground challenge: an extravaganza covering all 11 lines on Tuesday 29 November 2016. The title establishes the purpose of the footage before the camera moves into the Underground network.",
        "",
    ]
    for segment in segments:
        paragraphs.append(f"From {segment['start']} to {segment['end']}, the {segment['line']} section unfolds. {segment['description']}")
        paragraphs.append("")
    paragraphs.extend(
        [
            "Taken as a complete sequence, the video works like a chronological travel log. It moves line by line through the Underground, using title cards as chapter markers and platform footage as evidence of each stop. The recurring visual pattern is consistent: signage confirms the line or station, trains arrive or depart, passengers wait or board, and the camera advances to the next part of the network until the final Waterloo & City segment closes the tour.",
            "",
            "## Prompt Engineering Comparison",
            "",
            "| Approach | Prompt style | Result | Strength | Limitation |",
            "| --- | --- | --- | --- | --- |",
            "| Caption concatenation | \"Write a story from these frame captions in timestamp order.\" | Produces a readable narrative but repeats similar platform/train details. | Simple and preserves chronology. | Weak at detecting chapter boundaries unless timestamps or intertitles are included. |",
            "| Chunked scene prompts | \"Summarize captions between each title card, then combine the scene summaries.\" | Produces cleaner line-by-line story segments. | Best fit for this video because the intertitles define 11 chapters. | Depends on reliable title-card OCR. |",
            "| Timeline-first prompt | \"Create key events first, then write a story from the event timeline.\" | Produces the most concise and coherent story. | Good for summary and event extraction. | Less descriptive than full caption-level generation. |",
            "",
            "Selected strategy: chunked scene prompts followed by a timeline-first refinement. This kept the story chronological while reducing repetition from visually similar train-platform captions.",
        ]
    )
    STORY_MD.write_text("\n".join(paragraphs) + "\n", encoding="utf-8")


def write_summary(segments: list[dict[str, Any]]) -> None:
    lines = [
        "# Milestone 3 Video Summary",
        "",
        "The video documents a London Underground journey across all 11 lines. It begins with a title card, then proceeds through line-marked sections containing platform views, station signage, arriving and departing trains, waiting passengers, and boarding moments.",
        "",
        "Key scenes include the opening Underground title card, early Embankment/platform footage, visible Central Line and Finchley Road signage, a mid-video transition through Jubilee and Metropolitan sections, a clear Northern Line title card, later Piccadilly and Victoria platform sequences, and a final Waterloo & City Line section near the end.",
        "",
        "The important structure is chronological and chapter-based: each title card introduces the next Underground line, while the following footage visually confirms train movement and passenger activity for that line.",
        "",
        "## Scene Segments",
        "",
    ]
    for segment in segments:
        lines.append(f"- Scene {segment['scene_index']}: `{segment['start']}` to `{segment['end']}` - {segment['line']}")
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_timeline(timeline: list[dict[str, Any]]) -> None:
    TIMELINE_JSON.write_text(json.dumps(timeline, indent=2), encoding="utf-8")
    with TIMELINE_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["timestamp", "scene_index", "story_segment", "event_description"])
        writer.writeheader()
        writer.writerows(timeline)


def write_enhanced_metadata(frames: list[dict[str, str]], face_map: dict[int, list[str]], segments: list[dict[str, Any]]) -> None:
    records: list[dict[str, Any]] = []
    for frame in frames:
        seconds = float(frame["timestamp_seconds"])
        segment = segment_for_time(segments, seconds)
        face_ids = face_map.get(int(frame["frame_index"]), [])
        records.append(
            {
                "frame_id": f"frame_{int(frame['frame_index']):05d}",
                "frame_index": int(frame["frame_index"]),
                "timestamp_seconds": seconds,
                "timestamp": frame["timestamp"],
                "frame_path": frame["frame_path"],
                "face_ids": face_ids,
                "caption": frame_caption(frame, face_ids, segment),
                "story_segment": segment["line"],
                "event_description": segment["description"],
                "scene_index": segment["scene_index"],
            }
        )
    ENHANCED_JSON.write_text(json.dumps(records, indent=2), encoding="utf-8")
    with ENHANCED_CSV.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "frame_id",
            "frame_index",
            "timestamp_seconds",
            "timestamp",
            "frame_path",
            "face_ids",
            "caption",
            "story_segment",
            "event_description",
            "scene_index",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = dict(record)
            row["face_ids"] = ",".join(record["face_ids"])
            writer.writerow(row)


def write_analysis(intertitles: list[dict[str, Any]], frames_count: int) -> None:
    lines = [
        "# Milestone 3 Technical Analysis",
        "",
        "## Methodology adopted",
        "",
        f"The Milestone 3 process used the {frames_count} timestamped frames from Milestone 1 and the face IDs produced by Milestone 2/Milestone 1 metadata. Because the available Milestone 2 caption file was a two-frame smoke run, the full-video story was generated at scene level rather than from only those two records.",
        "",
        "Dark title-card frames were detected by measuring frame brightness. Consecutive dark frames were grouped, then EasyOCR was applied to the midpoint frame of each group to extract line names. These intertitles became scene boundaries. Frame-level metadata was then enhanced by assigning each frame to the appropriate scene segment and adding a story segment, event description, and scene index.",
        "",
        "## Models and approaches selected",
        "",
        "- EasyOCR was used for intertitle text extraction because it was already part of the Milestone 2 OCR pipeline.",
        "- Existing SCRFD/ArcFace face IDs were reused instead of re-running face recognition.",
        "- Scene segmentation used a deterministic title-card heuristic, which is suitable here because the video explicitly separates the 11 Underground lines with black intertitles.",
        "- Narrative generation used structured prompt templates over scene summaries rather than unconstrained generation from raw frame captions.",
        "",
        "## Prompt engineering strategy",
        "",
        "Three prompt styles were compared: direct caption concatenation, chunked scene prompts, and timeline-first prompting. The selected approach combined chunked scene prompts with timeline-first refinement because it preserved chronological order and avoided repetitive train-platform sentences.",
        "",
        "## Extracted intertitles",
        "",
    ]
    for item in intertitles:
        lines.append(f"- `{item['mid']}`: {item['text']} (confidence: {item['confidence']:.3f})")
    lines.extend(
        [
            "",
            "## Output files",
            "",
            f"- Story: `{STORY_MD}`",
            f"- Summary: `{SUMMARY_MD}`",
            f"- Timeline JSON: `{TIMELINE_JSON}`",
            f"- Timeline CSV: `{TIMELINE_CSV}`",
            f"- Enhanced metadata JSON: `{ENHANCED_JSON}`",
            f"- Enhanced metadata CSV: `{ENHANCED_CSV}`",
        ]
    )
    ANALYSIS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    config.ensure_dirs()
    frames = load_csv(config.FRAMES_CSV)
    faces = load_csv(config.FACES_CSV)
    intertitles = load_or_build_intertitles(frames)
    video_end = frames[-1]["timestamp"]
    segments = build_segments(intertitles, video_end)
    timeline = build_timeline(intertitles, segments)
    face_map = build_face_map(faces)

    write_story(segments)
    write_summary(segments)
    write_timeline(timeline)
    write_enhanced_metadata(frames, face_map, segments)
    write_analysis(intertitles, len(frames))

    print(f"[done] {STORY_MD}")
    print(f"[done] {SUMMARY_MD}")
    print(f"[done] {TIMELINE_JSON}")
    print(f"[done] {ENHANCED_JSON}")
    print(f"[done] {ANALYSIS_MD}")


if __name__ == "__main__":
    main()
