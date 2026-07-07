"""Public command-line orchestrator for the modular face analytics pipeline."""
from __future__ import annotations

import argparse
import csv

import numpy as np

import analytics
import config
import detect_faces
import download
import extract_frames
import recognize
from util import file_fingerprint, load_faces, load_frames, mark_stage, stage_needs_run


def _load_counts() -> dict[str, int]:
    with config.OCCURRENCES_CSV.open(newline="", encoding="utf-8") as handle:
        return {row["face_id"]: int(row["occurrences"]) for row in csv.DictReader(handle)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Modular video face analytics pipeline")
    parser.add_argument("--url", default=config.DEFAULT_URL)
    parser.add_argument("--max-height", type=int, default=config.DEFAULT_MAX_HEIGHT)
    parser.add_argument("--fps", type=float, default=config.DEFAULT_FPS)
    parser.add_argument("--eps", type=float, default=config.DEFAULT_EPS)
    parser.add_argument("--min-face-size", type=int, default=config.DEFAULT_MIN_FACE_SIZE)
    parser.add_argument("--min-sharpness", type=float, default=config.DEFAULT_MIN_SHARPNESS)
    parser.add_argument("--reuse-video", action="store_true", help="reuse outputs/video/source_video.*")
    parser.add_argument("--force", action="store_true", help="rerun every processing stage")
    parser.add_argument("--fallback", action="store_true", help="explicitly use the lower-quality OpenCV backend")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config.ensure_dirs()
    video_path, video_changed = download.download_video(
        args.url,
        max_height=args.max_height,
        reuse_video=args.reuse_video,
    )

    extract_payload = {"video": file_fingerprint(video_path), "fps": args.fps}
    extract_ran = video_changed or stage_needs_run(
        "extract", extract_payload, [config.FRAMES_CSV], args.force
    )
    if extract_ran:
        frames = extract_frames.extract(video_path, fps=args.fps)
        mark_stage("extract", extract_payload)
    else:
        frames = load_frames()
        print(f"[reuse] {len(frames)} extracted frames")

    detect_payload = {
        "frames": file_fingerprint(config.FRAMES_CSV),
        "min_face_size": args.min_face_size,
        "min_sharpness": args.min_sharpness,
        "fallback": args.fallback,
        "det_size": config.DETECTION_INPUT_SIZE,
    }
    detect_ran = extract_ran or stage_needs_run(
        "detect",
        detect_payload,
        [config.FACES_CSV, config.EMBEDDINGS_FILE, config.DETECTION_STATS_FILE],
        args.force,
    )
    if detect_ran:
        faces, embeddings, _ = detect_faces.detect(
            frames,
            min_face_size=args.min_face_size,
            min_sharpness=args.min_sharpness,
            fallback=args.fallback,
        )
        mark_stage("detect", detect_payload)
    else:
        faces = load_faces()
        embeddings = np.load(config.EMBEDDINGS_FILE)["embeddings"]
        print(f"[reuse] {len(faces)} accepted face crops")

    recognize_payload = {
        "embeddings": file_fingerprint(config.EMBEDDINGS_FILE),
        "detection_stats": file_fingerprint(config.DETECTION_STATS_FILE),
        "eps": args.eps,
    }
    recognize_ran = detect_ran or stage_needs_run(
        "recognize",
        recognize_payload,
        [config.IDENTITIES_CSV, config.OCCURRENCES_CSV],
        args.force,
    )
    if recognize_ran:
        counts = recognize.cluster(faces, embeddings, eps=args.eps)
        mark_stage("recognize", recognize_payload)
    else:
        faces = load_faces()
        counts = _load_counts()
        print(f"[reuse] {len(counts)} estimated identity groups")

    summary = analytics.run(
        video_path=video_path,
        frames=frames,
        records=faces,
        embeddings=embeddings,
        counts=counts,
        dataset_url=args.url,
        sampling_fps=args.fps,
        eps=args.eps,
        min_face_size=args.min_face_size,
        min_sharpness=args.min_sharpness,
    )
    most = summary["most_frequent_face"]
    print("=== FINAL RESULTS ===")
    print(f"Video resolution: {summary['video']['width']}x{summary['video']['height']}")
    print(f"Frames: {summary['total_extracted_frames']}")
    print(f"Accepted faces: {summary['total_accepted_faces']}")
    print(f"Estimated groups: {summary['total_estimated_groups']}")
    if most:
        print(f"Most frequent: {most['face_id']} ({most['occurrences']} accepted frames)")
    print(f"Summary: {config.SUMMARY_FILE}")


if __name__ == "__main__":
    main()
