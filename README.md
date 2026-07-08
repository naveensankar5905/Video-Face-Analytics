# Modular Video Face Analytics

An independently implemented computer-vision pipeline that downloads one video, samples timestamped frames, detects and quality-filters faces, groups ArcFace embeddings into estimated identities, and produces reproducible statistics and report-ready visualizations.

The public repository at [Ilan-07/video-face-analytics](https://github.com/Ilan-07/video-face-analytics) was consulted only as an example of how to organize a multi-stage project. This repository uses its own implementation, quality rules, DBSCAN grouping method, outputs, and measured results.

## Pipeline

1. `download.py` downloads and merges a source stream at up to 1080p.
2. `extract_frames.py` samples frames at 1 FPS with timestamps.
3. `detect_faces.py` runs InsightFace SCRFD and ArcFace, then removes faces that are too small or blurred for reporting.
4. `recognize.py` groups normalized embeddings with DBSCAN over cosine distance and assigns stable Face IDs.
5. `analytics.py` generates counts, label-free checks, summary data, and LaTeX inputs.
6. `report_visuals.py` creates lossless architecture, featured-face, grouped-face, and occurrence-distribution PNGs.
7. `run_pipeline.py` orchestrates the stages and reuses valid intermediates.
8. `milestone2.py` reuses the generated frames and face IDs to create OCR text, image captions, searchable frame galleries, and JSON/CSV/SQLite metadata.

## Run

```powershell
python -m pip install -r requirements.txt
python run_pipeline.py --url "https://www.youtube.com/watch?v=d2g9HlwoC-s" --max-height 1080
```

Useful options:

```text
--reuse-video       Keep the existing downloaded source
--force             Rebuild every processing stage
--fps               Sampling frequency (default: 1)
--eps               DBSCAN cosine-distance threshold (default: 0.55)
--min-face-size     Minimum width and height in source pixels (default: 36)
--min-sharpness     Minimum Laplacian focus score (default: 15)
--fallback          Explicitly use the lower-quality OpenCV backend
```

The older command remains compatible:

```powershell
python src\pipeline.py --reuse-video
```

## Outputs

- `outputs/frames.csv`: frame index, timestamp, and image path.
- `outputs/faces.csv`: accepted detections with box, confidence, focus, quality, and Face ID.
- `outputs/identities.csv`: identity assignment for every accepted crop.
- `outputs/face_occurrences.csv`: ranked occurrence counts.
- `outputs/embeddings.npz`: accepted normalized face embeddings.
- `outputs/detection_stats.json`: candidate and rejection accounting.
- `outputs/summary.json`: final machine-readable results and validation checks.
- `outputs/report_assets/`: lossless figures used by the LaTeX report.
- `outputs/face_analysis_report.pdf`: final verified technical report.

## Validation

The project does not claim ground-truth accuracy, precision, or recall because no independently labelled identities were supplied. It reports two label-free diagnostics instead:

- same-frame identity conflicts, where one predicted identity is assigned twice in a single frame;
- mean within-group cosine similarity for groups containing at least two accepted crops.

Run the pure-logic test suite with:

```powershell
python -m pytest -q
```

## Milestone 2: OCR and visual understanding

Build the frame metadata repository from the Milestone 1 outputs:

```powershell
python milestone2.py build
```

For a quick smoke run:

```powershell
python milestone2.py build --limit 10 --caption-engine heuristic --force
```

Search OCR text and generate an HTML gallery of matching frames:

```powershell
python milestone2.py search "Welcome"
```

Milestone 2 outputs:

- `outputs/frame_metadata.json`: structured frame records with frame ID, timestamp, face IDs, OCR text, and caption.
- `outputs/frame_metadata.csv`: spreadsheet-friendly version of the same records.
- `outputs/frame_metadata.sqlite`: queryable SQLite repository for future milestones.
- `outputs/search_results/`: HTML galleries for OCR searches.
- `outputs/milestone2_technical_analysis.md`: OCR/captioning model notes, challenges, and samples.

## Milestone 3: Story generation and video intelligence

Generate scene-level story, summary, timeline, and enhanced frame metadata from the existing frame, face, and Milestone 2 outputs:

```powershell
python milestone3.py
```

Milestone 3 outputs:

- `outputs/milestone3_story.md`: chronological story plus prompt-engineering comparison.
- `outputs/milestone3_summary.md`: overall video summary and scene list.
- `outputs/milestone3_timeline.json` and `outputs/milestone3_timeline.csv`: significant events with timestamps.
- `outputs/frame_metadata_milestone3.json` and `outputs/frame_metadata_milestone3.csv`: enhanced metadata with story segment, event description, and scene index.
- `outputs/milestone3_technical_analysis.md`: methodology, selected models, and prompt strategy.
- `outputs/milestone3_intertitles.json`: OCR results for the detected line-title cards used as scene boundaries.

## Build the LaTeX report

After the pipeline has generated `outputs/report_metrics.tex` and the PNG assets, compile from the project root with Tectonic:

```powershell
tectonic -X compile face_analysis_report.tex --outdir outputs
```

The report reads all measured values from generated LaTeX inputs, so rerunning the pipeline and recompiling cannot leave an old Face ID or count in the conclusion.
