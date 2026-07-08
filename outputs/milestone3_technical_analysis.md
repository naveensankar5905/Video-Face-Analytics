# Milestone 3 Technical Analysis

## Methodology adopted

The Milestone 3 process used the 1417 timestamped frames from Milestone 1 and the face IDs produced by Milestone 2/Milestone 1 metadata. Because the available Milestone 2 caption file was a two-frame smoke run, the full-video story was generated at scene level rather than from only those two records.

Dark title-card frames were detected by measuring frame brightness. Consecutive dark frames were grouped, then EasyOCR was applied to the midpoint frame of each group to extract line names. These intertitles became scene boundaries. Frame-level metadata was then enhanced by assigning each frame to the appropriate scene segment and adding a story segment, event description, and scene index.

## Models and approaches selected

- EasyOCR was used for intertitle text extraction because it was already part of the Milestone 2 OCR pipeline.
- Existing SCRFD/ArcFace face IDs were reused instead of re-running face recognition.
- Scene segmentation used a deterministic title-card heuristic, which is suitable here because the video explicitly separates the 11 Underground lines with black intertitles.
- Narrative generation used structured prompt templates over scene summaries rather than unconstrained generation from raw frame captions.

## Prompt engineering strategy

Three prompt styles were compared: direct caption concatenation, chunked scene prompts, and timeline-first prompting. The selected approach combined chunked scene prompts with timeline-first refinement because it preserved chronological order and avoided repetitive train-platform sentences.

## Extracted intertitles

- `00:00:04`: London Underground Extravaganza All 11 Lines! Tuesday 29 November 2016 (confidence: 0.934)
- `00:02:19`: Central Line (confidence: 0.911)
- `00:04:40`: Circle Line (confidence: 0.999)
- `00:05:50`: District Line (confidence: 0.964)
- `00:08:55`: Hammersmith & City Line (confidence: 0.932)
- `00:10:12`: Jubilee Line (confidence: 0.994)
- `00:12:25`: Metropolitan Line (confidence: 0.964)
- `00:14:59`: Northern Line (confidence: 1.000)
- `00:17:13`: Piccadilly Line (confidence: 0.979)
- `00:19:46`: Victoria Line (confidence: 1.000)
- `00:21:42`: Waterloo & City Line (confidence: 0.580)

## Output files

- Story: `C:\Users\R.S.Naveensankar\Desktop\college\Intern\task 4\outputs\milestone3_story.md`
- Summary: `C:\Users\R.S.Naveensankar\Desktop\college\Intern\task 4\outputs\milestone3_summary.md`
- Timeline JSON: `C:\Users\R.S.Naveensankar\Desktop\college\Intern\task 4\outputs\milestone3_timeline.json`
- Timeline CSV: `C:\Users\R.S.Naveensankar\Desktop\college\Intern\task 4\outputs\milestone3_timeline.csv`
- Enhanced metadata JSON: `C:\Users\R.S.Naveensankar\Desktop\college\Intern\task 4\outputs\frame_metadata_milestone3.json`
- Enhanced metadata CSV: `C:\Users\R.S.Naveensankar\Desktop\college\Intern\task 4\outputs\frame_metadata_milestone3.csv`
