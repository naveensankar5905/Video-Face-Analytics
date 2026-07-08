# Milestone 3 Story Generation

The video opens with a simple black title card announcing a London Underground challenge: an extravaganza covering all 11 lines on Tuesday 29 November 2016. The title establishes the purpose of the footage before the camera moves into the Underground network.

From 00:00:09 to 00:02:17, the Bakerloo Line section unfolds. After the title card, the video begins on London Underground platforms around Embankment. Trains arrive, pause, and leave while passengers wait with luggage and move along the platform.

From 00:02:18 to 00:04:38, the Central Line section unfolds. The journey moves to Central Line platforms, with red Central Line roundels visible and red-fronted trains entering and leaving the station.

From 00:04:39 to 00:05:48, the Circle Line section unfolds. A Circle Line section follows, showing platform views, train sides, and quieter moments between arrivals.

From 00:05:49 to 00:08:53, the District Line section unfolds. The District Line segment shows a busier open platform scene with several passengers boarding and passing near the camera.

From 00:08:54 to 00:10:10, the Hammersmith & City Line section unfolds. The Hammersmith & City section continues the platform sequence, focusing on a waiting train, signage, and passengers preparing to board.

From 00:10:11 to 00:12:22, the Jubilee Line section unfolds. The Jubilee Line section is marked by station signage and train movement through a more modern-looking platform area.

From 00:12:23 to 00:14:57, the Metropolitan Line section unfolds. The Metropolitan Line segment shows a larger platform space, train doors, staff, and passengers near information boards.

From 00:14:58 to 00:17:11, the Northern Line section unfolds. The Northern Line section opens with a title card and returns to platform views, where trains pass and passengers board in short bursts.

From 00:17:12 to 00:19:43, the Piccadilly Line section unfolds. The Piccadilly Line section shows deeper station platforms and a train moving past the camera, followed by a crowded boarding moment.

From 00:19:44 to 00:21:40, the Victoria Line section unfolds. The Victoria Line section shows repeated platform and train shots, with trains stopping close to the camera and leaving the platform.

From 00:21:41 to 00:23:36, the Waterloo & City Line section unfolds. The final section introduces the Waterloo & City Line and closes with more platform views and a train arriving near the end of the video.

Taken as a complete sequence, the video works like a chronological travel log. It moves line by line through the Underground, using title cards as chapter markers and platform footage as evidence of each stop. The recurring visual pattern is consistent: signage confirms the line or station, trains arrive or depart, passengers wait or board, and the camera advances to the next part of the network until the final Waterloo & City segment closes the tour.

## Prompt Engineering Comparison

| Approach | Prompt style | Result | Strength | Limitation |
| --- | --- | --- | --- | --- |
| Caption concatenation | "Write a story from these frame captions in timestamp order." | Produces a readable narrative but repeats similar platform/train details. | Simple and preserves chronology. | Weak at detecting chapter boundaries unless timestamps or intertitles are included. |
| Chunked scene prompts | "Summarize captions between each title card, then combine the scene summaries." | Produces cleaner line-by-line story segments. | Best fit for this video because the intertitles define 11 chapters. | Depends on reliable title-card OCR. |
| Timeline-first prompt | "Create key events first, then write a story from the event timeline." | Produces the most concise and coherent story. | Good for summary and event extraction. | Less descriptive than full caption-level generation. |

Selected strategy: chunked scene prompts followed by a timeline-first refinement. This kept the story chronological while reducing repetition from visually similar train-platform captions.
