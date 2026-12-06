# Segment Caption Task

## Purpose

`segment_caption_chunk_task` writes a structured caption for each video segment: a short
summary plus a chronological list of computer-use actions (clicks, typing, menu choices). It
reads timestamped frames from the segment and, when there is narration, the segment transcript.

## Segments in the data flow

The data flow (`flow/data_flow.py`) runs no shot detection and no LLM audio segmentation.
`segment_plan_task` (`flow/subtask.py`) plans the segments with `segment_plan.py`:

1. One ffmpeg `silencedetect` pass finds pauses in the audio (`silence_db`, `silence_min_sec`).
2. `plan_cuts()` aims each cut `target_sec` (20 s) after the previous one and moves it to the
   middle of the nearest pause within `window_sec` (6 s), so segments end between sentences.
   With no pause in reach it cuts at the target. Segments stay within `min_sec`..`max_sec`
   (8..30 s); a short last piece joins the one before. Silent videos get even 20 s chunks.
3. The plan is stored as an `AutoshotArtifact` (`metadata["segments"]` holds the frame
   ranges) and handed to preprocessing, which cuts one WAV per segment: each segment has
   exactly one ASR chunk.
4. `build_segments()` turns each range into an `AudioSegmentArtifact` tagged
   `metadata["source"] == "plan"`, with the ASR text of that range (empty when silent).
   Ids derive from the video id, so re-runs reuse ids and cache keys.

The limits live under `segment_plan` in `tasks.yaml`. `preprocess()` persists the segments,
since the caption artifacts reference them.

## How It Works

The task implementation is `SegmentCaptionTask` in `main.py`.

1. `preprocess()` receives a batch of `AudioSegmentArtifact` objects (persisting planned ones).
2. `execute()` streams the source video from MinIO once for the batch.
3. For each segment, it picks `n_frames` (8) evenly spaced frame indices with
   `get_segment_frame_indices()` and reads them as WebP data URLs with `FastFrameReader`.
4. It sends `CAPTION_SYSTEM_PROMPT` and, per segment, "Frame N at HH:MM:SS.mmm:" labels with
   each image, then the narrator transcript or a note that there is none
   (`segment_user_content()`), asking for the `OutputCaptionSegment` JSON schema.
5. Calls run concurrently, bounded by `max_concurrent` from `tasks.yaml`, against the model in
   `tasks.yaml` (`lfm3-omni-2b` on the local llama.cpp server for the data flow).
6. It creates `SegmentCaptionArtifact` objects with `summary_caption` and `event_captions`.
7. `postprocess()` persists each artifact.

## Input

Type: `list[AudioSegmentArtifact]`

| Field | Meaning |
|-------|---------|
| `start_sec` and `end_sec` | Time range for frame sampling. |
| `audio_text` | Transcript sent as text context (may be empty). |
| `related_video_minio_url` | Source video for frame extraction. |
| `related_video_fps` | Used to convert time to frame indices. |

## Output

Type: `tuple[list[SegmentCaptionArtifact], CostTracker]`

| Output | Meaning |
|--------|---------|
| `SegmentCaptionArtifact` list | Captioned video segments with timing and text. |
| `CostTracker` | LLM usage and cost. |

Important artifact fields are `summary_caption`, `event_captions`, `audio_text`, `start_frame`, `end_frame`, `start_sec`, `end_sec`, and `related_audio_segment_artifact_id`.

## Dask Parallelization

The flow splits audio segments into `segment_batches` and calls `segment_caption_chunk_task.map(segment_batches)`. Dask parallelizes across batches. Within each batch, the task uses `asyncio.gather()` with a semaphore, so several segment-level VLM requests can run concurrently on one Dask worker.

## Algorithm Details

This task creates the textual foundation for the KG pipeline:

1. Sample a fixed number of visual frames from the segment interval.
2. Combine sampled visual evidence with ASR transcript text.
3. Ask the VLM for one coherent segment summary, capped by prompt instructions.
4. Ask for multiple short event captions, each representing one atomic observation.
5. Preserve both outputs. The summary is used for event-level KG nodes and embeddings. The event captions are later promoted to micro-events in `kg_graph`.

## Downstream Consumers

`segment_embedding_task`, `segment_caption_embedding_task`, and `kg_graph` consume `SegmentCaptionArtifact` objects.
