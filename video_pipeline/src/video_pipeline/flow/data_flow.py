"""Data-only Prefect flow: build a local training corpus for a single video.

This reuses the processing stages of ``single_video_processing_flow`` but stops
after ASR and segment captions: one caption per segment, from 8 evenly spaced frames plus
the segment's transcript. There is no per-frame caption or OCR. There is no shot detection: segments
are ~20 s chunks that end at pauses in speech (``segment_plan_task``), so silent videos get
segment captions too and each segment lines up with exactly one ASR chunk.
No embeddings, vector stores, Elasticsearch, ArangoDB or knowledge graph stage
is run; the results are exported as JSON/JSONL files.
"""

from __future__ import annotations

from typing import Any, cast

from prefect import flow, get_run_logger
from prefect_dask import DaskTaskRunner  # type: ignore

from video_pipeline.config import get_settings
from video_pipeline.core.artifact import AutoshotArtifact
from video_pipeline.core.client.progress import HTTPProgressTracker, RunStatus, StageRegistry
from video_pipeline.flow.batch_helper import make_batches
from video_pipeline.flow.data_export import (
    build_asr_records,
    build_manifest,
    build_segment_records,
    export_video_data,
)
from video_pipeline.flow.main import (
    TimingRegistry,
    run_asr,
    run_preprocess,
    run_segment_caption,
    run_video_registration,
)
from video_pipeline.flow.subtask import PLAN_LIMITS, SEGMENT_PLAN_CONFIG, segment_plan_task
from video_pipeline.task.asr.main import ASR_CONFIG
from video_pipeline.task.segment_caption.main import SEGMENT_CAPTION_CONFIG
from video_pipeline.task.segment_caption.segment_plan import build_segments
from video_pipeline.task.video.main import VideoInput


@flow(
    name="Video Data Flow",
    description="Build a data-only training corpus export for a single video",
    log_prints=True,
    # The return value is a small summary; only the tasks' cached results need storing.
    persist_result=False,
    result_storage="s3-bucket/result-storage",
    retries=1,
    task_runner=DaskTaskRunner(  # type:ignore
        cluster_kwargs=get_settings().dask.to_cluster_kwargs()
    ),
)
async def video_data_flow(
    video_id: str,
    user_id: str,
    video_file_path: str,
    export_dir: str = "/data/cua_export",
    tracker_url: str = "",
) -> dict[str, Any]:
    """Process one video and write a local data-only corpus export."""
    logger = get_run_logger()
    timing = TimingRegistry()

    video_input = VideoInput(user_id=user_id, video_id=video_id, video_s3_url=video_file_path)

    tracker: HTTPProgressTracker | None = None
    if tracker_url:
        tracker = HTTPProgressTracker(base_url=tracker_url)
        await tracker.start_video(video_id, StageRegistry.all_stage_names())

    try:
        video_artifact = await run_video_registration(video_input, tracker, video_id, timing)

        # Segments: ~20 s chunks that end at pauses in speech (no shot detection). The plan
        # goes to preprocessing, so each segment gets exactly one audio chunk.
        with timing.record("Segment Plan") as t:
            t.start()
            plan_kwargs = SEGMENT_PLAN_CONFIG.additional_kwargs
            limits = {k: float(plan_kwargs[k]) for k in PLAN_LIMITS if k in plan_kwargs}
            plan_fut = segment_plan_task.submit(video_artifact, limits)  # type: ignore
            segment_plan = cast(AutoshotArtifact, plan_fut.result())
            t.stop()
        plan_info = {
            k: (segment_plan.metadata or {}).get(k)
            for k in ("duration_sec", "has_audio", "n_pauses", "limits")
        }
        n_planned = len((segment_plan.metadata or {}).get("segments", []))
        logger.info(f"[DataFlow] segment plan: {n_planned} segment(s) | {plan_info}")

        # run_preprocess has already waited for the preprocess task, so later stages only
        # need plan_fut for ordering. (main.py submits preprocess a second time; here that
        # would extract every audio chunk again and leave those temp WAVs undeleted.)
        asr_batches, _ = await run_preprocess(segment_plan, plan_fut, timing)
        preprocess_fut = plan_fut

        # ASR only for videos with an audio stream; silent videos get captions from frames.
        asr_results: list = []
        if asr_batches:
            asr_results, _ = await run_asr(asr_batches, preprocess_fut, tracker, video_id, timing)

        segments = build_segments(segment_plan, asr_results)
        segment_batch_size: int = 5
        segment_caption_results, _, _ = await run_segment_caption(
            make_batches(segments, segment_batch_size), segments, tracker, video_id, timing
        )

        asr_records = build_asr_records(asr_results)
        segment_records = build_segment_records(segments, segment_caption_results, asr_results)
        # No image branch: the caption frames are recomputable from the kept video
        # (start_frame..end_frame, n_frames evenly spaced).
        image_records: list[dict[str, Any]] = []

        manifest = build_manifest(
            video_id=video_id,
            user_id=user_id,
            source_path=video_file_path,
            video_artifact=video_artifact,
            segment_plan=plan_info,
            timing=timing,
            asr_model=str(ASR_CONFIG.additional_kwargs.get("model_name", "")),
            segment_caption_model=str(SEGMENT_CAPTION_CONFIG.additional_kwargs.get("model", "")),
            image_caption_model="",
            counts={
                "asr": len(asr_records),
                "segments": len(segment_records),
                "images": len(image_records),
            },
        )

        paths = export_video_data(
            export_dir, video_id, manifest, asr_records, segment_records, image_records
        )

        logger.info(
            f"[DataFlow] Export complete | video_id={video_id} | "
            f"asr={len(asr_records)} | segments={len(segment_records)} | "
            f"images={len(image_records)} | dir={export_dir}/{video_id}"
        )

        if tracker:
            await tracker.complete_run(video_id)

        return {"export_dir": f"{export_dir}/{video_id}", "files": paths}

    except Exception as e:
        if tracker:
            await tracker.complete_run(video_id, RunStatus.FAILED, str(e))
        logger.exception(f"Data flow failed for video {video_id}: {e}")
        raise
