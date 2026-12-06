import ffmpeg
from prefect import get_run_logger, task

from video_pipeline.config import get_settings
from video_pipeline.core.artifact import AutoshotArtifact, VideoArtifact
from video_pipeline.core.client.storage.minio import MinioStorageClient
from video_pipeline.core.client.storage.pg.runtime import (
    get_postgres_client,
    shutdown_postgres_client,
)
from video_pipeline.core.storage.pg_tracker import ArtifactPersistentVisitor
from video_pipeline.task.asr.helper import extract_single_audio_segment
from video_pipeline.task.asr.main import ASRItem
from video_pipeline.task.base.base_task import TaskConfig
from video_pipeline.task.image_extraction.helper import get_segment_frame_indices
from video_pipeline.task.image_extraction.main import ImageItem
from video_pipeline.task.segment_caption.segment_plan import (
    parse_silences,
    plan_artifact_id,
    plan_segments,
)

PREPROCESS_CONFIG = TaskConfig.from_yaml("video_preprocess")
_base_kwargs = PREPROCESS_CONFIG.to_task_kwargs()
SEGMENT_PLAN_CONFIG = TaskConfig.from_yaml("segment_plan")
PLAN_LIMITS = ("target_sec", "window_sec", "min_sec", "max_sec")


def detect_pauses(
    video_path: str, duration_sec: float, silence_db: float, silence_min_sec: float
) -> list[tuple[float, float]]:
    """Pauses in the audio track, from one ffmpeg silencedetect pass."""
    detect = f"silencedetect=n={silence_db}dB:d={silence_min_sec}"
    _, log = (
        ffmpeg.input(video_path)
        .output("-", format="null", vn=None, af=detect)
        .run(capture_stdout=True, capture_stderr=True)
    )
    return parse_silences(log.decode(errors="replace"), duration_sec)


@task(**SEGMENT_PLAN_CONFIG.to_task_kwargs())  # type: ignore
async def segment_plan_task(
    video_artifact: VideoArtifact, limits: dict[str, float]
) -> AutoshotArtifact:
    """Cut the video into ~target_sec segments that end at pauses in speech.

    The plan is persisted as an AutoshotArtifact whose metadata["segments"] holds the frame
    ranges, the shape preprocessing and ASR read; no shot detection runs. ``limits`` holds
    the plan_cuts limits (a parameter so it is part of the cache key).
    """
    logger = get_run_logger()
    settings = get_settings()
    kwargs = SEGMENT_PLAN_CONFIG.additional_kwargs
    minio_client = MinioStorageClient(
        endpoint=settings.minio.endpoint,
        access_key=settings.minio.access_key,
        secret_key=settings.minio.secret_key,
        secure=settings.minio.secure,
    )
    async with minio_client.fetch_object_from_s3(
        s3_url=video_artifact.video_minio_url,
        suffix=f".{video_artifact.video_extension}",
    ) as video_path:
        probe = ffmpeg.probe(str(video_path))
        duration = float(probe.get("format", {}).get("duration") or 0.0)
        has_audio = any(s.get("codec_type") == "audio" for s in probe.get("streams", []))
        pauses = (
            detect_pauses(
                str(video_path),
                duration,
                float(kwargs.get("silence_db", -35)),
                float(kwargs.get("silence_min_sec", 0.4)),
            )
            if has_audio
            else []
        )

    segments = plan_segments(duration, video_artifact.fps, pauses, **limits)
    plan = AutoshotArtifact(
        artifact_id=plan_artifact_id(video_artifact.video_id),
        related_video_id=video_artifact.video_id,
        related_video_extension=video_artifact.video_extension,
        related_video_fps=video_artifact.fps,
        related_video_minio_url=video_artifact.video_minio_url,
        user_id=video_artifact.user_id,
        metadata={
            "segments": segments,
            "source": "segment_plan",
            "duration_sec": round(duration, 3),
            "has_audio": has_audio,
            "n_pauses": len(pauses),
            "limits": dict(limits),
        },
    )
    postgres_client = await get_postgres_client()
    try:
        visitor = ArtifactPersistentVisitor(minio_client, postgres_client)
        await visitor.visit_artifact(plan)
    finally:
        await shutdown_postgres_client(postgres_client)
    logger.info(
        f"[SegmentPlan] {duration:.1f}s, audio={has_audio}, {len(pauses)} pause(s) "
        f"-> {len(segments)} segment(s)"
    )
    return plan


@task(**_base_kwargs)  # type: ignore
async def preprocess_video_task(
    autoshot_artifact: AutoshotArtifact,
) -> tuple[list[list[ASRItem]], list[list[ImageItem]]]:
    """Download the video once and prepare both ASR and image extraction inputs.

    For each segment in autoshot_artifact.metadata["segments"] (shots, or the segment plan):
    - Extracts one WAV audio chunk  → ASRItem
    - Computes N representative frame indices → N ImageItems

    Returns batches for independent fan-out:
    - asr_batches:   list[list[ASRItem]]   — each batch goes to asr_chunk_task
    - image_batches: list[list[ImageItem]] — each batch goes to image_chunk_task

    Batch sizes and frames per segment are configurable via tasks.yaml:
    - asr_batch_size: number of audio segments per ASR batch
    - image_batch_size: number of frames per image extraction batch
    - frames_per_segment: number of representative frames to extract per segment

    Audio temp files are owned by asr_chunk_task and deleted after inference.
    Frame bytes are extracted lazily inside image_chunk_task.preprocess().
    """
    logger = get_run_logger()
    settings = get_settings()

    kwargs = PREPROCESS_CONFIG.additional_kwargs
    asr_batch_size = kwargs.get("asr_batch_size", 10)
    image_batch_size = kwargs.get("image_batch_size", 35)
    frames_per_segment = kwargs.get("frames_per_segment", 5)

    segments: list[list[int]] = autoshot_artifact.metadata["segments"]  # type: ignore
    fps = autoshot_artifact.related_video_fps
    video_url = autoshot_artifact.related_video_minio_url
    video_extension = autoshot_artifact.related_video_extension

    logger.info(
        f"[VideoPreprocess] Starting | "
        f"autoshot_id={autoshot_artifact.artifact_id} "
        f"video_url={video_url} segments={len(segments)}"
    )

    minio_client = MinioStorageClient(
        endpoint=settings.minio.endpoint,
        access_key=settings.minio.access_key,
        secret_key=settings.minio.secret_key,
        secure=settings.minio.secure,
    )
    logger.info(f"[VideoPreprocess] MinIO client initialized at {settings.minio.endpoint}")

    asr_items: list[ASRItem] = []
    image_items: list[ImageItem] = []

    logger.info(
        f"[VideoPreprocess] Downloading video and extracting "
        f"{len(segments)} audio chunk(s) + up to "
        f"{len(segments) * frames_per_segment} frame index(es)..."
    )

    async with minio_client.fetch_object_from_s3(
        s3_url=video_url,
        suffix=f".{video_extension}",
    ) as video_path:
        # Silent screen recordings (e.g. datasets with the audio stripped) have no audio
        # stream; ffmpeg would fail on them, so they get no ASR items, only images.
        streams = ffmpeg.probe(str(video_path)).get("streams", [])
        has_audio = any(s.get("codec_type") == "audio" for s in streams)
        if not has_audio:
            logger.info("[VideoPreprocess] No audio stream: skipping audio extraction")
        for i, (start_frame, end_frame) in enumerate(segments):
            audio_path = None
            if has_audio:
                audio_path = extract_single_audio_segment(
                    str(video_path), start_frame, end_frame, fps
                )
                asr_items.append((autoshot_artifact, start_frame, end_frame, audio_path))

            for frame_index in get_segment_frame_indices(
                start_frame, end_frame, frames_per_segment
            ):
                image_items.append((autoshot_artifact, frame_index))

            logger.debug(
                f"[VideoPreprocess] Segment {i + 1}/{len(segments)} done | "
                f"frames=[{start_frame}, {end_frame}] audio={audio_path}"
            )

    asr_batches = [
        asr_items[i : i + asr_batch_size] for i in range(0, len(asr_items), asr_batch_size)
    ]
    image_batches = [
        image_items[i : i + image_batch_size] for i in range(0, len(image_items), image_batch_size)
    ]

    logger.info(
        f"[VideoPreprocess] Done | "
        f"{len(asr_items)} audio chunk(s) → {len(asr_batches)} ASR batch(es) | "
        f"{len(image_items)} frame index(es) → {len(image_batches)} image batch(es)"
    )

    return asr_batches, image_batches
