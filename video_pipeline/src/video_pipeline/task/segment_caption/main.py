from __future__ import annotations

import os

from prefect import get_run_logger, task
from prefect.artifacts import acreate_markdown_artifact
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, SecretStr

from video_pipeline.task.base.base_task import TaskConfig, BaseTask
from video_pipeline.core.client.progress import StageRegistry
from video_pipeline.core.artifact import AudioSegmentArtifact, SegmentCaptionArtifact
from video_pipeline.core.storage.pg_tracker import ArtifactPersistentVisitor
from video_pipeline.core.client.storage.minio import MinioStorageClient
from video_pipeline.core.client.storage.pg.runtime import get_postgres_client, shutdown_postgres_client
from video_pipeline.core.client.llm_provider.openrouter import OpenRouterClient, OpenRouterConfig
from video_pipeline.task.kg_graph.models import CostTracker
from video_pipeline.config import get_settings
from video_pipeline.task.image_extraction.helper import FastFrameReader, get_segment_frame_indices
from video_pipeline.task.segment_caption.segment_plan import PLANNED_SEGMENT_SOURCE
from video_pipeline.task.video_utils import frames_to_timestamp


SEGMENT_CAPTION_CONFIG = TaskConfig.from_yaml("segment_caption")


class OutputCaptionSegment(BaseModel):
    summary_caption: str = Field(
        ...,
        description=(
            "One paragraph on what the user does on the computer in this segment: the "
            "application and screen they are in, the task they are working towards, and how "
            "the screen changes as a result."
        ),
        json_schema_extra={"maxLength": 1500},
    )

    event_captions: list[str] = Field(
        default_factory=list,
        description=(
            "The user's GUI actions in chronological order, one action per item, naming the "
            "exact UI element and visible label (e.g. 'Clicks the Insert menu', "
            "'Types \"=SUM(B2:B9)\" into cell B10', 'Selects Bold in the toolbar')."
        ),
        json_schema_extra={"maxItems": 16, "items": {"type": "string", "maxLength": 200}},
    )


CAPTION_SYSTEM_PROMPT = """
You describe screen recordings of people using a computer. You get frames from one segment of
the recording in time order, each labelled with its timestamp, and sometimes the narrator's
transcript for the same time span.

Your job is to work out what the user did on the computer between the frames: which
application and screen they are in, which UI elements they used (menus, buttons, tabs, fields,
dialogs, cells, files, links), what they typed or selected, and how the screen changed.

summary_caption (one paragraph, at most 120 words):
- Name the application or website and the part of it on screen.
- Say what the user is trying to get done and how far they get in this segment.
- Mention the important on-screen state: open dialogs, selected items, values entered.

event_captions (chronological list, one GUI action per item, 4-15 words each):
- Start each item with a verb for the user's action: Clicks, Double-clicks, Right-clicks,
  Types, Selects, Drags, Scrolls, Opens, Closes, Switches to, Presses, Hovers over.
- Name the exact element and copy its visible label or text, e.g.
  "Clicks the Insert menu", "Types =SUM(B2:B9) into cell B10",
  "Selects Bold in the formatting toolbar", "Presses Ctrl+S to save the file".
- Infer an action from what changes between consecutive frames (a menu appears, text grows,
  a dialog opens, the selection moves). Do not invent actions that the frames do not support.
- List each action once: one click is one item, not "Clicks X" followed by "Selects X".
- Only list actions in the frames you were given; do not pad the list to reach a length.
- If nothing changes on screen, return one item describing what the user is looking at.

Transcript:
- When there is one, use it only to name or disambiguate actions you can see (for example the
  shortcut the narrator says they press). Do not caption narration that has no on-screen
  action, and do not repeat it verbatim.
- When there is none, rely on the frames alone.

Base every statement on the frames and transcript. Do not guess at content that is unreadable.
"""


def segment_user_content(
    frames: list[tuple[str, str]], transcript: str
) -> list[dict[str, object]]:
    """User message: each frame after a timestamp label, then the transcript (if any)."""
    content: list[dict[str, object]] = []
    for position, (timestamp, data_url) in enumerate(frames, start=1):
        content.append({"type": "text", "text": f"Frame {position} at {timestamp}:"})
        content.append({"type": "image_url", "image_url": {"url": data_url}})
    transcript = transcript.strip()
    content.append(
        {
            "type": "text",
            "text": f"Narrator transcript for this segment:\n{transcript}"
            if transcript
            else "No narration for this segment; use the frames only.",
        }
    )
    return content


@StageRegistry.register
class SegmentCaptionTask(BaseTask[list[AudioSegmentArtifact], tuple[list[SegmentCaptionArtifact], CostTracker]]):
    """Caption audio segments using VLM with visual frames and audio transcript."""

    config = SEGMENT_CAPTION_CONFIG

    async def preprocess(
        self,
        input_data: list[AudioSegmentArtifact],
    ) -> list[AudioSegmentArtifact]:
        """Return segments unchanged - video will be loaded in execute().

        Note: We don't load video bytes here to avoid memory bloat.
        Video is streamed to disk in execute() and processed within
        the context manager to ensure proper cleanup.
        """
        logger = get_run_logger()
        logger.info(f"[SegmentCaptionTask] Preparing {len(input_data)} segment(s)")
        # Shot segments are built in the flow, not by a task, so store them here: the
        # captions' lineage rows point at them.
        for segment in input_data:
            if (segment.metadata or {}).get("source") == PLANNED_SEGMENT_SOURCE:
                await self.artifact_visitor.visit_artifact(segment)
        return input_data

    async def execute(
        self,
        preprocessed: list[AudioSegmentArtifact],
        client: OpenRouterClient,
    ) -> tuple[list[SegmentCaptionArtifact], CostTracker]:
        """Generate captions for each segment using VLM.

        Downloads video via streaming (no memory bloat) and processes
        all segments within the context manager.

        Returns:
            Tuple of (artifacts, cost_tracker) for cost monitoring.
        """
        logger = get_run_logger()
        n_frames = self.config.additional_kwargs.get("n_frames", 8)
        max_concurrent = self.config.additional_kwargs.get("max_concurrent", 5)
        model = self.config.additional_kwargs.get("model", "qwen/qwen3-vl-32b-instruct")

        if not preprocessed:
            return [], CostTracker(model=model)

        logger.info(
            f"[SegmentCaptionTask] Captioning {len(preprocessed)} segment(s) | max_concurrent={max_concurrent}"
        )

        video_s3_url = preprocessed[0].related_video_minio_url
        artifacts: list[SegmentCaptionArtifact] = []
        cost_tracker = CostTracker(model=model)

        async with self.minio_client.fetch_object_streaming(
            s3_url=video_s3_url, suffix=".mp4"
        ) as video_path:
            import asyncio

            semaphore = asyncio.Semaphore(max_concurrent)

            async def caption_segment(
                seg: AudioSegmentArtifact
            ) -> tuple[SegmentCaptionArtifact | None, dict]:
                async with semaphore:
                    reader = FastFrameReader(video_path)
                    fps = reader.fps

                    start_frame = int(seg.start_sec * fps)
                    end_frame = int(seg.end_sec * fps)

                    frame_indices = get_segment_frame_indices(start_frame, end_frame, n_frames)

                    frames: list[tuple[str, str]] = []
                    for fi in frame_indices:
                        try:
                            frame_bytes = reader.get_frame(fi)
                            data_url = client.encode_image_bytes(frame_bytes, mime="image/webp")
                            frames.append((frames_to_timestamp(fi, fps), data_url))
                        except Exception as e:
                            logger.warning(f"Failed to extract frame {fi}: {e}")

                    if not frames:
                        logger.warning(f"No frames extracted for segment {seg.segment_index}, skipping")
                        return None, {}

                    messages = [
                        SystemMessage(content=CAPTION_SYSTEM_PROMPT),
                        HumanMessage(
                            content=segment_user_content(frames, seg.audio_text)  # type: ignore[arg-type]
                        ),
                    ]

                    try:
                        allm = client.as_structured_llm(OutputCaptionSegment)
                        caption_result, usage = await allm(messages) #type:ignore
                    except Exception as e:
                        logger.warning(f"Failed to caption segment {seg.segment_index}: {e}")
                        return None, {}

                    artifact = SegmentCaptionArtifact(
                        related_audio_segment_artifact_id=seg.artifact_id,
                        related_video_id=seg.related_video_id,
                        related_video_minio_url=seg.related_video_minio_url,
                        related_video_extension=seg.related_video_extension,
                        related_video_fps=seg.related_video_fps,
                        start_frame=start_frame,
                        end_frame=end_frame,
                        start_timestamp=seg.start_timestamp,
                        end_timestamp=seg.end_timestamp,
                        start_sec=seg.start_sec,
                        end_sec=seg.end_sec,
                        audio_text=seg.audio_text,
                        summary_caption=caption_result.summary_caption if caption_result else "",
                        event_captions=caption_result.event_captions if caption_result else [],
                        user_id=seg.user_id,
                    )
                    return artifact, usage

            tasks = [caption_segment(seg) for seg in preprocessed]
            results = await asyncio.gather(*tasks)

            for artifact, usage in results:
                if artifact is not None:
                    artifacts.append(artifact)
                if usage:
                    cost_tracker.add_usage(
                        prompt_tokens=usage.get("prompt_tokens", 0),
                        completion_tokens=usage.get("completion_tokens", 0),
                        cost=usage.get("cost", 0.0),
                    )

        logger.info(
            f"[SegmentCaptionTask] Created {len(artifacts)} caption artifact(s) | "
            f"total_cost=${cost_tracker.total_cost:.6f} | "
            f"prompt_tokens={cost_tracker.total_prompt_tokens} | "
            f"completion_tokens={cost_tracker.total_completion_tokens}"
        )
        return artifacts, cost_tracker

    async def postprocess(
        self, result: tuple[list[SegmentCaptionArtifact], CostTracker]
    ) -> tuple[list[SegmentCaptionArtifact], CostTracker]:
        """Persist segment captions to database."""
        artifacts, cost_tracker = result
        for res in artifacts:
            await self.artifact_visitor.visit_artifact(res)
        return artifacts, cost_tracker

    @staticmethod
    async def summary_artifact(final_result: tuple[list[SegmentCaptionArtifact], CostTracker]) -> None:
        """Create a Prefect artifact summarizing segment captions."""
        if not final_result:
            return

        artifacts, cost_tracker = final_result
        if not artifacts:
            return

        first = artifacts[0]

        segment_rows = ""
        for i, seg in enumerate(artifacts):
            caption_preview = (
                (seg.summary_caption[:60] + "...")
                if len(seg.summary_caption) > 60
                else seg.summary_caption
            )
            n_events = len(seg.event_captions)
            segment_rows += (
                f"| {i + 1} | {seg.start_timestamp} | {seg.end_timestamp} | "
                f"{n_events} | {caption_preview} |\n"
            )

        markdown = (
            f"# Segment Caption Summary\n\n"
            f"| Field | Value |\n"
            f"|-------|-------|\n"
            f"| **Video ID** | `{first.related_video_id}` |\n"
            f"| **User ID** | `{first.user_id}` |\n"
            f"| **Segments Captioned** | `{len(artifacts)}` |\n"
            f"| **Model** | `{cost_tracker.model}` |\n"
            f"| **Prompt Tokens** | `{cost_tracker.total_prompt_tokens:,}` |\n"
            f"| **Completion Tokens** | `{cost_tracker.total_completion_tokens:,}` |\n"
            f"| **Total Cost** | `${cost_tracker.total_cost:.6f}` |\n\n"
            f"## Segment Captions\n\n"
            f"| # | Start | End | Events | Summary |\n"
            f"|---|-------|-----|--------|---------|\n"
            f"{segment_rows}"
        )

        await acreate_markdown_artifact(
            key=f"segment-caption-{first.related_video_id}".lower(),
            markdown=markdown,
            description=f"Segment caption summary for video {first.related_video_id}",
        )


@task(**{**SEGMENT_CAPTION_CONFIG.to_task_kwargs(), "name": "Segment Caption"})  # type: ignore
async def segment_caption_chunk_task(
    segments: list[AudioSegmentArtifact],
) -> tuple[list[SegmentCaptionArtifact], CostTracker]:
    """Process audio segments into captions.

    Args:
        segments: List of AudioSegmentArtifact

    Returns:
        Tuple of (list of SegmentCaptionArtifact, CostTracker with usage stats)
    """
    logger = get_run_logger()
    settings = get_settings()

    logger.info(f"[SegmentCaption] Starting | {len(segments)} segment(s)")

    minio_client = MinioStorageClient(
        endpoint=settings.minio.endpoint,
        access_key=settings.minio.access_key,
        secret_key=settings.minio.secret_key,
        secure=settings.minio.secure,
    )
    postgres_client = await get_postgres_client()

    model = SEGMENT_CAPTION_CONFIG.additional_kwargs.get("model", "qwen/qwen3-vl-32b-instruct")
    base_url = SEGMENT_CAPTION_CONFIG.additional_kwargs.get(
        "base_url", "https://openrouter.ai/api/v1"
    )

    caption_config = OpenRouterConfig(
        model=model,
        base_url=base_url,
        api_key=SecretStr(os.environ.get("OPENROUTER_API_KEY", "")),
        **OpenRouterConfig.options_from(SEGMENT_CAPTION_CONFIG.additional_kwargs),
    )

    task_impl = SegmentCaptionTask(
        artifact_visitor=ArtifactPersistentVisitor(minio_client, postgres_client),
        minio_client=minio_client,
    )
    client = OpenRouterClient(config=caption_config)

    try:
        artifacts, cost_tracker = await task_impl.execute_template(segments, client)
    finally:
        await client.close()
        await shutdown_postgres_client(postgres_client)

    logger.info(
        f"[SegmentCaption] Done | {len(artifacts)} artifact(s) produced | "
        f"total_cost=${cost_tracker.total_cost:.6f}"
    )
    return artifacts, cost_tracker
