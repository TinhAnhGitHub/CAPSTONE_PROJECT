"""Unit tests for the plain (Prefect-free) data export helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from video_pipeline.core.artifact import (
    ASRArtifact,
    AudioSegmentArtifact,
    ImageArtifact,
    ImageCaptionArtifact,
    ImageOCRArtifact,
    SegmentCaptionArtifact,
    VideoArtifact,
)
from video_pipeline.flow.data_export import (
    PIPELINE_VERSION,
    build_asr_records,
    build_image_records,
    build_manifest,
    build_segment_records,
    export_video_data,
    timing_to_records,
)

USER_ID = "user-1"
VIDEO_ID = "video-1"


def make_video_artifact() -> VideoArtifact:
    return VideoArtifact(
        artifact_id=VIDEO_ID,
        user_id=USER_ID,
        video_id=VIDEO_ID,
        video_minio_url=f"s3://{USER_ID}/videos/{VIDEO_ID}.mp4",
        video_extension=".mp4",
        fps=25.0,
        object_name=f"videos/{VIDEO_ID}.mp4",
        metadata={"fps": 25.0, "duration": 12.5, "extension": ".mp4"},
    )


def make_asr_artifact() -> ASRArtifact:
    return ASRArtifact(
        artifact_id="asr-1",
        user_id=USER_ID,
        related_autoshot_artifact_id="shot-1",
        related_video_minio_url=f"s3://{USER_ID}/videos/{VIDEO_ID}.mp4",
        related_video_extension=".mp4",
        related_video_fps=25.0,
        related_video_id=VIDEO_ID,
        metadata={
            "timestamp": ["00:00:00.000", "00:00:04.000"],
            "frame_num": [0, 100],
            "text": "Hello world",
            "duration": 4.0,
        },
    )


def make_segment() -> AudioSegmentArtifact:
    return AudioSegmentArtifact(
        artifact_id="segment-1",
        user_id=USER_ID,
        related_video_id=VIDEO_ID,
        asr_artifact_ids=["asr-1"],
        segment_index=0,
        start_sec=0.0,
        end_sec=4.0,
        start_timestamp="00:00:00.000",
        end_timestamp="00:00:04.000",
        audio_text="Hello world",
    )


def make_segment_caption() -> SegmentCaptionArtifact:
    return SegmentCaptionArtifact(
        artifact_id="caption-1",
        user_id=USER_ID,
        related_audio_segment_artifact_id="segment-1",
        related_video_id=VIDEO_ID,
        related_video_extension=".mp4",
        related_video_fps=25.0,
        start_frame=0,
        end_frame=100,
        start_timestamp="00:00:00.000",
        end_timestamp="00:00:04.000",
        start_sec=0.0,
        end_sec=4.0,
        audio_text="Hello world",
        summary_caption="A person greets the camera",
        event_captions=["A person speaks"],
    )


def make_image(frame_index: int = 42) -> ImageArtifact:
    timestamp = "00:00:01.680"
    return ImageArtifact(
        artifact_id=f"image-{frame_index}",
        user_id=USER_ID,
        frame_index=frame_index,
        extension=".webp",
        related_video_id=VIDEO_ID,
        related_video_minio_url=f"s3://{USER_ID}/videos/{VIDEO_ID}.mp4",
        related_video_extension=".mp4",
        related_video_fps=25.0,
        timestamp=timestamp,
        timestamp_sec=frame_index / 25.0,
        autoshot_artifact_id="shot-1",
        content_type="image/webp",
        object_name=f"images/{VIDEO_ID}/{frame_index:08d}_{timestamp}.webp",
    )


def make_image_caption(
    image: ImageArtifact, *, image_id: str | None = None
) -> ImageCaptionArtifact:
    return ImageCaptionArtifact(
        artifact_id="image-caption-1",
        user_id=USER_ID,
        frame_index=image.frame_index,
        timestamp=image.timestamp,
        timestamp_sec=image.timestamp_sec,
        related_video_id=VIDEO_ID,
        related_video_fps=25.0,
        extension=".json",
        image_minio_url=image.minio_url_path,
        image_id=image.artifact_id if image_id is None else image_id,
        metadata={"caption": "A person smiling", "frame_index": image.frame_index},
    )


def make_image_ocr(image: ImageArtifact, *, image_id: str | None = None) -> ImageOCRArtifact:
    return ImageOCRArtifact(
        artifact_id="image-ocr-1",
        user_id=USER_ID,
        frame_index=image.frame_index,
        timestamp=image.timestamp,
        timestamp_sec=image.timestamp_sec,
        related_video_id=VIDEO_ID,
        related_video_fps=25.0,
        extension=".json",
        image_minio_url=image.minio_url_path,
        image_id=image.artifact_id if image_id is None else image_id,
        metadata={"ocr_text": "Welcome", "ocr_texts": ["Welcome"]},
    )


@dataclass
class FakeTimingRecord:
    name: str
    start_time: float
    end_time: float
    duration_seconds: float


def test_build_asr_records_keeps_all_fields() -> None:
    records = build_asr_records([make_asr_artifact()])

    assert len(records) == 1
    record = records[0]
    assert record["artifact_id"] == "asr-1"
    assert record["metadata"]["text"] == "Hello world"
    assert record["metadata"]["frame_num"] == [0, 100]
    assert record["artifact_type"] == "ASRArtifact"


def test_build_segment_records_joins_caption_and_asr() -> None:
    orphan = make_segment()
    orphan.artifact_id = "segment-2"
    orphan.asr_artifact_ids = []

    records = build_segment_records(
        [make_segment(), orphan], [make_segment_caption()], [make_asr_artifact()]
    )

    assert len(records) == 2
    assert records[0]["segment_caption"]["artifact_id"] == "caption-1"
    assert records[0]["asr_artifacts"][0]["artifact_id"] == "asr-1"
    assert records[0]["segment_caption"]["summary_caption"] == "A person greets the camera"
    assert records[1]["segment_caption"] is None
    assert records[1]["asr_artifacts"] == []


def test_build_image_records_joins_by_image_id_and_fallback() -> None:
    image = make_image()
    other = make_image(frame_index=99)
    caption = make_image_caption(image)
    ocr = make_image_ocr(image)
    # Fallback path: no image_id, join on (frame_index, timestamp).
    fallback_caption = make_image_caption(other, image_id="")
    fallback_ocr = make_image_ocr(other, image_id="")

    records = build_image_records(
        [image, other], [caption, fallback_caption], [ocr, fallback_ocr]
    )

    assert len(records) == 2
    assert records[0]["frame_index"] == 42
    assert records[0]["timestamp"] == "00:00:01.680"
    assert records[0]["minio_url_path"] == image.minio_url_path
    assert records[0]["caption"]["artifact_id"] == "image-caption-1"
    assert records[0]["ocr"]["artifact_id"] == "image-ocr-1"
    assert records[0]["caption_text"] == "A person smiling"
    assert records[0]["ocr_text"] == "Welcome"
    assert records[1]["caption_text"] == "A person smiling"
    assert records[1]["ocr_texts"] == ["Welcome"]


def test_build_image_records_accept_plain_dicts() -> None:
    image = {"artifact_id": "img", "frame_index": 1, "timestamp": "t", "user_id": USER_ID}
    caption = {"image_id": "img", "metadata": {"caption": "text"}}
    ocr = {"image_id": "img", "metadata": {"ocr_text": "sign"}}

    records = build_image_records([image], [caption], [ocr])

    assert records[0]["caption"] == caption
    assert records[0]["ocr"] == ocr
    assert records[0]["caption_text"] == "text"
    assert records[0]["ocr_text"] == "sign"


def test_timing_and_manifest() -> None:
    timing = SimpleNamespace(
        records=[FakeTimingRecord("ASR", 1.0, 3.0, 2.0), FakeTimingRecord("ASR", 4.0, 5.0, 1.0)]
    )
    timings = timing_to_records(timing)
    assert timings == [
        {"name": "ASR", "start_time": 1.0, "end_time": 3.0, "duration_seconds": 2.0},
        {"name": "ASR", "start_time": 4.0, "end_time": 5.0, "duration_seconds": 1.0},
    ]

    manifest = build_manifest(
        video_id=VIDEO_ID,
        user_id=USER_ID,
        source_path=f"s3://{USER_ID}/videos/{VIDEO_ID}.mp4",
        video_artifact=make_video_artifact(),
        n_shots=3,
        timing=timing,
        asr_model="Qwen/Qwen3-ASR-0.6B",
        segment_caption_model="google/gemini-2.5-flash-lite",
        image_caption_model="google/gemini-2.5-flash-lite",
    )

    assert manifest["pipeline_version"] == PIPELINE_VERSION == "cua-data-1"
    assert manifest["video_id"] == VIDEO_ID
    assert manifest["n_shots"] == 3
    assert manifest["fps"] == 25.0
    assert manifest["duration"] == 12.5
    assert manifest["stage_timings"] == timings
    assert manifest["total_timing_seconds"] == 3.0
    assert manifest["asr_model"] == "Qwen/Qwen3-ASR-0.6B"
    assert manifest["models"]["segment_caption"] == "google/gemini-2.5-flash-lite"


def test_export_video_data_writes_all_files(tmp_path: Path) -> None:
    image = make_image()
    asr_records = build_asr_records([make_asr_artifact()])
    segment_records = build_segment_records(
        [make_segment()], [make_segment_caption()], [make_asr_artifact()]
    )
    image_records = build_image_records(
        [image], [make_image_caption(image)], [make_image_ocr(image)]
    )
    manifest = build_manifest(
        video_id=VIDEO_ID,
        user_id=USER_ID,
        source_path=f"s3://{USER_ID}/videos/{VIDEO_ID}.mp4",
        video_artifact=make_video_artifact(),
        n_shots=1,
        timing=SimpleNamespace(records=[]),
    )

    paths = export_video_data(
        tmp_path, VIDEO_ID, manifest, asr_records, segment_records, image_records
    )

    target_dir = tmp_path / VIDEO_ID
    assert set(paths) == {"manifest", "asr", "segments", "images"}
    assert all(Path(path).parent == target_dir for path in paths.values())
    assert not list(target_dir.glob("*.tmp"))
    assert not list(target_dir.glob(".*.tmp"))

    manifest_on_disk: dict[str, Any] = json.loads(Path(paths["manifest"]).read_text())
    assert manifest_on_disk == manifest

    def load_jsonl(name: str) -> list[dict[str, Any]]:
        lines = Path(paths[name]).read_text().splitlines()
        return [json.loads(line) for line in lines]

    assert load_jsonl("asr") == asr_records
    assert load_jsonl("segments") == segment_records
    assert load_jsonl("images") == image_records
