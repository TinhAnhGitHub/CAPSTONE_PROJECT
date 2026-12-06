"""Plain helpers for the data-only pipeline export.

Everything here works on ordinary mappings or pydantic artifacts and only uses
the standard library, so the export can be unit tested without Prefect.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, TextIO

PIPELINE_VERSION = "cua-data-1"


def artifact_to_dict(value: object) -> dict[str, Any]:
    """Return a JSON-ready dict for an artifact, mapping or plain object."""
    if isinstance(value, Mapping):
        return dict(value)
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return model_dump(mode="json")
    if hasattr(value, "__dict__"):
        return dict(vars(value))
    raise TypeError(f"Cannot turn {type(value)!r} into an export record")


def _metadata(record: Mapping[str, Any] | None) -> dict[str, Any]:
    if not record:
        return {}
    metadata = record.get("metadata")
    return dict(metadata) if isinstance(metadata, Mapping) else {}


def build_asr_records(asr_artifacts: Iterable[Any]) -> list[dict[str, Any]]:
    """One record per ASR artifact, preserving every field on the artifact.

    The ASR text, timestamps and frame numbers live in ``ASRArtifact.metadata``;
    ``model_dump(mode="json")`` keeps that nested data intact.
    """
    return [artifact_to_dict(artifact) for artifact in asr_artifacts]


def build_segment_records(
    audio_segments: Iterable[Any],
    segment_captions: Iterable[Any],
    asr_artifacts: Iterable[Any] | None = None,
) -> list[dict[str, Any]]:
    """Join audio segments with their captions (and their source ASR artifacts).

    Join keys (see ``core/artifact/artifact.py``):
      * ``AudioSegmentArtifact.artifact_id`` <->
        ``SegmentCaptionArtifact.related_audio_segment_artifact_id``
      * ``AudioSegmentArtifact.asr_artifact_ids`` <-> ``ASRArtifact.artifact_id``
    """
    captions_by_segment: dict[str, dict[str, Any]] = {}
    for artifact in segment_captions:
        caption = artifact_to_dict(artifact)
        segment_id = caption.get("related_audio_segment_artifact_id")
        if segment_id is not None:
            captions_by_segment.setdefault(str(segment_id), caption)

    asr_by_id: dict[str, dict[str, Any]] = {}
    for artifact in asr_artifacts or []:
        asr = artifact_to_dict(artifact)
        artifact_id = asr.get("artifact_id")
        if artifact_id is not None:
            asr_by_id[str(artifact_id)] = asr

    records: list[dict[str, Any]] = []
    for artifact in audio_segments:
        segment = artifact_to_dict(artifact)
        segment_id = str(segment.get("artifact_id", ""))
        segment["segment_caption"] = captions_by_segment.get(segment_id)
        segment["asr_artifacts"] = [
            asr_by_id[str(asr_id)]
            for asr_id in (segment.get("asr_artifact_ids") or [])
            if str(asr_id) in asr_by_id
        ]
        records.append(segment)
    return records


def _image_keys(record: Mapping[str, Any], *, from_image: bool) -> list[tuple[Any, ...]]:
    """Candidate image join keys: image id and (frame_index, timestamp)."""
    keys: list[tuple[Any, ...]] = []
    identifier = record.get("artifact_id" if from_image else "image_id")
    if identifier:
        keys.append(("image_id", str(identifier)))
    if record.get("frame_index") is not None:
        keys.append(("frame", record.get("frame_index"), record.get("timestamp")))
    return keys


def build_image_records(
    images: Iterable[Any],
    captions: Iterable[Any],
    ocr_results: Iterable[Any],
) -> list[dict[str, Any]]:
    """Join extracted images with their caption and OCR artifacts.

    Join key (see ``core/artifact/artifact.py``):
      * ``ImageArtifact.artifact_id`` <-> ``ImageCaptionArtifact.image_id``
        <-> ``ImageOCRArtifact.image_id``

    For artifacts that do not carry an ``image_id`` the pair
    ``(frame_index, timestamp)`` is used as a fallback.
    """
    def _lookup(
        index: dict[tuple[Any, ...], dict[str, Any]], keys: list[tuple[Any, ...]]
    ) -> dict[str, Any] | None:
        for key in keys:
            if key in index:
                return index[key]
        return None

    captions_by_image: dict[tuple[Any, ...], dict[str, Any]] = {}
    for artifact in captions:
        caption = artifact_to_dict(artifact)
        for key in _image_keys(caption, from_image=False):
            captions_by_image.setdefault(key, caption)

    ocr_by_image: dict[tuple[Any, ...], dict[str, Any]] = {}
    for artifact in ocr_results:
        ocr = artifact_to_dict(artifact)
        for key in _image_keys(ocr, from_image=False):
            ocr_by_image.setdefault(key, ocr)

    records: list[dict[str, Any]] = []
    for artifact in images:
        image = artifact_to_dict(artifact)
        keys = _image_keys(image, from_image=True)
        caption = _lookup(captions_by_image, keys)
        ocr = _lookup(ocr_by_image, keys)

        # The MinIO object path is always useful to have, even for dict inputs
        # that were produced without the computed pydantic field.
        if not image.get("minio_url_path") and image.get("object_name"):
            image["minio_url_path"] = f"s3://{image.get('user_id')}/{image['object_name']}"

        caption_metadata = _metadata(caption)
        ocr_metadata = _metadata(ocr)
        image["caption"] = caption
        image["ocr"] = ocr
        image["caption_text"] = caption_metadata.get("caption") or (caption or {}).get(
            "caption_text", ""
        )
        image["ocr_text"] = ocr_metadata.get("ocr_text") or (ocr or {}).get("ocr_text", "")
        image["ocr_texts"] = ocr_metadata.get("ocr_texts") or []
        records.append(image)
    return records


def timing_to_records(timing: object) -> list[dict[str, Any]]:
    """Convert a TimingRegistry (or a bare list of records) to plain dicts."""
    records = getattr(timing, "records", timing)
    if not records:
        return []
    return [
        {
            "name": data.get("name", ""),
            "start_time": data.get("start_time", 0.0),
            "end_time": data.get("end_time", 0.0),
            "duration_seconds": data.get("duration_seconds", 0.0),
        }
        for data in (artifact_to_dict(record) for record in records)
    ]


def build_manifest(
    *,
    video_id: str,
    user_id: str,
    source_path: str,
    video_artifact: object,
    timing: object,
    n_shots: int | None = None,
    segment_plan: Mapping[str, Any] | None = None,
    asr_model: str = "",
    segment_caption_model: str = "",
    image_caption_model: str = "",
    counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Build the manifest describing one exported video."""
    video = artifact_to_dict(video_artifact)
    video_metadata = _metadata(video)
    stage_timings = timing_to_records(timing)

    return {
        "pipeline_version": PIPELINE_VERSION,
        "video_id": video_id,
        "user_id": user_id,
        "source_path": source_path,
        "video_minio_url": video.get("video_minio_url", ""),
        "video_extension": video.get("video_extension", ""),
        "fps": video.get("fps", video_metadata.get("fps")),
        "duration": video_metadata.get("duration"),
        "video_metadata": video_metadata,
        "n_shots": n_shots,
        "segment_plan": dict(segment_plan) if segment_plan else None,
        "stage_timings": stage_timings,
        "total_timing_seconds": sum(record["duration_seconds"] for record in stage_timings),
        "asr_model": asr_model,
        "caption_model": segment_caption_model,
        "models": {
            "asr": asr_model,
            "segment_caption": segment_caption_model,
            "image_caption_ocr": image_caption_model,
        },
        "counts": dict(counts) if counts else {},
    }


def _atomic_write(path: Path, write_fn: Callable[[TextIO], None]) -> Path:
    """Write into a sibling temp file and atomically replace the destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            write_fn(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, 0o644)  # mkstemp creates 0600; exports are read by host-side tools
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return path


def write_json(data: object, path: str | Path) -> Path:
    """Atomically write a single JSON document."""
    target = Path(path)

    def _write(handle: TextIO) -> None:
        json.dump(data, handle, ensure_ascii=False, indent=2, default=str)
        handle.write("\n")

    return _atomic_write(target, _write)


def write_jsonl(records: Iterable[Any], path: str | Path) -> Path:
    """Atomically write one JSON object per line."""
    target = Path(path)

    def _write(handle: TextIO) -> None:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    return _atomic_write(target, _write)


def export_video_data(
    export_dir: str | Path,
    video_id: str,
    manifest: Mapping[str, Any],
    asr_records: Iterable[Any],
    segment_records: Iterable[Any],
    image_records: Iterable[Any],
) -> dict[str, str]:
    """Write all export files under ``<export_dir>/<video_id>/`` atomically."""
    target_dir = Path(export_dir) / video_id
    paths = {
        "manifest": write_json(dict(manifest), target_dir / "manifest.json"),
        "asr": write_jsonl(asr_records, target_dir / "asr.jsonl"),
        "segments": write_jsonl(segment_records, target_dir / "segments.jsonl"),
        "images": write_jsonl(image_records, target_dir / "images.jsonl"),
    }
    return {name: str(path) for name, path in paths.items()}
