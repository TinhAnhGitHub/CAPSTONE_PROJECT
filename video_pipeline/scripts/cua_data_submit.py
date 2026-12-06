"""Queue local videos for the data-only flow (video_data_flow), and clean up after it.

Runs inside the prefect-worker container, where /data/videos holds the input files and
/data/cua_export the results:

    docker exec -w /app cua-data-pipeline-prefect-worker-1 python scripts/cua_data_submit.py [...]

    (no flags)        queue every video under --video-dir that has no export yet
    --file PATH       queue just this video (path inside the container)
    --attempt N       queue it as retry N (a fresh flow run; attempt 1 reuses an existing run)
    --cleanup         for every exported video: copy its frames into the export, then delete
                      everything the video left in MinIO

A video's id is a slug of its file stem plus a short hash of the file name, so the same file
always maps to the same id. Queuing uploads the file to MinIO and triggers one run of
"Video Data Flow/video-data-deployment" with timeout=0; the deployment's concurrency limit
decides how many run at once. Each queued video prints one line:
"queued <name> -> <video_id> (flow run <id>)".

MinIO layout (bucket = --user-id; the flow's task cache is in the prefect-results bucket):

    videos/<video_id>.mp4                       uploaded input
    frames/<video_id>/<frame>_<time>.webp       extracted keyframes
    results/captions/<video_id>/<frame>.json    frame captions
    results/ocr/<video_id>/<frame>.json         frame OCR
    prefect-results: cache/<task>/<key>         cached task results (keys hold the video id)
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import re
from pathlib import Path

from minio import Minio
from prefect.deployments import run_deployment

from video_pipeline.config import get_settings

DEPLOYMENT = "Video Data Flow/video-data-deployment"
RESULTS_BUCKET = "prefect-results"
VIDEO_SUFFIXES = {".mp4", ".mkv", ".webm", ".mov"}


def video_id_for(path: Path) -> str:
    """Return a stable, S3-safe id: a slug of the file stem plus a short hash of the name."""
    slug = re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")[:48]
    digest = hashlib.sha1(path.name.encode()).hexdigest()[:10]
    return f"{slug}-{digest}"


def has_export(export_dir: str, video_id: str) -> bool:
    """Return whether the flow already wrote this video's manifest."""
    return (Path(export_dir) / video_id / "manifest.json").exists()


async def queue(minio: Minio, path: Path, user_id: str, export_dir: str, attempt: int) -> None:
    """Upload one video to MinIO and trigger its flow run, unless it is already exported."""
    video_id = video_id_for(path)
    if has_export(export_dir, video_id):
        print(f"exported {path.name} -> {video_id}")
        return
    object_name = f"videos/{video_id}{path.suffix.lower()}"
    # Prefect returns the existing run for a known key, so each retry needs a key of its own.
    key = f"data-{video_id}" if attempt <= 1 else f"data-{video_id}-retry{attempt}"
    minio.fput_object(user_id, object_name, str(path))
    run = await run_deployment(
        name=DEPLOYMENT,
        parameters={
            "video_id": video_id,
            "user_id": user_id,
            "video_file_path": f"s3://{user_id}/{object_name}",
            "export_dir": export_dir,
        },
        flow_run_name=f"data-{video_id}",
        idempotency_key=key,
        timeout=0,
    )
    print(f"queued {path.name} -> {video_id} (flow run {run.id})")


def remove_prefix(minio: Minio, bucket: str, prefix: str) -> None:
    """Delete every object under one prefix."""
    for obj in minio.list_objects(bucket, prefix=prefix, recursive=True):
        minio.remove_object(bucket, obj.object_name or "")


def cleanup(minio: Minio, user_id: str, export_dir: str) -> None:
    """Move each exported video's frames into its export folder, then drop its MinIO objects.

    The flow stores the extracted frames only in MinIO (frames/<video_id>/...), so they are
    copied to <export_dir>/<video_id>/frames/ first. Then the video, its frames, its caption
    and OCR results and its cached task results are removed; the export holds all of it.
    """
    cached = [
        obj.object_name or ""
        for obj in minio.list_objects(RESULTS_BUCKET, prefix="cache/", recursive=True)
    ]
    removed = 0
    for obj in minio.list_objects(user_id, prefix="videos/"):
        name = obj.object_name or ""
        video_id = Path(name).stem
        if name.endswith("/") or not has_export(export_dir, video_id):
            continue
        frames_dir = Path(export_dir) / video_id / "frames"
        frames_dir.mkdir(exist_ok=True)
        for frame in minio.list_objects(user_id, prefix=f"frames/{video_id}/", recursive=True):
            frame_name = frame.object_name or ""
            minio.fget_object(user_id, frame_name, str(frames_dir / Path(frame_name).name))
            minio.remove_object(user_id, frame_name)
        for kind in ("captions", "ocr"):
            remove_prefix(minio, user_id, f"results/{kind}/{video_id}/")
        for cache_name in cached:
            if f"-{video_id}-" in cache_name:
                minio.remove_object(RESULTS_BUCKET, cache_name)
        minio.remove_object(user_id, name)
        removed += 1
    print(f"cleaned up {removed} exported video(s) in bucket {user_id}")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video-dir", type=Path, default=Path("/data/videos"))
    parser.add_argument("--file", type=Path, action="append", default=[])
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--export-dir", default="/data/cua_export")
    parser.add_argument("--user-id", default="cua-data")
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    minio = Minio(
        settings.minio.endpoint,
        access_key=settings.minio.access_key,
        secret_key=settings.minio.secret_key,
        secure=settings.minio.secure,
    )
    if not minio.bucket_exists(args.user_id):
        minio.make_bucket(args.user_id)

    if args.cleanup:
        cleanup(minio, args.user_id, args.export_dir)
        return

    videos = args.file or sorted(
        p for p in args.video_dir.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES
    )
    for path in videos:
        await queue(minio, path, args.user_id, args.export_dir, args.attempt)


if __name__ == "__main__":
    asyncio.run(main())
