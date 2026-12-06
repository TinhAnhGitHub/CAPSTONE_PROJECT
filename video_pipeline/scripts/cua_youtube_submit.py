"""Queue every finished yt-dlp download for the data-only flow, as soon as it lands.

Downloading is separate (scripts' yt-dlp services write <root>/<category>/<id>.mp4 and record
the id in <root>/archive-<category>.txt once the file is complete). This loop, every --poll
seconds:
  1. finds downloads that are complete (id in the archive, final mp4 present) and not yet
     submitted, and queues them with cua_data_submit.py --file, taking the categories in turn
     and keeping at most --max-queued submitted-but-unfinished videos, so the stack (MinIO
     uploads, Prefect, the GPU) is fed gradually; Prefect's deployment limit runs 4 at once;
  2. for submitted videos: an export manifest means done (its YouTube info goes to
     <export-root>/_sources/<video_id>.json); a crashed, cancelled or missing run is queued
     again, up to --max-attempts; a failed run counts as failed;
  3. when videos finished, asks the worker to copy their frames out of MinIO and delete them
     there (cua_data_submit.py --cleanup).

Raw videos are kept. Progress lives in <root>/submitted.jsonl, so a restart resumes.

    python3 -u scripts/cua_youtube_submit.py
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

WORKER = "cua-data-pipeline-prefect-worker-1"
PREFECT_API = "http://127.0.0.1:4200/api"
HOST_VIDEOS = Path("/media/tinhanhnguyen/main/cua_data/videos")
CONTAINER_VIDEOS = "/data/videos"
RETRY_STATES = {"CRASHED", "CANCELLED", "MISSING", "COMPLETED"}
YOUTUBE_KEEP = ("id", "title", "description", "chapters", "duration", "channel", "upload_date")
LICENSE = "YouTube upload (uploader's terms); id list from the cc-by-4.0 dataset"
BATCH = 20


def worker(*args: str) -> str:
    command = ["docker", "exec", "-w", "/app", WORKER, "python", "scripts/cua_data_submit.py"]
    done = subprocess.run([*command, *args], capture_output=True, text=True, timeout=1800)
    if done.returncode != 0:
        raise RuntimeError(done.stderr.strip().splitlines()[-1] if done.stderr else "submit failed")
    return done.stdout


def flow_state(video_id: str) -> str | None:
    body = json.dumps(
        {
            "flow_runs": {"name": {"like_": f"data-{video_id}"}},
            "sort": "START_TIME_DESC",
            "limit": 1,
        }
    ).encode()
    request = urllib.request.Request(
        f"{PREFECT_API}/flow_runs/filter", body, {"content-type": "application/json"}
    )
    try:
        runs = json.load(urllib.request.urlopen(request, timeout=30))
    except OSError:
        return None
    return runs[0].get("state_type") if runs else "MISSING"


def complete_downloads(root: Path, categories: list[str]) -> list[tuple[str, Path]]:
    found = []
    for category in categories:
        archive = root / f"archive-{category}.txt"
        if not archive.exists():
            continue
        for line in archive.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2:
                mp4 = root / category / f"{parts[1]}.mp4"
                if mp4.exists():
                    found.append((category, mp4))
    return found


def container_path(mp4: Path) -> str:
    return f"{CONTAINER_VIDEOS}/{mp4.relative_to(HOST_VIDEOS)}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=HOST_VIDEOS / "youtube")
    parser.add_argument("--categories", default="vscode,blender,salesforce")
    parser.add_argument(
        "--export-root", type=Path, default=Path("/media/tinhanhnguyen/main/cua_data/export")
    )
    parser.add_argument("--poll", type=float, default=60)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument(
        "--max-queued", type=int, default=12, help="videos submitted but not finished, at most"
    )
    args = parser.parse_args()
    categories = [c.strip() for c in args.categories.split(",") if c.strip()]

    state_file = args.root / "submitted.jsonl"
    state: dict[str, dict] = {}
    if state_file.exists():
        for line in state_file.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                state[record["file"]] = record

    def save(record: dict) -> None:
        record = {**record, "t": time.time()}
        state[record["file"]] = record
        with state_file.open("a") as f:
            f.write(json.dumps(record) + "\n")

    while True:
        # 1. queue new complete downloads
        # Gradually: keep at most --max-queued unfinished, taking categories in turn.
        by_category: dict[str, list[Path]] = {c: [] for c in categories}
        for category, mp4 in complete_downloads(args.root, categories):
            if str(mp4) not in state:
                by_category[category].append(mp4)
        new = [
            (category, files[i])
            for i in range(max((len(f) for f in by_category.values()), default=0))
            for category, files in by_category.items()
            if i < len(files)
        ]
        unfinished = sum(1 for r in state.values() if r["status"] == "queued")
        new = new[: max(0, args.max_queued - unfinished)]
        for i in range(0, len(new), BATCH):
            chunk = new[i : i + BATCH]
            files = [arg for _, mp4 in chunk for arg in ("--file", container_path(mp4))]
            try:
                out = worker(*files)
            except (RuntimeError, subprocess.TimeoutExpired) as error:
                print(f"submit error: {error}", flush=True)
                break
            ids = dict(re.findall(r"^(?:queued|exported) (\S+) -> (\S+)", out, re.M))
            for category, mp4 in chunk:
                video_id = ids.get(mp4.name, "")
                save(
                    {
                        "file": str(mp4),
                        "category": category,
                        "video_id": video_id,
                        "status": "queued",
                        "attempt": 1,
                    }
                )
                print(f"queued {category}/{mp4.name} -> {video_id}", flush=True)

        # 2. settle submitted videos
        finished = 0
        for record in [r for r in state.values() if r["status"] == "queued"]:
            mp4 = Path(record["file"])
            if (args.export_root / record["video_id"] / "manifest.json").exists():
                info_file = mp4.with_suffix(".info.json")
                info = json.loads(info_file.read_text()) if info_file.exists() else {}
                # TikTok clips come through the same lists and downloader.
                source = "tiktok" if info.get("extractor_key") == "TikTok" else "youtube"
                keep = YOUTUBE_KEEP if source == "youtube" else (*YOUTUBE_KEEP, "uploader", "webpage_url")
                sources = args.export_root / "_sources"
                sources.mkdir(exist_ok=True)
                (sources / f"{record['video_id']}.json").write_text(
                    json.dumps(
                        {
                            "category": record["category"],
                            "file": mp4.name,
                            "source": source,
                            "has_audio": True,
                            "license": LICENSE,
                            source: {k: info.get(k) for k in keep},
                        },
                        indent=2,
                    )
                )
                save({**record, "status": "done"})
                print(f"done   {record['category']}/{mp4.name}", flush=True)
                finished += 1
                continue
            run_state = flow_state(record["video_id"])
            if run_state == "FAILED" or (
                run_state in RETRY_STATES and record["attempt"] >= args.max_attempts
            ):
                save({**record, "status": "failed", "run_state": run_state})
                print(f"failed {record['category']}/{mp4.name} ({run_state})", flush=True)
            elif run_state in RETRY_STATES:
                attempt = record["attempt"] + 1
                try:
                    worker("--file", container_path(mp4), "--attempt", str(attempt))
                    save({**record, "attempt": attempt})
                    print(f"retry  {record['category']}/{mp4.name} ({attempt})", flush=True)
                except (RuntimeError, subprocess.TimeoutExpired) as error:
                    print(f"retry error: {error}", flush=True)

        # 3. move finished videos' frames out of MinIO
        if finished:
            try:
                worker("--cleanup")
            except (RuntimeError, subprocess.TimeoutExpired) as error:
                print(f"cleanup error: {error}", flush=True)
        sys.stdout.flush()
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
