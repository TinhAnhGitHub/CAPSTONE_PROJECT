"""Stream the computer-use-large videos through the data-only flow without filling the disk.

Runs on the host (stdlib plus the yt-dlp command), next to the stack that
scripts/cua-data-up.sh starts:

    python3 scripts/cua_data_feed.py --categories excel,vscode --max-videos 200

The dataset's files have their audio stripped, but each file name is a YouTube id. With
--source youtube (the default) the feeder downloads the original video with its audio
(at most 720p, at most --yt-max-ratio times the trimmed length) and falls back to the silent
dataset file when the original is gone; --source hf uses the dataset files only. The original
still has the intros and talking heads the dataset trimmed away.

It keeps at most --inflight videos on disk at once. Each loop it:
  1. checks every in-flight video: an export manifest means done; a Failed flow run means
     failed. A Crashed, Cancelled or missing run (a restart, a stop, a cleared Prefect), or a
     Completed one with no export (an old run reused after the exports were wiped), is
     queued again, up to --max-attempts runs per video, then counts as failed. Done and
     failed videos lose their local mp4, and for done videos
     <export-root>/_sources/<video_id>.json records where the video came from (dataset,
     category, source, license, and for YouTube the title, description and chapters);
  2. asks the worker to copy exported videos' frames out of MinIO and delete them there;
  3. downloads new videos, round-robin over the categories and limited to --min-dur..--max-dur
     seconds, and queues each one with scripts/cua_data_submit.py --file.

Progress lives in <video-root>/state.jsonl (one line per status change), so a restart picks up
where it stopped and never queues a file twice. Downloads pause while the disk holding
--video-root has less than --disk-floor-gb free.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

DATASET = "txchmechanicus/computer-use-large"
LICENSE = "cc-by-4.0"
YOUTUBE_LICENSE = "YouTube upload (uploader's terms); id list from the cc-by-4.0 dataset"
YOUTUBE_KEEP = ("id", "title", "description", "chapters", "duration", "channel", "upload_date")
WORKER = "cua-data-pipeline-prefect-worker-1"
PREFECT_API = "http://127.0.0.1:4200/api"
# MISSING: Prefect answered but has no run for the video (its run history was cleared).
# COMPLETED only gets here with no export manifest: the submit reused an old run of the same
# idempotency key whose export has since been wiped, so the video needs a fresh run.
DEAD_STATES = {"FAILED", "CRASHED", "CANCELLED", "MISSING", "COMPLETED"}
RETRY_STATES = {"CRASHED", "CANCELLED", "MISSING", "COMPLETED"}
FOLDERS = {
    "autocad": ["autocad", "autocad_2"],
    "blender": ["blender", "blender_2"],
    "excel": ["excel"],
    "photoshop": ["photoshop", "photoshop_2"],
    "salesforce": ["salesforce"],
    "vscode": ["vscode"],
}


def resolve_url(folder: str, name: str) -> str:
    """Return the download URL of one file in the dataset repo."""
    return f"https://huggingface.co/datasets/{DATASET}/resolve/main/data/{folder}/{name}"


def load_candidates(meta_dir: Path, categories: list[str], lo: float, hi: float) -> list[dict]:
    """Return the videos to process, interleaved across categories (shuffled with a fixed seed)."""
    per_category: list[list[dict]] = []
    for category in categories:
        rows: list[dict] = []
        for folder in FOLDERS[category]:
            meta = meta_dir / f"{folder}.jsonl"
            if not meta.exists():
                urllib.request.urlretrieve(resolve_url(folder, "metadata.jsonl"), meta)
            for line in meta.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    # A few rows have no duration; they are skipped.
                    if lo <= row.get("trimmed_duration", -1) <= hi:
                        rows.append({**row, "folder": folder})
        random.Random(category).shuffle(rows)
        per_category.append(rows)
    interleaved: list[dict] = []
    for i in range(max((len(rows) for rows in per_category), default=0)):
        interleaved.extend(rows[i] for rows in per_category if i < len(rows))
    return interleaved


def load_state(state_file: Path) -> dict[str, dict]:
    """Return the latest record per file name from the append-only state log."""
    state: dict[str, dict] = {}
    if state_file.exists():
        for line in state_file.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                state[record["file_name"]] = record
    return state


def save(state_file: Path, state: dict[str, dict], record: dict) -> None:
    """Record a status change in memory and append it to the log."""
    record = {**record, "t": time.time()}
    state[record["file_name"]] = record
    with state_file.open("a") as f:
        f.write(json.dumps(record) + "\n")


def flow_state(video_id: str) -> str | None:
    """Return the state type of the video's latest flow run (e.g. RUNNING, FAILED).

    MISSING means Prefect has no run for it; None means Prefect could not be reached.
    """
    body = json.dumps(
        {
            "flow_runs": {"name": {"any_": [f"data-{video_id}"]}},
            "sort": "EXPECTED_START_TIME_DESC",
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


def worker(*args: str) -> str:
    """Run cua_data_submit.py inside the worker container and return its stdout."""
    command = ["docker", "exec", "-w", "/app", WORKER, "python", "scripts/cua_data_submit.py"]
    done = subprocess.run([*command, *args], capture_output=True, text=True, timeout=900)
    if done.returncode != 0:
        raise RuntimeError(done.stderr.strip().splitlines()[-1] if done.stderr else "submit failed")
    return done.stdout


def download(url: str, target: Path) -> None:
    """Download to a .part file, then rename, so a half-written file is never queued."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as response, part.open("wb") as f:
        shutil.copyfileobj(response, f, length=1 << 20)
    part.rename(target)


def download_youtube(youtube_id: str, target: Path, max_seconds: float) -> dict:
    """Download the original video with audio; return its trimmed YouTube metadata.

    Raises RuntimeError when the video is gone, private, too long, or the download fails.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    stem = target.with_suffix("")
    command = [
        "yt-dlp",
        "--quiet",
        "--no-warnings",
        "--no-playlist",
        "--match-filter",
        f"duration <= {int(max_seconds)}",
        "--break-match-filters",
        f"duration <= {int(max_seconds)}",
        "-f",
        "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/b[height<=720]",
        "--merge-output-format",
        "mp4",
        "--write-info-json",
        "-o",
        f"{stem}.%(ext)s",
        f"https://www.youtube.com/watch?v={youtube_id}",
    ]
    done = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    info_file = Path(f"{stem}.info.json")
    if done.returncode != 0 or not target.exists():
        info_file.unlink(missing_ok=True)
        reason = (done.stderr.strip().splitlines() or ["filtered out (too long)"])[-1]
        raise RuntimeError(f"youtube: {reason[:200]}")
    info = json.loads(info_file.read_text()) if info_file.exists() else {}
    info_file.unlink(missing_ok=True)
    return {key: info.get(key) for key in YOUTUBE_KEEP}


def fetch(row: dict, local: Path, args: argparse.Namespace) -> dict:
    """Put one video at `local`; return how it was sourced (merged into its state record)."""
    if args.source == "youtube":
        youtube_id = Path(row["file_name"]).stem
        try:
            info = download_youtube(youtube_id, local, row["trimmed_duration"] * args.yt_max_ratio)
            time.sleep(args.yt_gap)
            return {"source": "youtube", "youtube": info}
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            time.sleep(args.yt_gap)
            if not args.hf_fallback:
                raise RuntimeError(str(error)) from error
            print(f"silent {row['category']}/{row['file_name']}: {error}", flush=True)
    download(resolve_url(row["folder"], row["file_name"]), local)
    return {"source": "hf"}


def settle(record: dict, args: argparse.Namespace, state_file: Path, state: dict) -> bool:
    """Close out one in-flight video if it finished; return whether it did."""
    local = args.video_root / record["category"] / record["file_name"]
    export = args.export_root / record["video_id"]
    if (export / "manifest.json").exists():
        status = "done"
        from_youtube = record.get("source") == "youtube"
        source = {
            "dataset": DATASET,
            "category": record["category"],
            "file_name": record["file_name"],
            "trimmed_duration": record["trimmed_duration"],
            "num_segments": record.get("num_segments"),
            "source": record.get("source", "hf"),
            "has_audio": from_youtube,
            "license": YOUTUBE_LICENSE if from_youtube else LICENSE,
            "youtube": record.get("youtube"),
        }
        # The flow's export folder belongs to root (the worker), so sources go in a folder of ours.
        sources = args.export_root / "_sources"
        sources.mkdir(exist_ok=True)
        (sources / f"{record['video_id']}.json").write_text(json.dumps(source, indent=2))
    elif (run_state := flow_state(record["video_id"])) in DEAD_STATES:
        attempt = record.get("attempt", 1)
        if run_state in RETRY_STATES and attempt < args.max_attempts and local.exists():
            container_path = f"/data/videos/cul/{record['category']}/{record['file_name']}"
            worker("--file", container_path, "--attempt", str(attempt + 1))
            save(state_file, state, {**record, "attempt": attempt + 1})
            print(f"retry  {record['category']}/{record['file_name']} (attempt {attempt + 1})")
            return False
        status = "failed"
    else:
        return False
    local.unlink(missing_ok=True)
    save(state_file, state, {**record, "status": status})
    print(f"{status:6} {record['category']}/{record['file_name']} -> {record['video_id']}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--categories", default="excel,vscode,salesforce,photoshop,autocad,blender")
    parser.add_argument("--min-dur", type=float, default=60)
    parser.add_argument("--max-dur", type=float, default=900)
    parser.add_argument("--inflight", type=int, default=4)
    parser.add_argument("--max-videos", type=int, default=0, help="stop after N queued (0 = all)")
    parser.add_argument("--disk-floor-gb", type=float, default=60)
    parser.add_argument(
        "--video-root", type=Path, default=Path("/media/tinhanhnguyen/main/cua_data/videos/cul")
    )
    parser.add_argument(
        "--export-root", type=Path, default=Path("/media/tinhanhnguyen/main/cua_data/export")
    )
    parser.add_argument(
        "--meta-dir",
        type=Path,
        default=Path("/media/tinhanhnguyen/sub/dataset/computer-use-large/meta"),
    )
    parser.add_argument("--poll", type=float, default=30)
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="flow runs per video when runs crash or are cancelled",
    )
    parser.add_argument("--source", choices=["youtube", "hf"], default="youtube")
    parser.add_argument(
        "--no-hf-fallback",
        dest="hf_fallback",
        action="store_false",
        help="skip a video whose YouTube original is gone instead of using the silent file",
    )
    parser.add_argument(
        "--yt-max-ratio",
        type=float,
        default=2.0,
        help="skip originals longer than this many times the trimmed duration",
    )
    parser.add_argument("--yt-gap", type=float, default=15, help="seconds between YouTube fetches")
    args = parser.parse_args()

    args.video_root.mkdir(parents=True, exist_ok=True)
    args.meta_dir.mkdir(parents=True, exist_ok=True)
    state_file = args.video_root / "state.jsonl"
    state = load_state(state_file)
    categories = [c.strip() for c in args.categories.split(",") if c.strip()]
    pending = [
        row
        for row in load_candidates(args.meta_dir, categories, args.min_dur, args.max_dur)
        if row["file_name"] not in state
    ]
    queued = sum(1 for r in state.values() if r["status"] in {"queued", "done", "failed"})
    print(f"{len(pending)} candidate video(s), {queued} already handled", flush=True)

    while True:
        inflight = [r for r in state.values() if r["status"] == "queued"]
        # Settle every in-flight video (a list, not a generator, so any() cannot short-circuit).
        settled = [settle(r, args, state_file, state) for r in inflight]
        if any(settled):
            worker("--cleanup")
        inflight = [r for r in state.values() if r["status"] == "queued"]

        out_of_work = not pending or (args.max_videos and queued >= args.max_videos)
        if out_of_work and not inflight:
            print("all videos handled")
            return
        free_gb = shutil.disk_usage(args.video_root).free / 1e9
        while (
            pending
            and len(inflight) < args.inflight
            and free_gb > args.disk_floor_gb
            and not (args.max_videos and queued >= args.max_videos)
        ):
            row = pending.pop(0)
            local = args.video_root / row["category"] / row["file_name"]
            record = {key: row[key] for key in ("file_name", "category", "trimmed_duration")}
            record["num_segments"] = row.get("num_segments")
            try:
                record.update(fetch(row, local, args))
                container_path = f"/data/videos/cul/{row['category']}/{row['file_name']}"
                out = worker("--file", container_path)
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
                local.unlink(missing_ok=True)
                save(state_file, state, {**record, "status": "skipped", "error": str(error)})
                print(f"skip   {row['category']}/{row['file_name']}: {error}", flush=True)
                continue
            match = re.search(r"-> (\S+)", out)
            record["video_id"] = match.group(1) if match else ""
            save(state_file, state, {**record, "status": "queued"})
            inflight.append(record)
            queued += 1
            print(
                f"queued {row['category']}/{row['file_name']} ({record['source']})"
                f" -> {record['video_id']}"
            )
        sys.stdout.flush()
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
