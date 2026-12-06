"""Show the progress of the CUA data run: downloads, submissions, Prefect runs, exports, GPU.

Runs on the host with the standard library only:

    python3 scripts/cua_progress.py            # print once
    python3 scripts/cua_progress.py --watch 30 # refresh every 30 s (Ctrl-C to quit)

It flags runs that look stuck: a run going longer than --stuck-min minutes, or a concurrency
limit with every slot taken while the GPU is idle (slots leaked by killed runs; reset them).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import time
import urllib.request
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PREFECT_API = "http://127.0.0.1:4200/api"
ROOT = Path("/media/tinhanhnguyen/main/cua_data")
YOUTUBE = ROOT / "videos" / "youtube"
EXPORT = ROOT / "export"
CATEGORIES = ("vscode", "blender", "salesforce")
SERVICES = ("yt-download", "cua-submit", "cua-watchdog")


def api(path: str, body: dict | None = None) -> Any:  # noqa: ANN401
    data = json.dumps(body or {}).encode()
    request = urllib.request.Request(
        f"{PREFECT_API}{path}", data, {"content-type": "application/json"}
    )
    return json.load(urllib.request.urlopen(request, timeout=20))


def lines(path: Path) -> list[str]:
    try:
        return [x for x in path.read_text(errors="replace").splitlines() if x.strip()]
    except OSError:
        return []


def service_states() -> dict[str, str]:
    done = subprocess.run(
        ["systemctl", "--user", "is-active", *SERVICES], capture_output=True, text=True
    )
    return dict(zip(SERVICES, done.stdout.split(), strict=False))


def gpu() -> str:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        util, used, total = (x.strip() for x in out.split(","))
        return f"{util}% busy, {int(used) / 1024:.1f}/{int(total) / 1024:.1f} GB"
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return "n/a"


def minutes_since(iso: str | None) -> float:
    if not iso:
        return 0.0
    start = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    return (datetime.now(UTC) - start).total_seconds() / 60


def report(stuck_min: float) -> str:
    out: list[str] = []
    warn: list[str] = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out.append(f"CUA data run  {now}")

    services = service_states()
    out.append("services: " + "  ".join(f"{k}={v}" for k, v in services.items()))
    for name, state in services.items():
        if state != "active":
            warn.append(f"service {name} is {state}")

    # Downloads
    out.append("\nDOWNLOADS (yt-dlp)")
    out.append(f"  {'category':<11}{'done':>7}{'total':>8}{'errors':>8}{'%':>8}   size")
    for cat in CATEGORIES:
        total = len(lines(YOUTUBE / f"{cat}.txt"))
        done = len(lines(YOUTUBE / f"archive-{cat}.txt"))
        # Unique failed ids (a restart retries them): old per-category logs + download.log.
        failed = {
            m.group(1)
            for x in lines(YOUTUBE / f"{cat}.log") + lines(YOUTUBE / "download.log")
            if (x.startswith("ERROR:") or x.startswith(f"[{cat}] ERROR:"))
            and "not a bot" not in x  # bot blocks get retried, so they are not failures
            and (m := re.search(r"\] ([A-Za-z0-9_-]{11}):", x))
        }
        errors = len(failed - {x.split()[-1] for x in lines(YOUTUBE / f"archive-{cat}.txt")})
        size = sum(f.stat().st_size for f in (YOUTUBE / cat).glob("*.mp4")) / 1e9
        pct = 100 * (done + errors) / total if total else 0
        out.append(f"  {cat:<11}{done:>7}{total:>8}{errors:>8}{pct:>7.1f}%   {size:.1f} GB")

    # Submissions
    state: dict[str, dict] = {}
    for line in lines(YOUTUBE / "submitted.jsonl"):
        record = json.loads(line)
        state[record["file"]] = record
    counts = Counter((r["category"], r["status"]) for r in state.values())
    out.append("\nSUBMITTED (cua-submit)")
    out.append(f"  {'category':<11}{'queued':>8}{'done':>7}{'failed':>8}")
    for cat in CATEGORIES:
        out.append(
            f"  {cat:<11}{counts[cat, 'queued']:>8}{counts[cat, 'done']:>7}"
            f"{counts[cat, 'failed']:>8}"
        )
    sub_log = lines(YOUTUBE / "submit.log")
    errors = [x for x in sub_log[-50:] if "error" in x.lower()]
    if errors:
        warn.append(f"submitter: {errors[-1][:120]}")

    # Prefect
    out.append("\nPREFECT")
    try:
        types = ["RUNNING", "SCHEDULED", "PENDING", "COMPLETED", "FAILED", "CRASHED", "CANCELLED"]
        per_type = {
            t: api("/flow_runs/count", {"flow_runs": {"state": {"type": {"any_": [t]}}}})
            for t in types
        }
        out.append("  runs: " + "  ".join(f"{t.lower()}={n}" for t, n in per_type.items() if n))
        running = api(
            "/flow_runs/filter",
            {"flow_runs": {"state": {"type": {"any_": ["RUNNING"]}}}, "limit": 50},
        )
        for run in running:
            mins = minutes_since(run.get("start_time"))
            tasks = api("/task_runs/filter", {"flow_runs": {"id": {"any_": [run["id"]]}}})
            stages = Counter(
                (t["task_key"].split("-")[0].removesuffix("_task"), t["state_type"]) for t in tasks
            )
            active = sorted(
                {f"{name}:{st.lower()}" for (name, st), _ in stages.items() if st != "COMPLETED"}
            )
            done_n = sum(n for (_, st), n in stages.items() if st == "COMPLETED")
            out.append(
                f"  {run['name']:<40}{mins:>5.0f} min  {done_n} tasks done  "
                + (", ".join(active) or "finishing")
            )
            if mins > stuck_min:
                warn.append(f"{run['name']} running {mins:.0f} min (> {stuck_min:.0f})")
        limits = api("/v2/concurrency_limits/filter", {"limit": 50})
        out.append(
            "  slots: "
            + "  ".join(
                f"{lim['name'].replace('deployment:', 'dep:')[:20]}={lim['active_slots']}/"
                f"{lim['limit']}"
                for lim in limits
            )
        )
        gpu_text = gpu()
        idle = gpu_text.startswith("0%")
        for lim in limits:
            if lim["name"].startswith("tag:") and lim["active_slots"] >= lim["limit"] and idle:
                warn.append(f"{lim['name']} full but GPU idle: leaked slots? reset to 0")
    except OSError as error:
        warn.append(f"Prefect API unreachable: {error}")
        gpu_text = gpu()

    # Exports
    exports = (
        [d for d in EXPORT.iterdir() if (d / "manifest.json").exists()] if EXPORT.exists() else []
    )
    recent = sorted(exports, key=lambda d: (d / "manifest.json").stat().st_mtime)[-3:]
    out.append("\nEXPORTS")
    out.append(f"  {len(exports)} videos in {EXPORT}")
    for d in reversed(recent):
        when = datetime.fromtimestamp((d / "manifest.json").stat().st_mtime).strftime("%H:%M")
        out.append(f"  last: {when}  {d.name}")
    last_hour = sum(
        1 for d in exports if time.time() - (d / "manifest.json").stat().st_mtime < 3600
    )
    out.append(f"  finished in the last hour: {last_hour}")

    free = shutil.disk_usage(ROOT).free / 1e9
    out.append(f"\nGPU {gpu_text}   disk free {free:.0f} GB")
    if free < 60:
        warn.append(f"only {free:.0f} GB free on {ROOT}")

    out.append("\n" + ("WARNINGS\n  " + "\n  ".join(warn) if warn else "OK: nothing looks stuck"))
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--watch", type=float, default=0, help="refresh every N seconds")
    parser.add_argument("--stuck-min", type=float, default=60)
    args = parser.parse_args()
    if not args.watch:
        print(report(args.stuck_min))
        return
    try:
        while True:
            text = report(args.stuck_min)
            print("\033[2J\033[H" + text, flush=True)
            time.sleep(args.watch)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
