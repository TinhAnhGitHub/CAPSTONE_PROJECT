"""Watch the CUA data run and repair the failures seen so far, every --interval seconds.

Runs on the host (standard library only), as a systemd user service:

    python3 -u scripts/cua_watchdog.py

Checks and repairs (each action is one line in the log, prefixed ACTION or ALERT):
  * Leaked concurrency slots. A task killed mid-run (OOM, restart) never gives its slot
    back, and once every slot of a tag is "held" all runs wait forever. When a tag limit
    holds at least --leak-min more slots than there are RUNNING task runs with that tag (a
    task holds its slot briefly before it shows as RUNNING), for --leak-checks checks in a
    row, its active slots are set to the running count. The same for the data deployment's
    run slots against its running flow runs.
  * Stuck runs. A RUNNING flow run with no task-run state change for --stuck-min minutes is
    cancelled and its engine process killed; cua_youtube_submit.py then queues it again.
  * Worker OOM. "killed by signal 9" in the worker log is reported (the slots it leaks are
    repaired by the check above).
  * YouTube bot blocking. When the last --bot-window results of a yt-dlp service are all
    "confirm you're not a bot", that service is stopped for --bot-pause-min minutes, then
    started again (it resumes from its archive).
  * Dead services. cua-submit is started again if it is not running.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import urllib.parse
import urllib.request
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PREFECT_API = "http://127.0.0.1:4200/api"
WORKER = "cua-data-pipeline-prefect-worker-1"
DEPLOYMENT = "Video Data Flow/video-data-deployment"
APP = Path(__file__).resolve().parents[1]
YOUTUBE = Path("/media/tinhanhnguyen/main/cua_data/videos/youtube")
DOWNLOADERS = ("download",)  # unit yt-download, log download.log (see download.sh)
BOT = "confirm you’re not a bot"
GOOD = re.compile(r"\[Merger\]|has already been recorded in the archive|\[download\] 100%")


def log(kind: str, message: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {kind:6} {message}", flush=True)


def api(method: str, path: str, body: dict | None = None) -> Any:  # noqa: ANN401
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        f"{PREFECT_API}{path}", data, {"content-type": "application/json"}, method=method
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        raw = response.read()
    return json.loads(raw) if raw else None


def sh(*command: str, timeout: float = 60) -> subprocess.CompletedProcess:
    return subprocess.run(command, capture_output=True, text=True, timeout=timeout)


def parse_time(value: str | None) -> float:
    if not value:
        return 0.0
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


class Watchdog:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.leaks: dict[str, int] = {}
        self.log_offsets: dict[str, int] = {}
        self.recent: dict[str, deque[bool]] = {
            c: deque(maxlen=args.bot_window) for c in DOWNLOADERS
        }
        self.paused_until: dict[str, float] = {}
        self.last_worker_check = datetime.now(UTC)
        self.deployment_id: str | None = None

    # -- Prefect -------------------------------------------------------------------------

    def running_tasks_with_tag(self, tag: str) -> int:
        return api(
            "POST",
            "/task_runs/count",
            {"task_runs": {"state": {"type": {"any_": ["RUNNING"]}}, "tags": {"all_": [tag]}}},
        )

    def running_flow_runs(self) -> list[dict]:
        if self.deployment_id is None:
            flow, name = DEPLOYMENT.split("/")
            self.deployment_id = api(
                "GET", f"/deployments/name/{urllib.parse.quote(flow)}/{urllib.parse.quote(name)}"
            )["id"]
        return api(
            "POST",
            "/flow_runs/filter",
            {
                "flow_runs": {"state": {"type": {"any_": ["RUNNING", "PENDING"]}}},
                "deployments": {"id": {"any_": [self.deployment_id]}},
                "limit": 200,
            },
        )

    def check_slots(self, runs: list[dict]) -> None:
        for limit in api("POST", "/v2/concurrency_limits/filter", {"limit": 100}):
            name, active = limit["name"], limit["active_slots"]
            if name.startswith("tag:"):
                in_use = self.running_tasks_with_tag(name.removeprefix("tag:"))
            elif name == f"deployment:{self.deployment_id}":
                in_use = len(runs)
            else:
                continue
            if active - in_use >= self.args.leak_min:
                self.leaks[name] = self.leaks.get(name, 0) + 1
                if self.leaks[name] >= self.args.leak_checks:
                    api("PATCH", f"/v2/concurrency_limits/{name}", {"active_slots": in_use})
                    log("ACTION", f"{name}: {active} slots held, {in_use} in use -> reset")
                    self.leaks[name] = 0
            else:
                self.leaks[name] = 0

    def kill_engine(self, flow_run_id: str) -> None:
        script = (
            "for p in /proc/[0-9]*; do "
            f'grep -qa "{flow_run_id}" $p/environ 2>/dev/null && '
            'grep -qa "prefect.engine" $p/cmdline && kill ${p#/proc/} && echo ${p#/proc/}; '
            "done"
        )
        done = sh("docker", "exec", WORKER, "sh", "-c", script)
        if done.stdout.strip():
            log("ACTION", f"killed engine pid(s) {done.stdout.split()} of {flow_run_id}")

    def check_stuck(self, runs: list[dict]) -> None:
        now = time.time()
        for run in runs:
            if run["state_type"] != "RUNNING":
                continue
            tasks = api(
                "POST",
                "/task_runs/filter",
                {"flow_runs": {"id": {"any_": [run["id"]]}}, "limit": 200},
            )
            last = max(
                [parse_time(run.get("start_time"))]
                + [parse_time((t.get("state") or {}).get("timestamp")) for t in tasks]
            )
            idle_min = (now - last) / 60
            if idle_min > self.args.stuck_min:
                api(
                    "POST",
                    f"/flow_runs/{run['id']}/set_state",
                    {
                        "state": {
                            "type": "CANCELLED",
                            "name": "Cancelled",
                            "message": f"watchdog: no progress for {idle_min:.0f} min",
                        },
                        "force": True,
                    },
                )
                log("ACTION", f"cancelled {run['name']}: no progress for {idle_min:.0f} min")
                self.kill_engine(run["id"])

    def check_worker_log(self) -> None:
        since = self.last_worker_check.strftime("%Y-%m-%dT%H:%M:%SZ")
        self.last_worker_check = datetime.now(UTC)
        done = sh("docker", "logs", "--since", since, WORKER, timeout=60)
        kills = (done.stdout + done.stderr).count("killed by signal 9")
        if kills:
            log("ALERT", f"worker: {kills} Dask worker(s) OOM-killed since {since}")

    # -- downloads -----------------------------------------------------------------------

    def start_downloader(self, category: str) -> None:
        sh("systemctl", "--user", "reset-failed", f"yt-{category}")
        out = YOUTUBE / f"{category}.log"
        sh(
            "systemd-run", "--user", "--unit", f"yt-{category}",
            "-p", f"StandardOutput=append:{out}", "-p", f"StandardError=append:{out}",
            str(YOUTUBE / "download.sh"),
        )  # fmt: skip

    def check_downloads(self) -> None:
        now = time.time()
        for category in DOWNLOADERS:
            if category in self.paused_until:
                if now >= self.paused_until[category]:
                    del self.paused_until[category]
                    self.recent[category].clear()
                    self.start_downloader(category)
                    log("ACTION", f"yt-{category}: pause over, downloading again")
                continue
            path = YOUTUBE / f"{category}.log"
            if not path.exists():
                continue
            size = path.stat().st_size
            offset = self.log_offsets.get(category, size)  # start at the end on first look
            if size < offset:
                offset = 0
            with path.open("rb") as f:
                f.seek(offset)
                chunk = f.read().decode(errors="replace")
            self.log_offsets[category] = size
            for line in chunk.splitlines():
                if "ERROR:" in line:
                    self.recent[category].append(BOT in line)
                elif GOOD.search(line):
                    self.recent[category].append(False)
            window = self.recent[category]
            if len(window) == window.maxlen and all(window):
                sh("systemctl", "--user", "stop", f"yt-{category}")
                self.paused_until[category] = now + self.args.bot_pause_min * 60
                log(
                    "ALERT",
                    f"yt-{category}: last {len(window)} results all bot-blocked by YouTube; "
                    f"paused {self.args.bot_pause_min:.0f} min",
                )

    # -- services ------------------------------------------------------------------------

    def check_services(self) -> None:
        state = sh("systemctl", "--user", "is-active", "cua-submit").stdout.strip()
        if state != "active":
            sh("systemctl", "--user", "reset-failed", "cua-submit")
            sh(
                "systemd-run", "--user", "--unit", "cua-submit",
                f"--working-directory={APP}",
                "-p", f"StandardOutput=append:{YOUTUBE / 'submit.log'}",
                "-p", f"StandardError=append:{YOUTUBE / 'submit.log'}",
                "-p", "Restart=on-failure",
                "/usr/bin/python3", "-u", "scripts/cua_youtube_submit.py",
            )  # fmt: skip
            log("ACTION", f"cua-submit was {state}; started it again")

    def tick(self) -> None:
        for check in (self.check_prefect, self.check_worker_log, self.check_downloads,
                      self.check_services):  # fmt: skip
            try:
                check()
            except Exception as error:  # noqa: BLE001 - one failed check must not stop the rest
                log("ERROR", f"{check.__name__}: {error!r}"[:300])

    def check_prefect(self) -> None:
        runs = self.running_flow_runs()
        self.check_slots(runs)
        self.check_stuck(runs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--interval", type=float, default=60)
    parser.add_argument("--leak-checks", type=int, default=3, help="checks in a row before reset")
    parser.add_argument(
        "--leak-min", type=int, default=4, help="held minus in-use slots that count as a leak"
    )
    parser.add_argument("--stuck-min", type=float, default=30)
    parser.add_argument("--bot-window", type=int, default=15)
    parser.add_argument("--bot-pause-min", type=float, default=60)
    args = parser.parse_args()
    dog = Watchdog(args)
    log("START", f"interval {args.interval:.0f}s, stuck after {args.stuck_min:.0f} min")
    beat = 0
    while True:
        dog.tick()
        beat += 1
        if beat % 30 == 0:
            log("OK", "alive")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
