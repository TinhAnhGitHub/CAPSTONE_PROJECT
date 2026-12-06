#!/usr/bin/env python3
"""Live prefill/decode throughput for a llama-server started with --metrics.

    python3 llama_monitor.py                      # lfm3-omni on :8085, every 5 s
    python3 llama_monitor.py --url http://127.0.0.1:8086 --interval 2 --csv asr.csv

Each row is the rate over the last interval, measured against wall-clock time:
  prefill tok/s   new prompt tokens processed (KV-cache hits excluded)
  cached tok/s    prompt tokens served from the KV cache
  decode tok/s    generated tokens, summed over all slots
  per-slot dec    average decode speed one request sees (the server's own figure)
  busy/decode     slots batched together in each decode step
  run / wait      requests in progress / queued for a free slot
  max ctx         largest context any slot has reached so far
"""
import argparse
import csv
import sys
import time
import urllib.request

FIELDS = [
    "time", "prefill_tps", "cached_tps", "decode_tps", "per_slot_decode_tps",
    "busy_per_decode", "running", "deferred", "n_tokens_max",
]


def scrape(url):
    with urllib.request.urlopen(url + "/metrics", timeout=5) as r:
        text = r.read().decode()
    out = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            name, _, val = line.rpartition(" ")
            out[name.removeprefix("llamacpp:")] = float(val)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8085")
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--csv", help="also append each row to this CSV file")
    a = ap.parse_args()

    writer = None
    if a.csv:
        f = open(a.csv, "a", newline="")
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(FIELDS)

    hdr = f"{'time':8} {'prefill t/s':>11} {'cached t/s':>10} {'decode t/s':>10} {'per-slot':>8} {'busy':>5} {'run':>4} {'wait':>5} {'max ctx':>8}"
    prev, t_prev = scrape(a.url), time.monotonic()
    print(hdr)
    n = 0
    while True:
        time.sleep(a.interval)
        try:
            cur = scrape(a.url)
        except Exception as e:  # server restarting: keep polling
            print(f"{time.strftime('%H:%M:%S')} scrape failed: {e}", file=sys.stderr)
            continue
        t = time.monotonic()
        dt = t - t_prev
        d = lambda k: max(cur.get(k, 0) - prev.get(k, 0), 0)  # counters reset on restart
        row = [
            time.strftime("%H:%M:%S"),
            (d("prompt_tokens_total") - d("prompt_tokens_cached_total")) / dt,
            d("prompt_tokens_cached_total") / dt,
            d("tokens_predicted_total") / dt,
            cur.get("predicted_tokens_seconds", 0),
            cur.get("n_busy_slots_per_decode", 0),
            int(cur.get("requests_processing", 0)),
            int(cur.get("requests_deferred", 0)),
            int(cur.get("n_tokens_max", 0)),
        ]
        if n and n % 20 == 0:
            print(hdr)
        print(f"{row[0]:8} {row[1]:11.0f} {row[2]:10.0f} {row[3]:10.1f} {row[4]:8.1f} {row[5]:5.1f} {row[6]:4d} {row[7]:5d} {row[8]:8d}", flush=True)
        if writer:
            writer.writerow([row[0]] + [round(x, 2) if isinstance(x, float) else x for x in row[1:]])
            f.flush()
        prev, t_prev, n = cur, t, n + 1


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
