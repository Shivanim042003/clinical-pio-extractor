"""Time the /extract endpoint on real abstracts. Dev data only: refuses the test file.

Usage (API and llama-server already running):
    python scripts/time_api.py --n 20
"""
import argparse
import json
import os
import statistics
import time

import requests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--data", default="data/processed/dev.jsonl")
    ap.add_argument("--n", type=int, default=20, help="timed requests")
    ap.add_argument("--warmup", type=int, default=1, help="untimed requests first")
    a = ap.parse_args()
    assert "test" not in os.path.basename(a.data).lower(), "dev data only; do not time on the test file"

    rows = [json.loads(line) for line in open(a.data, encoding="utf-8") if line.strip()]
    warm, timed = rows[:a.warmup], rows[a.warmup:a.warmup + a.n]
    assert len(timed) == a.n, "not enough rows in " + a.data

    def call(x):
        t0 = time.time()
        r = requests.post(a.url + "/extract", json={"text": x["text"]}, timeout=900)
        r.raise_for_status()
        return time.time() - t0, r.json()

    for x in warm:
        call(x)
    lat, valid, words = [], 0, []
    for x in timed:
        dt, body = call(x)
        lat.append(dt)
        valid += bool(body["valid"])
        words.append(len(x["text"].split()))
    lat_sorted = sorted(lat)
    p90 = lat_sorted[min(len(lat) - 1, int(0.9 * len(lat)))]
    print("requests timed: %d (after %d warm-up) | valid: %d/%d" % (len(lat), len(warm), valid, len(lat)))
    print("seconds per abstract: mean %.1f  median %.1f  p90 %.1f  min %.1f  max %.1f"
          % (statistics.mean(lat), statistics.median(lat), p90, min(lat), max(lat)))
    print("mean abstract length: %.0f words" % statistics.mean(words))


if __name__ == "__main__":
    main()