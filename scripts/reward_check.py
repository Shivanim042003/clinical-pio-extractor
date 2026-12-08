#!/usr/bin/env python
"""Reward sanity check on saved model outputs (no GPU, no model calls).

Usage:
  python scripts/reward_check.py --outputs results/sft_ep3_s42_dev.jsonl

Prints the reward distribution under the default config and under soft_floor, how often the
recall cap and the over-prediction penalty fire, and reference rewards for gold, empty and
broken outputs. Use it to look at the reward BEFORE training with it. Dev split by default;
thresholds are tuned on dev only and frozen before test.
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pio.data import read_jsonl  # noqa: E402
from pio.formatter import ELEMENTS  # noqa: E402
from pio.reward import RewardConfig, reward_breakdown  # noqa: E402


def summarize(name, rows):
    r = np.array([x["reward"] for x in rows])
    q = np.quantile(r, [0.1, 0.25, 0.5, 0.75, 0.9])
    print("%-14s mean %.3f  sd %.3f  q10/25/50/75/90 = %s" % (
        name, r.mean(), r.std(), " ".join("%.2f" % v for v in q)))
    print("%-14s zero %.3f  capped %.3f  over-penalized %.3f  frac reward>0.9 %.3f" % (
        "", (r == 0).mean(), np.mean([x["capped"] for x in rows]),
        np.mean([x["over"] for x in rows]), (r > 0.9).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args()
    if args.split == "test" and not args.allow_test:
        sys.exit("Refusing to use the test split without --allow-test.")

    gold = {x["pmid"]: x for x in read_jsonl(Path(args.data_dir) / ("%s.jsonl" % args.split))}
    out = {}
    for line in open(args.outputs, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out[r["pmid"]] = r["output"]
    pm = [p for p in gold if p in out]
    print("%s: %d abstracts scored with reward config defaults" % (args.outputs, len(pm)))

    default = RewardConfig()
    soft = replace(default, soft_floor=True)
    for name, cfg in (("default(hard)", default), ("soft_floor", soft)):
        rows = [reward_breakdown(out[p], gold[p]["text"], gold[p]["spans"], cfg) for p in pm]
        summarize(name, rows)

    rows = [reward_breakdown(out[p], gold[p]["text"], gold[p]["spans"], default) for p in pm]
    valid = [x for x in rows if x["valid"]]
    print("\nvalid outputs: %d | mean f1 %.3f | mean grounding %.3f | mean recall %.3f" % (
        len(valid), np.mean([x["f1"] for x in valid]), np.mean([x["grounding"] for x in valid]),
        np.mean([x["recall"] for x in valid])))
    capped_valid = [x for x in valid if x["capped"]]
    if capped_valid:
        print("capped (recall < floor) among valid: %d, their mean f1 %.3f" % (
            len(capped_valid), np.mean([x["f1"] for x in capped_valid])))

    print("\nreference rewards (should be: gold 1.0, others low):")
    ref = {"gold": [], "empty lists": [], "not JSON": [], "all-population copy": []}
    for p in pm:
        g, t = gold[p]["spans"], gold[p]["text"]
        ref["gold"].append(reward_breakdown(json.dumps({e: list(g.get(e, [])) for e in ELEMENTS}), t, g, default)["reward"])
        ref["empty lists"].append(reward_breakdown(json.dumps({e: [] for e in ELEMENTS}), t, g, default)["reward"])
        ref["not JSON"].append(reward_breakdown("hello", t, g, default)["reward"])
        pop = list(g.get("population", []))
        ref["all-population copy"].append(reward_breakdown(
            json.dumps({"population": pop, "intervention": pop, "outcome": pop}), t, g, default)["reward"])
    for k, v in ref.items():
        print("  %-20s mean reward %.3f" % (k, np.mean(v)))


if __name__ == "__main__":
    main()
