#!/usr/bin/env python
"""Paired bootstrap: does system A beat system B on the same abstracts?

Usage:
  python scripts/compare_outputs.py --a results/sft_ep3_s42_dev.jsonl --b results/sft_s42_dev.jsonl
Reports the micro-F1 gain of A over B (strict and partial) with a paired 95% CI that resamples
the SAME abstracts for both systems. The test split needs --allow-test.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pio.data import read_jsonl  # noqa: E402
from pio.metrics import paired_bootstrap, score_doc  # noqa: E402


def load(path, gold):
    rows = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            rows[r["pmid"]] = r["output"]
    missing = [p for p in gold if p not in rows]
    if missing:
        sys.exit("%s is missing %d abstracts" % (path, len(missing)))
    return [score_doc(rows[p], gold[p]["text"], gold[p]["spans"]) for p in gold]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args()
    if args.split == "test" and not args.allow_test:
        sys.exit("Refusing to score the test split without --allow-test.")
    gold = {x["pmid"]: x for x in read_jsonl(Path(args.data_dir) / ("%s.jsonl" % args.split))}
    sa, sb = load(args.a, gold), load(args.b, gold)
    print("A = %s\nB = %s\nn = %d abstracts (%s)" % (args.a, args.b, len(gold), args.split))
    for mode in ("partial", "strict"):
        r = paired_bootstrap(sa, sb, mode=mode, n_boot=args.n_boot)
        print("%-7s gain of A over B: %+.4f  95%% CI [%+.4f, %+.4f]  %s" % (
            mode, r["gain"], r["ci_low"], r["ci_high"],
            "SIGNIFICANT" if r["significant"] else "not significant"))


if __name__ == "__main__":
    main()
