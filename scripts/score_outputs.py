#!/usr/bin/env python
"""Score saved model outputs (a JSONL with {"pmid", "output"} per line) against gold.

Usage:
  python scripts/score_outputs.py --outputs results/fewshot_dev.jsonl
  python scripts/score_outputs.py --outputs results/fewshot_dev.jsonl --salvage   # diagnostic only

The test split is protected: scoring it needs --allow-test, so tuning on test never happens by accident.
Validity is always the strict parse. --salvage recovers strings from broken output and is a
DIAGNOSTIC, not a model result: report it as a separate, labelled row.
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pio.data import read_jsonl  # noqa: E402
from pio.formatter import ELEMENTS, parse_prediction  # noqa: E402
from pio.metrics import evaluate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--salvage", action="store_true", help="DIAGNOSTIC ONLY: recover strings from broken outputs")
    ap.add_argument("--allow-test", action="store_true", help="required to score the test split")
    args = ap.parse_args()

    if args.split == "test" and not args.allow_test:
        sys.exit("Refusing to score the test split without --allow-test (test is for final runs only).")

    gold = {x["pmid"]: x for x in read_jsonl(Path(args.data_dir) / f"{args.split}.jsonl")}
    rows = [json.loads(line) for line in open(args.outputs, encoding="utf-8") if line.strip()]
    missing = [r["pmid"] for r in rows if r["pmid"] not in gold]
    if missing:
        sys.exit(f"{len(missing)} PMIDs in the outputs are not in the {args.split} split (wrong split?)")
    if len(rows) != len(gold):
        print(f"WARNING: {len(rows)} outputs for {len(gold)} {args.split} abstracts; scoring the {len(rows)} present.")

    outs = [r["output"] for r in rows]
    texts = [gold[r["pmid"]]["text"] for r in rows]
    golds = [gold[r["pmid"]]["spans"] for r in rows]
    res = evaluate(outs, texts, golds, n_boot=args.n_boot, salvage=args.salvage)

    label = "SALVAGED (diagnostic only)" if args.salvage else "raw"
    print(f"{args.outputs}  split={args.split}  n={res['n_docs']}  [{label}]")
    print("strict JSON validity %.3f   salvaged %.3f   grounding %.3f"
          % (res["json_validity"], res["salvaged_rate"], res["grounding_rate"]))
    for m in ("strict", "partial"):
        print("%-7s micro P %.3f R %.3f F1 %.3f   95%% CI [%.3f, %.3f]" % (
            m, res[m + "_micro_p"], res[m + "_micro_r"], res[m + "_micro_f1"],
            res[m + "_micro_f1_ci_low"], res[m + "_micro_f1_ci_high"]))
    for el in ELEMENTS:
        print("partial %-13s P %.3f R %.3f F1 %.3f" % (
            el, res[f"partial_{el}_p"], res[f"partial_{el}_r"], res[f"partial_{el}_f1"]))
    fenced = sum(o.strip().startswith("```") for o in outs)
    invalid = sum(parse_prediction(o) is None for o in outs)
    print("code-fenced %d/%d   strictly invalid %d/%d" % (fenced, len(outs), invalid, len(outs)))
    ok = [parse_prediction(o) for o in outs if parse_prediction(o)]
    if ok:
        print("mean predicted spans per abstract (valid outputs): %.1f"
              % st.mean(sum(len(p[e]) for e in ELEMENTS) for p in ok))


if __name__ == "__main__":
    main()
