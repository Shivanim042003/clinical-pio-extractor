#!/usr/bin/env python
"""Convert EBM-NLP (starting_spans) into train/dev/test JSONL plus a stats file.

Usage:
  python scripts/prepare_data.py --root /path/to/ebm_nlp_2_00 --out data/processed
  python scripts/prepare_data.py --root ... --out ... --chunk-max-chars 600   # also write chunked files

Get the data from https://github.com/bepnye/EBM-NLP (ebm_nlp_2_00.tar.gz). Its license is not
stated on the Hugging Face card; check the corpus homepage and do not republish the data.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pio.data import chunk_record, load_ebm_nlp, write_jsonl  # noqa: E402
from pio.formatter import ELEMENTS, build_prompt, spans_to_target, target_to_json  # noqa: E402
from pio.metrics import dedupe  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="path to the extracted ebm_nlp_2_00 directory")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--dev-pct", type=int, default=10, help="percent of TRAIN abstracts used as dev (hash of PMID)")
    ap.add_argument("--chunk-max-chars", type=int, default=0, help="if >0, also write sentence-chunked files")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records, stats = load_ebm_nlp(args.root, args.dev_pct)

    verbatim_dropped = 0
    dup_gold = {sp: 0 for sp in ('train', 'dev', 'test')}
    for sp in ("train", "dev", "test"):
        rows = []
        for r in (x for x in records if x["split"] == sp):
            target, dropped = spans_to_target(r["spans"], r["text"])
            verbatim_dropped += dropped
            dup_gold[sp] += sum(len(r['spans'][e]) - len(dedupe(r['spans'][e])) for e in ELEMENTS)
            rows.append({"pmid": r["pmid"], "text": r["text"], "spans": r["spans"],
                         "missing": r["missing"], "prompt": build_prompt(r["text"]),
                         "target": target_to_json(target)})
        write_jsonl(out / f"{sp}.jsonl", rows)

    stats["verbatim_check_dropped_spans"] = verbatim_dropped
    stats["duplicate_gold_spans_removed_by_dedupe"] = dup_gold
    if args.chunk_max_chars > 0:
        cdropped = 0
        for sp in ("train", "dev", "test"):
            rows = []
            for r in (x for x in records if x["split"] == sp):
                chunks, d = chunk_record(r, args.chunk_max_chars)
                cdropped += d
                for c in chunks:
                    target, _ = spans_to_target(c["spans"], c["text"])
                    rows.append({**c, "prompt": build_prompt(c["text"]), "target": target_to_json(target)})
            write_jsonl(out / f"{sp}_chunks.jsonl", rows)
        stats["chunk_boundary_dropped_spans"] = cdropped
        stats["chunk_max_chars"] = args.chunk_max_chars

    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
