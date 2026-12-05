"""EBM-NLP loader (starting_spans version) and deterministic splits.

On-disk layout (verified against the bepnye/EBM-NLP release, ebm_nlp_2_00):
  documents/{PMID}.txt      raw abstract text
  documents/{PMID}.tokens   one token per line
  annotations/aggregated/starting_spans/{participants|interventions|outcomes}/
      train/{PMID}.AGGREGATED.ann          crowd labels (aggregated by voting)
      test/gold/{PMID}.AGGREGATED.ann      expert labels  <- official test set
      test/crowd/...                       crowd labels for test docs (NOT used)
  *.ann: one 0/1 label per token per line (starting_spans).

Splits: the official expert test set is kept as test. Dev is carved out of the training
partition by hashing the PMID, so it is deterministic and independent of any seed.
A missing annotation file for an element is treated as "no spans" and counted separately
from an annotated-but-empty element in the stats.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from .formatter import ELEMENTS, collapse_ws

ELEMENT_DIRS = {"population": "participants", "intervention": "interventions", "outcome": "outcomes"}
ANN_DIR = Path("annotations") / "aggregated" / "starting_spans"
ALIGN_WINDOW = 40  # max chars a token may be searched ahead before it counts as unaligned


def align_tokens(text: str, tokens: List[str]) -> Tuple[List[Optional[Tuple[int, int]]], int]:
    """Map each token to (start, end) char offsets in ``text`` (None if it cannot be aligned)."""
    offsets: List[Optional[Tuple[int, int]]] = []
    pos, failed = 0, 0
    for tok in tokens:
        if not tok:
            offsets.append(None)
            continue
        i = text.find(tok, pos)
        if i == -1 or i - pos > ALIGN_WINDOW:
            offsets.append(None)
            failed += 1
            continue
        offsets.append((i, i + len(tok)))
        pos = i + len(tok)
    return offsets, failed


def _runs(labels: List[int]) -> List[Tuple[int, int]]:
    """Token index ranges [i, j) of consecutive non-zero labels."""
    out, start = [], None
    for k, lab in enumerate(labels):
        if lab != 0 and start is None:
            start = k
        elif lab == 0 and start is not None:
            out.append((start, k))
            start = None
    if start is not None:
        out.append((start, len(labels)))
    return out


def is_dev(pmid: str, dev_pct: int = 10) -> bool:
    h = int(hashlib.sha1(pmid.encode()).hexdigest(), 16) % 100
    return h < dev_pct


def _read_labels(path: Path) -> List[int]:
    return [int(x) for x in path.read_text(encoding="utf-8").split() if x.strip() != ""]


def _load_doc(root: Path, pmid: str, ann_paths: Dict[str, Optional[Path]], split: str,
              stats: Dict[str, int]) -> Optional[dict]:
    text = (root / "documents" / f"{pmid}.txt").read_text(encoding="utf-8")
    tokens = (root / "documents" / f"{pmid}.tokens").read_text(encoding="utf-8").split("\n")
    if tokens and tokens[-1] == "":
        tokens = tokens[:-1]
    offsets, failed = align_tokens(text, tokens)
    stats["tokens_total"] += len(tokens)
    stats["tokens_unaligned"] += failed

    spans: Dict[str, List[str]] = {el: [] for el in ELEMENTS}
    offs: Dict[str, List[List[int]]] = {el: [] for el in ELEMENTS}
    missing: List[str] = []
    for el in ELEMENTS:
        p = ann_paths[el]
        if p is None:
            missing.append(el)
            continue
        labels = _read_labels(p)
        if len(labels) != len(tokens):
            stats["label_length_mismatch"] += 1
            missing.append(el)
            continue
        for a, b in _runs(labels):
            ok = [offsets[k] for k in range(a, b) if offsets[k] is not None]
            if len(ok) != (b - a):  # any unaligned token inside the span: drop the span
                stats["spans_dropped_unaligned"] += 1
                continue
            s, e = ok[0][0], ok[-1][1]
            span = collapse_ws(text[s:e])
            if span:
                spans[el].append(span)
                offs[el].append([s, e])
    return {"pmid": pmid, "split": split, "text": text.strip(), "text_offset": len(text) - len(text.lstrip()),
            "spans": spans, "span_offsets": offs, "missing": missing}


def load_ebm_nlp(root: str | Path, dev_pct: int = 10) -> Tuple[List[dict], Dict]:
    """Load all abstracts. Returns (records, stats). Records carry split in {train, dev, test}."""
    root = Path(root)
    base = root / ANN_DIR
    stats: Dict[str, int] = {"tokens_total": 0, "tokens_unaligned": 0, "spans_dropped_unaligned": 0,
                             "label_length_mismatch": 0}
    records: List[dict] = []

    def collect(sub: str) -> Dict[str, Dict[str, Path]]:
        found: Dict[str, Dict[str, Path]] = {}
        for el in ELEMENTS:
            d = base / ELEMENT_DIRS[el] / sub
            if not d.is_dir():
                continue
            for f in d.glob("*.ann"):
                found.setdefault(f.name.split(".")[0], {})[el] = f
        return found

    train_files = collect("train")
    test_files = collect("test/gold")
    overlap = set(train_files) & set(test_files)
    if overlap:
        raise ValueError(f"{len(overlap)} PMIDs appear in both train and test gold")

    for pmid in sorted(train_files):
        split = "dev" if is_dev(pmid, dev_pct) else "train"
        paths = {el: train_files[pmid].get(el) for el in ELEMENTS}
        records.append(_load_doc(root, pmid, paths, split, stats))
    for pmid in sorted(test_files):
        paths = {el: test_files[pmid].get(el) for el in ELEMENTS}
        records.append(_load_doc(root, pmid, paths, "test", stats))

    return records, summarize(records, stats)


def summarize(records: Iterable[dict], base_stats: Dict[str, int]) -> Dict:
    out: Dict = {"alignment": dict(base_stats), "splits": {}}
    for sp in ("train", "dev", "test"):
        rs = [r for r in records if r["split"] == sp]
        n = len(rs)
        d: Dict = {"docs": n}
        for el in ELEMENTS:
            n_spans = sum(len(r["spans"][el]) for r in rs)
            n_missing = sum(el in r["missing"] for r in rs)
            n_empty_annotated = sum((not r["spans"][el]) and el not in r["missing"] for r in rs)
            d[el] = {
                "spans": n_spans,
                "docs_with_no_spans": sum(not r["spans"][el] for r in rs),
                "annotation_file_missing": n_missing,
                "annotated_but_empty": n_empty_annotated,
                "empty_rate": (sum(not r["spans"][el] for r in rs) / n) if n else 0.0,
            }
        d["mean_words"] = (sum(len(r["text"].split()) for r in rs) / n) if n else 0.0
        out["splits"][sp] = d
    return out


_SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def chunk_record(rec: dict, max_chars: int = 600) -> Tuple[List[dict], int]:
    """Split an abstract into sentence-packed chunks of <= max_chars (a single longer
    sentence becomes its own chunk). Gold spans are assigned by character offsets; spans
    that cross a chunk boundary are dropped and counted. Returns (chunks, n_dropped)."""
    text = rec["text"]
    shift = rec.get("text_offset", 0)
    bounds: List[Tuple[int, int]] = []
    start = 0
    for m in _SENT.finditer(text):
        if m.start() > start:
            bounds.append((start, m.start()))
        start = m.end()
    if start < len(text):
        bounds.append((start, len(text)))

    groups: List[Tuple[int, int]] = []
    cur: Optional[Tuple[int, int]] = None
    for s, e in bounds:
        if cur is None:
            cur = (s, e)
        elif e - cur[0] <= max_chars:
            cur = (cur[0], e)
        else:
            groups.append(cur)
            cur = (s, e)
    if cur is not None:
        groups.append(cur)

    chunks: List[dict] = []
    assigned = {el: 0 for el in ELEMENTS}
    total = {el: len(rec["span_offsets"][el]) for el in ELEMENTS}
    for ci, (cs, ce) in enumerate(groups):
        spans = {el: [] for el in ELEMENTS}
        for el in ELEMENTS:
            for (s, e), sp in zip(rec["span_offsets"][el], rec["spans"][el]):
                s2, e2 = s - shift, e - shift
                if s2 >= cs and e2 <= ce:
                    spans[el].append(sp)
                    assigned[el] += 1
        chunks.append({"pmid": rec["pmid"], "chunk": ci, "split": rec["split"], "text": text[cs:ce],
                       "spans": spans, "missing": rec["missing"]})
    dropped = sum(total[el] - assigned[el] for el in ELEMENTS)
    return chunks, dropped


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
