"""Evaluation: strict and partial span F1, JSON validity, grounding rate, bootstrap.

Definitions (state these in the README; they are choices, not published standards):
  * Strict match: normalized exact string match (casefold, whitespace collapsed,
    surrounding punctuation stripped), matched one-to-one.
  * Partial match: one-to-one greedy matching on whitespace-token F1 >= PARTIAL_THRESHOLD
    (default 0.5). A matched pair counts as one true positive (count-based, no
    fractional credit).
  * Gold and predicted spans are deduplicated (on the normalized form) before scoring.
  * Micro F1 sums TP / predicted / gold counts over abstracts (and over elements for the
    overall number). Elements with no gold and no predictions contribute zero counts.
  * Bootstrap resamples ABSTRACTS (not spans).
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .formatter import ELEMENTS, collapse_ws, is_grounded, parse_prediction, salvage_prediction

PARTIAL_THRESHOLD = 0.5
_PUNCT = re.compile(r"^[\W_]+|[\W_]+$")


def normalize(s: str) -> str:
    return _PUNCT.sub("", collapse_ws(s).casefold())


def dedupe(spans: Sequence[str]) -> List[str]:
    """Order-preserving removal of spans whose normalized form repeats.

    Scoring uses SET semantics on both gold and predictions, matching the target format
    (the formatter dedupes the target). Without this, a model that outputs a perfect
    deduplicated list would lose recall on gold abstracts that repeat the same string."""
    seen, out = set(), []
    for s in spans:
        k = normalize(s)
        if k and k not in seen:
            seen.add(k)
            out.append(collapse_ws(s))
    return out


def token_f1(a: str, b: str) -> float:
    ta, tb = normalize(a).split(), normalize(b).split()
    if not ta or not tb:
        return 0.0
    common = Counter(ta) & Counter(tb)
    n = sum(common.values())
    if n == 0:
        return 0.0
    p, r = n / len(ta), n / len(tb)
    return 2 * p * r / (p + r)


def match_count(pred: Sequence[str], gold: Sequence[str], mode: str,
                threshold: float = PARTIAL_THRESHOLD) -> int:
    """One-to-one matches between predicted and gold spans."""
    if mode == "strict":
        remaining = Counter(normalize(g) for g in gold if normalize(g))
        tp = 0
        for p in pred:
            k = normalize(p)
            if k and remaining[k] > 0:
                remaining[k] -= 1
                tp += 1
        return tp
    if mode != "partial":
        raise ValueError("mode must be 'strict' or 'partial'")
    pairs: List[Tuple[float, int, int]] = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gold):
            f = token_f1(p, g)
            if f >= threshold:
                pairs.append((f, i, j))
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    used_p, used_g, tp = set(), set(), 0
    for _, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            tp += 1
    return tp


def prf(tp: int, n_pred: int, n_gold: int) -> Tuple[float, float, float]:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def doc_element_f1(pred: Sequence[str], gold: Sequence[str], mode: str = "partial",
                   threshold: float = PARTIAL_THRESHOLD) -> float:
    """Per-abstract, per-element F1. Both empty -> 1.0; exactly one empty -> 0.0."""
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    tp = match_count(pred, gold, mode, threshold)
    return prf(tp, len(pred), len(gold))[2]


@dataclass
class DocScore:
    valid: bool
    # counts[mode][element] = (tp, n_pred, n_gold)
    counts: Dict[str, Dict[str, Tuple[int, int, int]]] = field(default_factory=dict)
    grounded: int = 0
    n_pred_spans: int = 0
    salvaged: bool = False


def score_doc(raw_output: str, text: str, gold: Dict[str, Sequence[str]],
              threshold: float = PARTIAL_THRESHOLD, salvage: bool = False) -> DocScore:
    """Score one model output against gold. Invalid JSON counts as zero predictions, unless
    ``salvage=True`` (DIAGNOSTIC ONLY), which recovers strings from broken output. ``valid``
    always reflects the strict parse, so validity is never inflated by salvaging."""
    pred = parse_prediction(raw_output)
    ds = DocScore(valid=pred is not None)
    if pred is None and salvage:
        pred = salvage_prediction(raw_output)
        ds.salvaged = pred is not None
    use = pred if pred is not None else {el: [] for el in ELEMENTS}
    for mode in ("strict", "partial"):
        ds.counts[mode] = {}
        for el in ELEMENTS:
            g = dedupe(gold.get(el, []))
            p = dedupe(use[el])
            ds.counts[mode][el] = (match_count(p, g, mode, threshold), len(p), len(g))
    for el in ELEMENTS:
        for sp in dedupe(use[el]):
            ds.n_pred_spans += 1
            ds.grounded += int(is_grounded(sp, text))
    return ds


def _agg(scores: Sequence[DocScore], mode: str, elements: Sequence[str]) -> Tuple[float, float, float]:
    tp = sum(d.counts[mode][el][0] for d in scores for el in elements)
    npred = sum(d.counts[mode][el][1] for d in scores for el in elements)
    ngold = sum(d.counts[mode][el][2] for d in scores for el in elements)
    return prf(tp, npred, ngold)


def aggregate(scores: Sequence[DocScore]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    out["n_docs"] = len(scores)
    out["json_validity"] = float(np.mean([d.valid for d in scores])) if scores else 0.0
    out["salvaged_rate"] = float(np.mean([d.salvaged for d in scores])) if scores else 0.0
    npred = sum(d.n_pred_spans for d in scores)
    out["grounding_rate"] = (sum(d.grounded for d in scores) / npred) if npred else 1.0
    for mode in ("strict", "partial"):
        for el in ELEMENTS:
            p, r, f = _agg(scores, mode, [el])
            out[f"{mode}_{el}_p"], out[f"{mode}_{el}_r"], out[f"{mode}_{el}_f1"] = p, r, f
        p, r, f = _agg(scores, mode, ELEMENTS)
        out[f"{mode}_micro_p"], out[f"{mode}_micro_r"], out[f"{mode}_micro_f1"] = p, r, f
    return out


def _doc_metric(d: DocScore, mode: str) -> Tuple[int, int, int]:
    tp = sum(d.counts[mode][el][0] for el in ELEMENTS)
    npred = sum(d.counts[mode][el][1] for el in ELEMENTS)
    ngold = sum(d.counts[mode][el][2] for el in ELEMENTS)
    return tp, npred, ngold


def _micro_f1_from(arr: np.ndarray) -> float:
    tp, npred, ngold = arr.sum(axis=0)
    return prf(int(tp), int(npred), int(ngold))[2]


def bootstrap_ci(scores: Sequence[DocScore], mode: str = "partial", n_boot: int = 2000,
                 seed: int = 0, alpha: float = 0.05) -> Tuple[float, float, float]:
    """Micro-F1 with a bootstrap interval, resampling abstracts."""
    arr = np.array([_doc_metric(d, mode) for d in scores], dtype=np.int64)
    rng = np.random.default_rng(seed)
    n = len(arr)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        stats[b] = _micro_f1_from(arr[rng.integers(0, n, n)])
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return _micro_f1_from(arr), float(lo), float(hi)


def paired_bootstrap(scores_a: Sequence[DocScore], scores_b: Sequence[DocScore],
                     mode: str = "partial", n_boot: int = 2000, seed: int = 0,
                     alpha: float = 0.05) -> Dict[str, float]:
    """Gain of A over B in micro-F1, resampling the SAME abstracts for both systems."""
    if len(scores_a) != len(scores_b):
        raise ValueError("score lists must be aligned over the same abstracts")
    a = np.array([_doc_metric(d, mode) for d in scores_a], dtype=np.int64)
    b = np.array([_doc_metric(d, mode) for d in scores_b], dtype=np.int64)
    rng = np.random.default_rng(seed)
    n = len(a)
    gains = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        gains[i] = _micro_f1_from(a[idx]) - _micro_f1_from(b[idx])
    lo, hi = np.quantile(gains, [alpha / 2, 1 - alpha / 2])
    return {
        "gain": _micro_f1_from(a) - _micro_f1_from(b),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "significant": bool(lo > 0 or hi < 0),
    }


def evaluate(outputs: Sequence[str], texts: Sequence[str],
             golds: Sequence[Dict[str, Sequence[str]]],
             threshold: float = PARTIAL_THRESHOLD, n_boot: int = 2000, seed: int = 0,
             salvage: bool = False) -> Dict[str, float]:
    if not (len(outputs) == len(texts) == len(golds)):
        raise ValueError("outputs, texts and golds must be the same length")
    scores = [score_doc(o, t, g, threshold, salvage) for o, t, g in zip(outputs, texts, golds)]
    res = aggregate(scores)
    for mode in ("strict", "partial"):
        f, lo, hi = bootstrap_ci(scores, mode, n_boot, seed)
        res[f"{mode}_micro_f1_ci_low"], res[f"{mode}_micro_f1_ci_high"] = lo, hi
    return res
