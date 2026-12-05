"""Verifiable reward for GRPO. Pure Python, no model calls.

score in [0, 1]:
  * invalid JSON / wrong schema            -> 0
  * mean per-element partial F1            -> base score (both empty -> 1.0)
  * scaled by grounding rate               -> hallucinated spans cut the score
  * more than over_factor x gold spans     -> multiplied by over_penalty (default 0.5)
  * overall recall < recall_floor          -> score capped at low_recall_cap

ALL THRESHOLDS ARE UNTUNED DEFAULTS. Tune them on the dev split only, check the reward
distribution on dev samples first, and freeze them before touching the test set.
A hard cap can starve GRPO of signal early in training; set ``soft_floor=True`` to scale
the score by recall/recall_floor instead of capping it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

from .formatter import ELEMENTS, collapse_ws, is_grounded, parse_prediction
from .metrics import PARTIAL_THRESHOLD, dedupe, doc_element_f1, match_count


@dataclass(frozen=True)
class RewardConfig:
    partial_threshold: float = PARTIAL_THRESHOLD
    over_factor: float = 2.0
    over_penalty: float = 0.5
    recall_floor: float = 0.5
    low_recall_cap: float = 0.2
    soft_floor: bool = False


def reward_breakdown(raw_output: str, text: str, gold: Dict[str, Sequence[str]],
                     cfg: RewardConfig = RewardConfig()) -> Dict[str, float]:
    pred = parse_prediction(raw_output)
    if pred is None:
        return {"reward": 0.0, "valid": 0.0, "f1": 0.0, "grounding": 0.0, "recall": 0.0,
                "over": 0.0, "capped": 0.0}
    g = {el: dedupe(gold.get(el, [])) for el in ELEMENTS}
    pred = {el: dedupe(pred[el]) for el in ELEMENTS}

    f1 = sum(doc_element_f1(pred[el], g[el], "partial", cfg.partial_threshold)
             for el in ELEMENTS) / len(ELEMENTS)

    n_pred = sum(len(pred[el]) for el in ELEMENTS)
    n_gold = sum(len(g[el]) for el in ELEMENTS)
    grounded = sum(is_grounded(s, text) for el in ELEMENTS for s in pred[el])
    grounding = grounded / n_pred if n_pred else 1.0

    tp = sum(match_count(pred[el], g[el], "partial", cfg.partial_threshold) for el in ELEMENTS)
    recall = tp / n_gold if n_gold else 1.0

    score = f1 * grounding
    over = n_pred > cfg.over_factor * max(n_gold, 1)
    if over:
        score *= cfg.over_penalty
    capped = recall < cfg.recall_floor
    if capped:
        if cfg.soft_floor:
            score *= recall / cfg.recall_floor
        else:
            score = min(score, cfg.low_recall_cap)
    score = max(0.0, min(1.0, score))
    return {"reward": score, "valid": 1.0, "f1": f1, "grounding": grounding, "recall": recall,
            "over": float(over), "capped": float(capped)}


def reward(raw_output: str, text: str, gold: Dict[str, Sequence[str]],
           cfg: RewardConfig = RewardConfig()) -> float:
    return reward_breakdown(raw_output, text, gold, cfg)["reward"]
