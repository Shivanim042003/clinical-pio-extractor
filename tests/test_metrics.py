import json

import pytest

from pio.metrics import (aggregate, bootstrap_ci, doc_element_f1, evaluate, match_count,
                         paired_bootstrap, score_doc, token_f1)

TEXT = "Adults with type 2 diabetes received metformin or placebo. HbA1c fell at 12 weeks."
GOLD = {"population": ["Adults with type 2 diabetes"], "intervention": ["metformin"], "outcome": ["HbA1c fell"]}


def out(p, i, o):
    return json.dumps({"population": p, "intervention": i, "outcome": o})


def test_strict_is_normalized_exact():
    assert match_count(["Metformin."], ["metformin"], "strict") == 1
    assert match_count(["metformin 500 mg"], ["metformin"], "strict") == 0


def test_partial_threshold_and_one_to_one():
    assert token_f1("type 2 diabetes", "adults with type 2 diabetes") == pytest.approx(2 * 1.0 * 0.6 / 1.6)
    assert match_count(["type 2 diabetes"], ["adults with type 2 diabetes"], "partial") == 1
    assert match_count(["diabetes"], ["adults with type 2 diabetes"], "partial") == 0  # F1 0.4 < 0.5
    # two predictions cannot both match one gold span
    assert match_count(["metformin", "metformin"], ["metformin"], "partial") == 1


def test_doc_element_f1_empty_conventions():
    assert doc_element_f1([], []) == 1.0
    assert doc_element_f1(["a"], []) == 0.0
    assert doc_element_f1([], ["a"]) == 0.0


def test_perfect_output_scores_one():
    s = score_doc(out(*GOLD.values()), TEXT, GOLD)
    a = aggregate([s])
    assert a["json_validity"] == 1.0 and a["grounding_rate"] == 1.0
    assert a["strict_micro_f1"] == 1.0 and a["partial_micro_f1"] == 1.0


def test_invalid_json_counts_as_zero_predictions():
    a = aggregate([score_doc("garbage", TEXT, GOLD)])
    assert a["json_validity"] == 0.0
    assert a["partial_micro_f1"] == 0.0
    assert a["partial_micro_r"] == 0.0


def test_grounding_rate_flags_hallucinated_spans():
    o = out(["Adults with type 2 diabetes", "invented population"], [], [])
    a = aggregate([score_doc(o, TEXT, GOLD)])
    assert a["grounding_rate"] == pytest.approx(0.5)


def test_micro_vs_per_element_counts():
    o = out(["Adults with type 2 diabetes"], ["wrong"], [])
    a = aggregate([score_doc(o, TEXT, GOLD)])
    assert a["strict_population_f1"] == 1.0
    assert a["strict_intervention_f1"] == 0.0
    # tp=1, pred=2, gold=3
    assert a["strict_micro_p"] == pytest.approx(0.5)
    assert a["strict_micro_r"] == pytest.approx(1 / 3)


def test_bootstrap_resamples_abstracts_and_is_reproducible():
    good = score_doc(out(*GOLD.values()), TEXT, GOLD)
    bad = score_doc(out([], [], []), TEXT, GOLD)
    scores = [good] * 10 + [bad] * 10
    f, lo, hi = bootstrap_ci(scores, "partial", n_boot=300, seed=1)
    assert lo < f < hi
    assert bootstrap_ci(scores, "partial", n_boot=300, seed=1) == (f, lo, hi)


def test_paired_bootstrap_detects_clear_gain_and_null():
    good = score_doc(out(*GOLD.values()), TEXT, GOLD)
    bad = score_doc(out([], [], []), TEXT, GOLD)
    res = paired_bootstrap([good] * 20, [bad] * 20, n_boot=300)
    assert res["gain"] == 1.0 and res["significant"]
    same = paired_bootstrap([good, bad] * 10, [good, bad] * 10, n_boot=300)
    assert same["gain"] == 0.0 and not same["significant"]


def test_paired_bootstrap_requires_alignment():
    s = score_doc("x", TEXT, GOLD)
    with pytest.raises(ValueError):
        paired_bootstrap([s], [s, s])


def test_evaluate_end_to_end_has_cis():
    o = out(*GOLD.values())
    r = evaluate([o, "bad"], [TEXT, TEXT], [GOLD, GOLD], n_boot=100)
    assert r["json_validity"] == 0.5
    assert "partial_micro_f1_ci_low" in r and "strict_micro_f1_ci_high" in r


def test_duplicate_gold_spans_do_not_cap_a_perfect_deduplicated_output():
    # Regression: gold repeating a string must not make the deduplicated target lose recall.
    from pio.formatter import spans_to_target, target_to_json
    gold = {"population": ["patients", "patients", "Adults"], "intervention": ["drug A"], "outcome": ["Pain fell"]}
    text = "Adults and patients took drug A. Pain fell in patients."
    target, _ = spans_to_target(gold, text)
    a = aggregate([score_doc(target_to_json(target), text, gold)])
    assert a["strict_micro_f1"] == 1.0 and a["partial_micro_f1"] == 1.0
    assert a["strict_micro_r"] == 1.0


def test_salvage_changes_scores_but_never_the_strict_validity():
    broken = ('{"population": ["Adults with type 2 diabetes", "Adults with type 2 diabetes", '
              '"Adults with type 2 diabetes", "intervention": ["metformin", "metformin"')
    raw = score_doc(broken, TEXT, GOLD)
    salv = score_doc(broken, TEXT, GOLD, salvage=True)
    assert raw.valid is False and salv.valid is False      # validity stays strict
    assert salv.salvaged is True and raw.salvaged is False
    assert aggregate([raw])["partial_micro_f1"] == 0.0
    assert aggregate([salv])["partial_micro_f1"] > 0.0
    r = evaluate([broken], [TEXT], [GOLD], n_boot=50, salvage=True)
    assert r["json_validity"] == 0.0 and r["salvaged_rate"] == 1.0
