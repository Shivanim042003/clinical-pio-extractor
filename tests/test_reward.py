import json

import pytest

from pio.reward import RewardConfig, reward, reward_breakdown

TEXT = "Adults with type 2 diabetes received metformin or placebo. HbA1c fell at 12 weeks."
GOLD = {"population": ["Adults with type 2 diabetes"], "intervention": ["metformin"], "outcome": ["HbA1c fell"]}


def out(p, i, o):
    return json.dumps({"population": p, "intervention": i, "outcome": o})


def test_perfect_gets_one():
    assert reward(out(["Adults with type 2 diabetes"], ["metformin"], ["HbA1c fell"]), TEXT, GOLD) == 1.0


def test_invalid_json_gets_zero():
    assert reward("not json", TEXT, GOLD) == 0.0
    assert reward('{"population": []}', TEXT, GOLD) == 0.0


def test_empty_output_is_not_rewarded_when_gold_exists():
    r = reward_breakdown(out([], [], []), TEXT, GOLD)
    assert r["reward"] == 0.0 and r["recall"] == 0.0


def test_one_of_three_correct_is_capped_by_recall_floor():
    # Regression: recall 1/3 must fall below the 0.5 floor.
    o = out(["Adults with type 2 diabetes"], [], [])
    r = reward_breakdown(o, TEXT, GOLD)
    assert r["recall"] == pytest.approx(1 / 3)
    assert r["capped"] == 1.0
    assert r["reward"] <= RewardConfig().low_recall_cap


def test_two_of_three_correct_is_not_capped():
    o = out(["Adults with type 2 diabetes"], ["metformin"], [])
    r = reward_breakdown(o, TEXT, GOLD)
    assert r["capped"] == 0.0
    assert 0.0 < r["reward"] < 1.0


def test_hallucinated_span_lowers_reward_via_grounding():
    clean = reward(out(["Adults with type 2 diabetes"], ["metformin"], ["HbA1c fell"]), TEXT, GOLD)
    dirty = reward(out(["Adults with type 2 diabetes", "made up cohort"], ["metformin"], ["HbA1c fell"]), TEXT, GOLD)
    assert dirty < clean


def test_over_extraction_is_penalized():
    spam = ["metformin", "placebo", "diabetes", "weeks", "HbA1c", "Adults", "fell"]
    o = out(["Adults with type 2 diabetes"], spam, ["HbA1c fell"])
    r = reward_breakdown(o, TEXT, GOLD)
    assert r["over"] == 1.0
    assert r["reward"] <= 0.5


def test_dumping_whole_text_does_not_score():
    o = out([TEXT], [TEXT], [TEXT])
    assert reward(o, TEXT, GOLD) < 0.3


def test_both_empty_gold_and_empty_prediction_scores_one():
    assert reward(out([], [], []), TEXT, {"population": [], "intervention": [], "outcome": []}) == 1.0


def test_soft_floor_scales_instead_of_capping():
    o = out(["Adults with type 2 diabetes"], [], [])
    hard = reward(o, TEXT, GOLD, RewardConfig(soft_floor=False))
    soft = reward(o, TEXT, GOLD, RewardConfig(soft_floor=True))
    assert hard != soft and 0.0 <= soft <= 1.0


def test_reward_always_in_unit_interval():
    cases = [out([], [], []), out([TEXT] * 5, [TEXT] * 5, [TEXT] * 5), "x",
             out(["Adults with type 2 diabetes"], ["metformin"], ["HbA1c fell"])]
    for c in cases:
        assert 0.0 <= reward(c, TEXT, GOLD) <= 1.0


def test_duplicate_gold_spans_do_not_lower_reward_of_deduplicated_output():
    from pio.formatter import spans_to_target, target_to_json
    gold = {"population": ["patients", "patients", "Adults"], "intervention": ["drug A"], "outcome": ["Pain fell"]}
    text = "Adults and patients took drug A. Pain fell in patients."
    target, _ = spans_to_target(gold, text)
    assert reward(target_to_json(target), text, gold) == 1.0
