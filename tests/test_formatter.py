import json

from pio.formatter import (ELEMENTS, build_prompt, is_grounded, parse_prediction,
                           spans_to_target, target_to_json)

TEXT = "Adults with type 2 diabetes received metformin or placebo. HbA1c fell at 12 weeks."


def test_prompt_contains_text_and_keys():
    p = build_prompt(TEXT)
    assert TEXT in p
    for el in ELEMENTS:
        assert el in p
    assert "comparator" not in p.lower()


def test_target_drops_ungrounded_and_empty_and_duplicates():
    spans = {"population": ["Adults with type 2 diabetes", "kids with asthma", "  "],
             "intervention": ["metformin", "metformin"],
             "outcome": ["HbA1c fell"]}
    target, dropped = spans_to_target(spans, TEXT)
    assert target["population"] == ["Adults with type 2 diabetes"]
    assert target["intervention"] == ["metformin"]
    assert target["outcome"] == ["HbA1c fell"]
    assert dropped == 2  # "kids with asthma" and the blank span


def test_grounding_ignores_whitespace_differences():
    assert is_grounded("type 2   diabetes", TEXT)
    assert not is_grounded("type 1 diabetes", TEXT)
    assert not is_grounded("", TEXT)


def test_target_json_roundtrip_has_fixed_key_order():
    t = {"outcome": ["x"], "population": ["p"], "intervention": []}
    s = target_to_json(t)
    assert list(json.loads(s).keys()) == list(ELEMENTS)
    assert parse_prediction(s) == {"population": ["p"], "intervention": [], "outcome": ["x"]}


def test_parse_accepts_code_fence_and_prose():
    raw = 'Sure!\n```json\n{"population": ["a"], "intervention": [], "outcome": ["b"]}\n```'
    assert parse_prediction(raw) == {"population": ["a"], "intervention": [], "outcome": ["b"]}


def test_parse_rejects_bad_schemas():
    bad = [
        "",
        "not json",
        '{"population": ["a"], "intervention": []}',                              # missing key
        '{"population": ["a"], "intervention": [], "outcome": [], "comparator": []}',  # extra key
        '{"population": "a", "intervention": [], "outcome": []}',                 # not a list
        '{"population": [1], "intervention": [], "outcome": []}',                 # non-string item
        '[1, 2]',
        '{"population": ["a"], "intervention": [], "outcome": []',                # truncated
    ]
    for b in bad:
        assert parse_prediction(b) is None, b


def test_parse_handles_braces_inside_strings():
    raw = '{"population": ["a } b"], "intervention": [], "outcome": []}'
    assert parse_prediction(raw)["population"] == ["a } b"]


# ---- salvage (diagnostic) ----
from pio.formatter import salvage_prediction


def test_salvage_returns_strict_parse_unchanged_when_valid():
    raw = '{"population": ["a"], "intervention": [], "outcome": ["b"]}'
    assert salvage_prediction(raw) == parse_prediction(raw)


def test_salvage_recovers_from_repetition_loop_and_drops_repeats():
    raw = ('```json\n{"population": ["adults", "adults", "adults"], '
           '"intervention": ["drug A", "drug A", "drug A", "drug A", "drug A"')  # never closed
    got = salvage_prediction(raw)
    assert got == {"population": ["adults"], "intervention": ["drug A"], "outcome": []}


def test_salvage_ignores_a_string_cut_off_mid_way():
    raw = '{"population": ["a"], "intervention": ["x"], "outcome": ["y", "z cut off'
    assert salvage_prediction(raw)["outcome"] == ["y"]


def test_salvage_unescapes_and_returns_none_without_any_key():
    raw = '{"population": ["say \\"hi\\""], "intervention": ["x"]'
    assert salvage_prediction(raw)["population"] == ['say "hi"']
    assert salvage_prediction("no json here") is None
    assert salvage_prediction("") is None
