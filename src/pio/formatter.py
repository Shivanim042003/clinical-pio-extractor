"""Prompt building and strict JSON formatting/parsing for PIO extraction.

Schema: exactly three keys (population, intervention, outcome), each a list of
strings. Every span is expected to be copied verbatim from the input text.
EBM-NLP has no Comparator label, so there is no comparator field.
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Sequence, Tuple

ELEMENTS: Tuple[str, ...] = ("population", "intervention", "outcome")

PROMPT_TEMPLATE = (
    "Extract the PIO elements from the clinical trial text below.\n"
    "Return only a JSON object with exactly these keys: population, intervention, outcome.\n"
    "Each value is a list of text spans copied verbatim from the text. "
    "Use an empty list if an element is not present.\n\n"
    "Text:\n{text}\n\nJSON:"
)

_WS = re.compile(r"\s+")


def collapse_ws(s: str) -> str:
    """Collapse runs of whitespace to a single space and strip."""
    return _WS.sub(" ", s).strip()


def build_prompt(text: str) -> str:
    return PROMPT_TEMPLATE.format(text=text.strip())


def is_grounded(span: str, text: str) -> bool:
    """A span is grounded if it appears in the text (whitespace-collapsed)."""
    s = collapse_ws(span)
    return bool(s) and s in collapse_ws(text)


def spans_to_target(
    spans: Dict[str, Sequence[str]], text: str
) -> Tuple[Dict[str, List[str]], int]:
    """Build the training target from gold spans.

    Drops gold spans that are empty or do not appear verbatim in ``text``
    (whitespace-collapsed), and removes exact duplicates while keeping order.
    Returns (target dict, number of dropped spans) so callers can report how
    many gold spans failed the verbatim check.
    """
    out: Dict[str, List[str]] = {}
    dropped = 0
    for el in ELEMENTS:
        kept: List[str] = []
        for sp in spans.get(el, []):
            sp = collapse_ws(sp)
            if not sp or not is_grounded(sp, text):
                dropped += 1
                continue
            if sp not in kept:
                kept.append(sp)
        out[el] = kept
    return out, dropped


def target_to_json(target: Dict[str, Sequence[str]]) -> str:
    """Serialize with a fixed key order and no extra whitespace variance."""
    return json.dumps({el: list(target.get(el, [])) for el in ELEMENTS}, ensure_ascii=False)


def _extract_json_object(raw: str) -> Optional[str]:
    """Return the first top-level {...} block, tolerating code fences/prose."""
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE)
    start = raw.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(raw)):
        ch = raw[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return raw[start : i + 1]
    return None


def parse_prediction(raw: str) -> Optional[Dict[str, List[str]]]:
    """Strictly parse a model output.

    Returns a dict with exactly the three keys, each a list of non-empty
    strings, or None if the output is not valid under the schema. Extra keys,
    missing keys, non-list values, or non-string items are all invalid.
    """
    if not isinstance(raw, str):
        return None
    block = _extract_json_object(raw)
    if block is None:
        return None
    try:
        obj = json.loads(block)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(obj, dict) or set(obj.keys()) != set(ELEMENTS):
        return None
    out: Dict[str, List[str]] = {}
    for el in ELEMENTS:
        v = obj[el]
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            return None
        out[el] = [collapse_ws(x) for x in v if collapse_ws(x)]
    return out


def salvage_prediction(raw: str) -> Optional[Dict[str, List[str]]]:
    """DIAGNOSTIC ONLY. Recover strings from an output that fails strict parsing.

    Typical cases: a repetition loop that never closes the JSON, or a cut-off at the token
    limit. For each element key found, take every complete quoted string up to the next
    element key (or the end), unescape it, and drop repeats. A final string that was cut
    off mid-way has no closing quote and is ignored. Returns None if no element key is found.
    A valid strict parse is returned unchanged. Never use this to report validity; report it
    as a separate, clearly labelled number."""
    strict = parse_prediction(raw)
    if strict is not None:
        return strict
    if not isinstance(raw, str):
        return None
    keys = "|".join(ELEMENTS)
    out: Dict[str, List[str]] = {}
    found = False
    for el in ELEMENTS:
        m = re.search(r'"%s"\s*:\s*\[(.*?)(?=\s*"(?:%s)"\s*:|\Z)' % (el, keys), raw, re.S)
        spans: List[str] = []
        if m:
            found = True
            for s in re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(1)):
                try:
                    s = json.loads('"%s"' % s)
                except (json.JSONDecodeError, ValueError):
                    pass
                s = collapse_ws(s)
                if s and s not in spans:
                    spans.append(s)
        out[el] = spans
    return out if found else None
