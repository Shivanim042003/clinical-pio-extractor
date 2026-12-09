"""Command-line demo: send one abstract to the local /extract endpoint and print the PIO spans.

Usage (API and llama-server already running):
    python scripts/demo.py                      # built-in invented sample abstract
    python scripts/demo.py --file abstract.txt
    python scripts/demo.py --text "Adults with ..."

Research demo, not a medical device or a clinical decision tool.
"""
import argparse
import re
import sys
import time

import requests

# An invented abstract (not from a real paper), for trying the demo without any data files.
SAMPLE = (
    "In this randomized, double-blind trial, 240 adults aged 40 to 70 years with type 2 diabetes and "
    "inadequate glycaemic control on metformin were assigned to receive once-daily drug X 10 mg or "
    "matching placebo for 24 weeks. The primary outcome was the change in HbA1c from baseline to week 24. "
    "Secondary outcomes included fasting plasma glucose, body weight and the incidence of hypoglycaemia. "
    "Drug X lowered HbA1c by 0.8 percentage points more than placebo."
)


def locate(text, span):
    """Character range of a span in the original text (whitespace-insensitive), or None."""
    words = span.split()
    if not words:
        return None
    m = re.search(r"\s+".join(re.escape(w) for w in words), text)
    return (m.start(), m.end()) if m else None


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")      # Windows consoles can choke on some characters
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--text", help="abstract text")
    ap.add_argument("--file", help="UTF-8 text file containing one abstract")
    a = ap.parse_args()
    if a.file:
        text = open(a.file, encoding="utf-8").read()
    else:
        text = a.text or SAMPLE
    text = text.strip()

    print("Abstract (%d words):\n%s\n" % (len(text.split()), text))
    t0 = time.time()
    r = requests.post(a.url + "/extract", json={"text": text}, timeout=900)
    r.raise_for_status()
    body, dt = r.json(), time.time() - t0

    if not body["valid"]:
        print("The model output was not valid JSON for the schema. Raw output:\n" + (body.get("raw") or ""))
    else:
        for el in ("population", "intervention", "outcome"):
            spans = body[el]
            print("%s (%d)" % (el.capitalize(), len(spans)))
            for s in spans:
                pos = locate(text, s)
                where = "chars %d-%d" % pos if pos else "NOT found verbatim in the text"
                print("  - %s   [%s]" % (s, where))
        if body["ungrounded"]:
            print("\nWarning: %d span(s) are not verbatim in the input." % len(body["ungrounded"]))
    print("\nDone in %.1f s. Research demo, not a medical device." % dt)


if __name__ == "__main__":
    main()