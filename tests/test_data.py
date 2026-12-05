import os
from pathlib import Path

import pytest

from pio.data import (ANN_DIR, align_tokens, chunk_record, is_dev, load_ebm_nlp)
from pio.formatter import ELEMENTS, is_grounded


def test_align_tokens_maps_to_exact_offsets_and_flags_failures():
    text = "Adults (n=40) received metformin."
    toks = ["Adults", "(", "n=40", ")", "received", "metformin", "."]
    offs, failed = align_tokens(text, toks)
    assert failed == 0
    assert text[offs[0][0]:offs[5][1]] == "Adults (n=40) received metformin"
    offs, failed = align_tokens(text, ["Adults", "NOTINTEXT", "received"])
    assert failed == 1 and offs[1] is None and offs[2] is not None


def test_dev_split_is_deterministic_and_roughly_ten_percent():
    ids = [str(i) for i in range(5000, 6000)]
    flags = [is_dev(i) for i in ids]
    assert flags == [is_dev(i) for i in ids]
    assert 0.06 < sum(flags) / len(flags) < 0.14


def _make_dataset(root: Path):
    docs = root / "documents"
    docs.mkdir(parents=True)
    base = root / ANN_DIR
    texts = {
        "100": "Adults with asthma took drug A. Pain fell.",
        "200": "Children took drug B for fever. Fever resolved.",
        "300": "Elderly took drug C. Mortality fell.",
    }
    toks = {k: v.replace(".", " .").split() for k, v in texts.items()}
    for k in texts:
        (docs / f"{k}.txt").write_text(texts[k] + "\n")
        (docs / f"{k}.tokens").write_text("\n".join(toks[k]) + "\n")

    def put(sub, el, pmid, labels):
        d = base / el / sub
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{pmid}.AGGREGATED.ann").write_text("\n".join(map(str, labels)) + "\n")

    n = {k: len(t) for k, t in toks.items()}
    # doc 100 (train): population = tokens 0-2 ("Adults with asthma"), intervention "drug A", outcome "Pain fell"
    put("train", "participants", "100", [1, 1, 1] + [0] * (n["100"] - 3))
    put("train", "interventions", "100", [0, 0, 0, 0, 1, 1] + [0] * (n["100"] - 6))
    put("train", "outcomes", "100", [0] * 7 + [1, 1] + [0] * (n["100"] - 9))
    # doc 200 (train): only population annotated; others have NO file (missing)
    put("train", "participants", "200", [1] + [0] * (n["200"] - 1))
    # doc 300 (test/gold): outcomes annotated but empty
    put("test/gold", "participants", "300", [1] + [0] * (n["300"] - 1))
    put("test/gold", "outcomes", "300", [0] * n["300"])


def test_loader_on_synthetic_dataset(tmp_path):
    _make_dataset(tmp_path)
    recs, stats = load_ebm_nlp(tmp_path, dev_pct=0)
    by = {r["pmid"]: r for r in recs}
    assert by["300"]["split"] == "test" and by["100"]["split"] == "train"
    assert by["100"]["spans"]["population"] == ["Adults with asthma"]
    assert by["100"]["spans"]["intervention"] == ["drug A"]
    assert by["100"]["spans"]["outcome"] == ["Pain fell"]
    assert set(by["200"]["missing"]) == {"intervention", "outcome"}
    assert "outcome" not in by["300"]["missing"]  # annotated but empty
    assert by["300"]["spans"]["outcome"] == []
    for r in recs:
        for el in ELEMENTS:
            for sp in r["spans"][el]:
                assert is_grounded(sp, r["text"])
    s = stats["splits"]["train"]
    assert s["docs"] == 2 and s["intervention"]["annotation_file_missing"] == 1
    assert stats["splits"]["test"]["outcome"]["annotated_but_empty"] == 1
    assert stats["alignment"]["tokens_unaligned"] == 0


def test_loader_rejects_train_test_overlap(tmp_path):
    _make_dataset(tmp_path)
    base = tmp_path / ANN_DIR / "participants"
    (base / "test" / "gold" / "100.AGGREGATED.ann").write_text("1\n")
    with pytest.raises(ValueError):
        load_ebm_nlp(tmp_path)


def test_chunking_assigns_spans_by_offset_and_counts_drops():
    text = "Adults with asthma took drug A. Pain fell in week two."
    rec = {"pmid": "1", "split": "train", "text": text, "text_offset": 0, "missing": [],
           "spans": {"population": ["Adults with asthma"], "intervention": ["drug A. Pain"], "outcome": ["Pain fell"]},
           "span_offsets": {"population": [[0, 18]], "intervention": [[24, 36]], "outcome": [[32, 41]]}}
    chunks, dropped = chunk_record(rec, max_chars=35)
    assert len(chunks) == 2
    assert chunks[0]["spans"]["population"] == ["Adults with asthma"]
    assert chunks[1]["spans"]["outcome"] == ["Pain fell"]
    assert dropped == 1  # the intervention span crosses the chunk boundary


REAL = os.environ.get("PIO_EBM_ROOT")


@pytest.mark.skipif(not REAL or not Path(REAL).is_dir(), reason="set PIO_EBM_ROOT to the extracted ebm_nlp_2_00 dir")
def test_real_ebm_nlp_invariants():
    recs, stats = load_ebm_nlp(REAL)
    test = [r for r in recs if r["split"] == "test"]
    assert len(test) == 191
    assert not ({r["pmid"] for r in test} & {r["pmid"] for r in recs if r["split"] != "test"})
    assert stats["alignment"]["tokens_unaligned"] / stats["alignment"]["tokens_total"] < 0.01
    for r in recs[:200]:
        for el in ELEMENTS:
            for sp in r["spans"][el]:
                assert is_grounded(sp, r["text"])
