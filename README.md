# PIO Extractor

A small, cheap biomedical extractor: a quantized 3B model that pulls **Population, Intervention and Outcome (PIO)** spans from clinical trial abstracts as strict JSON. Pipeline: QLoRA SFT, then GRPO with verifiable rewards, then quantization and serving. All training is parameter-efficient (LoRA), not full fine-tuning.

> **Research demo only. Not medical advice and not for clinical decisions.** It uses public literature text, never patient records.

## Status

Phase 0 and Phase 1 are done (see `docs/RUNLOG.md` for every run). SFT, GRPO, quantization and serving are not started.

| Done | Not done |
|---|---|
| EBM-NLP loader, official-split handling, deterministic dev split | Baselines (zero/few-shot, larger prompted model) |
| Prompt, strict JSON formatter and parser | GRPO smoke test on the target Colab GPU |
| Strict and partial F1, validity, grounding, bootstrap | SFT, GRPO, quantization, API, demo |
| Reward function | Reward threshold tuning on dev |
| Zero-shot and few-shot baselines on dev, GRPO smoke test, 3B go decision | Baseline with a larger prompted model (optional, needs an API key) |
| Salvage diagnostic and `scripts/score_outputs.py` | |
| 42 tests (pytest) | |

## Quick start

```bash
pip install -r requirements.txt
# get ebm_nlp_2_00.tar.gz from https://github.com/bepnye/EBM-NLP and extract it
python scripts/prepare_data.py --root /path/to/ebm_nlp_2_00 --out data/processed --chunk-max-chars 600
PIO_EBM_ROOT=/path/to/ebm_nlp_2_00 python -m pytest -q   # PIO_EBM_ROOT enables the real-data test
```

`data/processed/` is git-ignored on purpose: the dataset license is listed as "unknown", so do not republish the data. Publish adapters and models only, and link the dataset.

## Decisions

| Item | Decision |
|---|---|
| Task | **PIO** (EBM-NLP has no Comparator label, so there is no C field) |
| Dataset version | `starting_spans`, aggregated labels. Compare only against published numbers from the same version. |
| Splits | Official expert-labeled test set (191 abstracts) is **test**. **Dev** is 10% of the crowd-labeled training partition, chosen by SHA-1 of the PMID (deterministic, no seed). The test set must stay untouched until final runs. |
| Prompt units | Whole abstract (about 232 words on average) or sentence-packed chunks (`--chunk-max-chars`) to keep GRPO rollouts short. |

## Scoring saved outputs

```bash
python scripts/score_outputs.py --outputs results/fewshot_dev.jsonl             # raw, strict validity
python scripts/score_outputs.py --outputs results/fewshot_dev.jsonl --salvage   # DIAGNOSTIC ONLY
```

`--salvage` recovers strings from outputs that loop or get cut off, so it shows what a decoding guard would buy. It is never a model result: validity is always the strict parse, and the salvaged number must be reported as its own labelled row. Scoring the test split needs `--allow-test`.

## Metric definitions (choices, not published standards)

- **Strict:** normalized exact match (casefold, whitespace collapsed, surrounding punctuation stripped), one-to-one.
- **Partial:** one-to-one greedy match on token-F1 >= 0.5. A matched pair is one true positive (count-based, no fractional credit). The 0.5 threshold is my choice.
- **Set semantics:** gold and predicted spans are deduplicated on the normalized form before scoring (see data notes).
- **Micro F1** sums true positives, predictions and gold spans over abstracts; the overall number also sums over elements.
- **JSON validity** is reported raw. **Grounding rate** is the share of predicted spans found in the input text.
- **Bootstrap** resamples abstracts, not spans. `paired_bootstrap` resamples the same abstracts for both systems.

## Reward (`src/pio/reward.py`)

Invalid JSON gives 0. Otherwise: mean per-element partial F1 (both empty counts as 1.0), scaled by grounding rate, halved if predictions exceed 2x the gold span count, and capped at 0.2 if overall recall is below 0.5 (or scaled by recall with `soft_floor=True`).

**All thresholds are untuned defaults.** Check the reward distribution on dev samples, tune on dev only, and freeze before touching test. A hard recall cap can starve GRPO of signal early in training, so compare it with the soft floor.

## Pre-registered rule

If SFT+GRPO does not beat SFT on **partial micro-F1** on the **expert test set**, using a paired bootstrap over abstracts with a 95% interval excluding zero, report a negative result. Single-seed GRPO intervals reflect test sampling only, not training variance.

## Known limits

- Scores are not validated against published baselines. Reproduce a baseline under the same definitions before comparing, and treat the EMNLP paper's strict F1 (about 49-50 on `starting_spans`) as a reference to verify, not a target.
- Set-semantics scoring makes numbers incomparable with token-level or position-aware published metrics.
- `starting_spans` labels are long, noisy crowd spans for training (the test labels are expert-made), so expect modest absolute scores.
- The reward can still be gamed in ways the tests do not cover. Read sampled completions every ~50 GRPO steps.
- A larger prompted model, if used, is for baseline rows only. Record its terms in `docs/LICENSES.md`.

See `docs/DATA_NOTES.md` for measured properties of the data and `docs/LICENSES.md` for license notes.
