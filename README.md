# PIO Extractor

A small, cheap biomedical extractor: a quantized 3B model that pulls **Population, Intervention and Outcome (PIO)** spans from clinical trial abstracts as strict JSON. Pipeline: QLoRA SFT, then GRPO with verifiable rewards, then quantization and serving. All training is parameter-efficient (LoRA), not full fine-tuning.

> **Research demo only. Not medical advice and not for clinical decisions.** It uses public literature text, never patient records.

## Status

All phases (0 to 5) are done; see `docs/RUNLOG.md` for every run and the Progress list below.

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

## Results

Summary and discussion: [docs/WRITEUP.md](docs/WRITEUP.md). Demo: `python scripts/demo.py` (see Serving below).

Task: extract Population / Intervention / Outcome spans from clinical-trial abstracts as strict JSON (EBM-NLP, `starting_spans`). All systems use SmolLM3-3B, greedy decoding, and the same scorer. The test set is the 191 expert-annotated abstracts, scored once per final model and never tuned on.

| System (expert test, n=191) | Partial F1 | Strict F1 | JSON valid |
|---|---|---|---|
| Zero-shot | 0.349 [0.327, 0.370] | 0.147 | 0.990 |
| 2-shot | 0.403 [0.372, 0.432] | 0.205 | 0.712 |
| QLoRA SFT, 3 epochs (3 seeds) | 0.668 +/- 0.003 | 0.451 | 0.995 |
| SFT + GRPO (seed 42) | **0.687** [0.667, 0.708] | **0.474** | 0.995 |
| SFT + GRPO (seed 43) | 0.693 [0.675, 0.711] | 0.473 | 1.000 |
| SFT + GRPO (seed 44) | 0.679 [0.660, 0.699] | 0.461 | 1.000 |
| SFT + GRPO, mean of 3 seeds | 0.686 | 0.469 | 0.998 |

Brackets are 95% bootstrap CIs over abstracts. Partial = greedy one-to-one token-F1 >= 0.5 match; strict = normalized exact match; both are micro-F1 with set semantics.

GRPO vs its own starting SFT adapter, paired bootstrap on test (95% CI). Partial F1: +0.0172 (+0.0068 to +0.0264) for seed 42, +0.0235 (+0.0138 to +0.0358) for seed 43, +0.0139 (+0.0051 to +0.0234) for seed 44; the mean gain is about +0.018. Strict F1: +0.0234 (+0.0136 to +0.0327), +0.0227 (+0.0114 to +0.0355) and +0.0092 (-0.0003 to +0.0195); the strict gain is significant for seeds 42 and 43 but not for seed 44. On dev the partial gain was +0.0116, +0.0165 and +0.0145, all with CIs excluding zero. The pre-registered rule (partial micro-F1, paired CI excludes zero on the expert test set) was met on all three seeds; seeds 43 and 44 were pre-registered in `docs/RUNLOG.md` before they were run.

Most of the improvement (about +0.32 partial F1 over the baselines) comes from SFT; GRPO adds roughly two points on top. Fine-tuning also fixes grounding (share of predicted spans found in the abstract): 0.746 zero-shot vs 0.997 after GRPO.

### Deployment formats (expert test, n=191, seed 42)

| Format | Size | Partial F1 | Strict F1 | JSON valid | A100 single-stream |
|---|---|---|---|---|---|
| GRPO adapter (4-bit base, unmerged) | adapter only | 0.687 | 0.474 | 0.995 | - |
| Merged bf16 | 6.17 GB | 0.681 | 0.458 | 1.000 | - |
| GGUF Q8_0 | 3.28 GB | 0.683 | 0.458 | 1.000 | 182 tok/s |
| GGUF Q4_K_M | 1.92 GB | 0.675 | 0.459 | 0.979 | 208 tok/s |

Merging the adapter into the bf16 base cost a small but statistically significant strict-F1 loss on test (-0.015, paired 95% CI -0.028 to -0.003; partial -0.006, not significant). The adapter was trained on a 4-bit base, so some mismatch is plausible. Q8_0 shows no measurable loss relative to merged bf16. Q4_K_M is about 0.006 lower in partial F1 (not significant) and produced 4 invalid JSON outputs out of 191. Speeds are from 4 sequential requests on an A100 via llama.cpp (dev prompts) and are not a CPU benchmark. Each artifact was scored once on the test set.

Exploratory (post-hoc, not used for any decision): against the SFT adapter on test, the merged bf16 model keeps a small significant partial-F1 gain (+0.011, CI +0.001 to +0.021), while Q4_K_M's gain (+0.005, CI -0.007 to +0.016) is not distinguishable from zero. In practice the 1.92 GB model should be read as SFT-level quality at about a third of the bf16 size.

CPU (laptop, no GPU): llama.cpp b13120 CPU build on an Intel Core Ultra 9 288V (8 cores / 8 threads) with 32 GB RAM, Q4_K_M, 8 threads. `llama-bench` (3 repetitions): prompt processing 105.9 +/- 1.8 tokens/s (pp512), generation 23.0 +/- 2.1 tokens/s (tg128). Through the API on 20 dev abstracts (mean 244 words, one untimed warm-up, one request at a time): mean 13.8 s, median 11.4 s, p90 24.2 s per abstract (range 1.6 to 44.0 s); 19 of 20 outputs were valid. Small sample on a single machine, so indicative only.

### Serving (FastAPI + llama.cpp)

`src/pio/api.py` wraps a local llama.cpp server running the GGUF model. `POST /extract` takes `{"text": "<abstract>"}` and returns the Population / Intervention / Outcome spans as strict JSON, a `valid` flag, any returned spans that are not verbatim in the input (`ungrounded`), and the raw model text when the output is invalid. `GET /health` reports whether the backend is up.

```
llama-server -m grpo_s42-Q4_K_M.gguf --port 8765
set PYTHONPATH=src
set PIO_LLAMA_URL=http://127.0.0.1:8765
uvicorn pio.api:app --port 8000
```

Checks run: the server's chat template renders exactly the same prompt text as the Hugging Face tokenizer on all 463 dev abstracts (0 mismatches). Through the API, Q4_K_M scored dev partial F1 0.658 vs 0.660 in the batch evaluation (paired difference -0.002, 95% CI -0.006 to +0.002), mean latency about 0.9 s per abstract on an A100. The GGUF weights are not distributed in this repo. Exact merge, conversion and server settings are in `docs/PHASE4_REPRODUCE.md`. Research demo, not a medical device.

### Caveats

- GRPO was run with three seeds (42, 43, 44), each starting from its own SFT adapter. Seed 42 was resumed once from a checkpoint (steps 1-150, then 151-200; `src/` identical across both segments), and seed 44 was interrupted at step 155 and resumed once from checkpoint-150 on the same GPU type; seed 43 ran in one segment. The merged and GGUF models were built from the seed 42 adapter only. The test set is small (191 abstracts), so the CIs are wide, and the strict-F1 gain was not significant for seed 44.
- The 2-shot baseline loses much of its score to invalid JSON (55 of 191 outputs); invalid outputs score zero by design.
- Zero-shot outputs were all wrapped in code fences; the parser accepts fences.
- Training labels are crowd-sourced; test labels are expert-annotated.
- Reward thresholds were untuned defaults, adjusted on dev only and frozen before test. All numbers and run details are in `docs/RUNLOG.md`.
- Research demo, not a medical device or clinical decision tool. The EBM-NLP data has no stated license, so it is not included in this repo.

## Progress

- [x] Phase 0-1: data pipeline, metrics, reward, tests, baselines
- [x] Phase 2: QLoRA SFT (1 vs 3 epochs, 3 seeds, expert-test evaluation)
- [x] Phase 3: GRPO with a verifiable reward (tag `v0.3-grpo`); seeds 43 and 44 added later (tag `v1.1`)
- [x] Phase 4: merge, GGUF quantization (Q8_0, Q4_K_M), F1/size/GPU-speed benchmark, FastAPI endpoint (tags `v0.4-quantized`, `v0.5-api`; CPU speed measured on a laptop, see Serving)
- [x] Phase 5: demo (`scripts/demo.py`) and writeup (`docs/WRITEUP.md`)

