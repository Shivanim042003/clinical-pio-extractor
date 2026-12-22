# A small biomedical PIO extractor: SmolLM3-3B, QLoRA and GRPO

This project fine-tunes a 3B open model (SmolLM3-3B, Apache 2.0) to read a clinical-trial abstract and return its **Population**, **Intervention** and **Outcome** spans as strict JSON, then shrinks it to a 1.9 GB file that runs on a laptop CPU. It is a research demo, not a medical tool. Every number below comes from `docs/RUNLOG.md`, which records each run.

## Setup

- **Data:** EBM-NLP (`starting_spans`). It has no Comparator label, so the task is PIO. Training uses the crowd-labeled train split (4,331 abstracts after holding out a deterministic 10% as dev, 463 abstracts). The test set is the 191 expert-annotated abstracts. The dataset license is unknown, so neither data nor weights are published here.
- **Metrics:** strict (normalized exact match) and partial (greedy one-to-one token-F1 of at least 0.5) micro-F1, JSON validity, and grounding (are returned spans actually in the abstract). Confidence intervals come from a bootstrap over abstracts, and model comparisons use a paired bootstrap.
- **Rules fixed before running:** 3 epochs would be adopted only if the paired CI excluded zero; GRPO would count as better than SFT only if its paired CI on the expert test set excluded zero; the test set is scored once per final model and never tuned on. The reward thresholds are untuned defaults, adjusted on dev only and frozen before test.

## Pipeline

1. **Baselines:** zero-shot and 2-shot prompting of the base model.
2. **QLoRA SFT:** 4-bit base, LoRA rank 16 on all linear layers (30.2M trainable parameters), 1 vs 3 epochs, 3 seeds.
3. **GRPO:** reinforcement learning from a verifiable reward. Invalid JSON scores 0. Otherwise the reward is the mean per-element partial F1 times a grounding factor, halved when the model predicts more than twice as many spans as the gold, with a recall floor that scales the reward down when recall is below 0.5. 200 steps, 8 samples per prompt, learning rate 5e-6, started from the seed 42 SFT adapter.
4. **Deployment:** merge the adapter into the bf16 base, convert to GGUF (Q8_0, Q4_K_M), serve through llama.cpp behind a small FastAPI endpoint.

## Results (expert test set, 191 abstracts)

| System | Partial F1 | Strict F1 | JSON valid |
|---|---|---|---|
| Zero-shot | 0.349 | 0.147 | 0.990 |
| 2-shot | 0.403 | 0.205 | 0.712 |
| SFT, 3 epochs (3 seeds) | 0.668 +/- 0.003 | 0.451 | 0.995 |
| SFT + GRPO adapter (seed 42) | **0.687** | **0.474** | 0.995 |
| SFT + GRPO adapter (seed 43) | 0.693 | 0.473 | 1.000 |
| SFT + GRPO adapter (seed 44) | 0.679 | 0.461 | 1.000 |
| SFT + GRPO adapter, mean of 3 seeds | 0.686 | 0.469 | 0.998 |
| Merged bf16 | 0.681 | 0.458 | 1.000 |
| GGUF Q8_0 (3.28 GB) | 0.683 | 0.458 | 1.000 |
| GGUF Q4_K_M (1.92 GB) | 0.675 | 0.459 | 0.979 |

## What the experiments showed

- **SFT does most of the work.** It lifts partial F1 by about 0.32 over the baselines and raises grounding from 0.746 to about 0.997. Three epochs beat one by +0.041 on dev (paired CI excludes zero), and the repetition loops that made the 1-epoch model produce invalid JSON mostly disappeared (invalid dev outputs fell from 25 to 2-4 of 463).
- **GRPO gives a small but reliable gain.** Over its own SFT starting point the partial F1 gain on test is +0.0172, +0.0235 and +0.0139 for seeds 42, 43 and 44 (paired 95% CIs all exclude zero; mean about +0.018), so the pre-registered rule was met on every seed. The strict F1 gain is significant for seeds 42 and 43 but not for seed 44 (+0.0092, CI -0.0003 to +0.0195). On dev the partial gain was +0.0116, +0.0165 and +0.0145. In the seed 42 run the sampled training reward rose from about 0.50 to about 0.64 with no collapse into loops.
- **Merging cost part of that gain.** Merging into the bf16 base lowered strict F1 by 0.015 on test (significant) and partial F1 by 0.006 (not significant). Against the SFT adapter, the GRPO gain shrinks from +0.017 for the adapter to +0.011 for the merged model, and to +0.005 (not distinguishable from zero) for Q4_K_M. The adapter was trained on a 4-bit base, so a mismatch is plausible. These later comparisons are post-hoc and were not used to choose anything.
- **Quantization was nearly free.** Q8_0 matches the merged model (+0.002 partial, not significant) at 53% of its size. Q4_K_M is 0.006 lower in partial F1 (not significant) at 31% of the size, but produced 4 invalid outputs out of 191.

## Speed and serving

- **A100 (single request):** 182 tokens/s for Q8_0 and 208 tokens/s for Q4_K_M.
- **Laptop CPU (Intel Core Ultra 9 288V, 8 threads, 32 GB):** Q4_K_M generates 23.0 tokens/s and reads prompts at 105.9 tokens/s. Through the API on 20 dev abstracts (mean 244 words) it took a median of 11.4 s and a mean of 13.8 s per abstract, with 19 of 20 outputs valid. This is a small sample on one machine.
- The FastAPI endpoint returns the spans, a `valid` flag, any spans that are not verbatim in the input, and the raw text when the output is invalid. The prompt is rendered by the server's chat template, which matched the Hugging Face template on all 463 dev abstracts, and the API scored the same as the batch run on dev (partial F1 0.658 vs 0.660).

## Limitations

- GRPO was run on three seeds; seeds 42 and 44 were each resumed once from a checkpoint, and the merged and quantized models were built from the seed 42 adapter only. The test set is small, so intervals are wide and the gain is modest; the strict-F1 gain was not significant for seed 44.
- Train and test labels differ in quality (crowd vs expert), and partial-match scoring depends on a 0.5 token-F1 threshold.
- EBM-NLP labels background and comparator treatments as interventions, so spans such as "placebo" appear under Intervention. The task is also span extraction from abstracts only, not clinical reasoning.
- The reward thresholds were not tuned beyond defaults, and the CPU timing covers 20 abstracts on one machine.
- Weights and data are not distributed (unknown dataset license).

## Reproducing

The repo contains the data pipeline, metrics, reward, 48 tests (one needs the dataset path), the scoring and comparison scripts, the API, the demo (`scripts/demo.py`), the run log, and the exact merge/quantize/serve settings in `docs/PHASE4_REPRODUCE.md`. Milestones are tagged `v0.2-sft`, `v0.3-grpo`, `v0.4-quantized` and `v0.5-api`.
