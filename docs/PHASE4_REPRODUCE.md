# Phase 4: merge, quantize, serve (as run on 2026-12-09)

Environment: Colab A100; transformers 5.17.0, peft 0.22.0, torch 2.14.1+cu130; llama.cpp = shallow clone of master on 2026-12-09 (commit hash was not recorded at the time).

## 1. Merge the GRPO adapter into the bf16 base

```python
base = AutoModelForCausalLM.from_pretrained("unsloth/SmolLM3-3B", torch_dtype=torch.bfloat16, device_map="cuda")
tok = AutoTokenizer.from_pretrained("adapters/grpo_s42")
model = PeftModel.from_pretrained(base, "adapters/grpo_s42").merge_and_unload()
model.save_pretrained("merged/grpo_s42", safe_serialization=True)
tok.save_pretrained("merged/grpo_s42")
```

The adapter was trained against the 4-bit NF4 base, so merging into bf16 is not exactly the trained model (see the merged bf16 rows in `docs/RUNLOG.md`: a small, significant strict-F1 loss on the test set).

## 2. GGUF conversion

```
pip install gguf sentencepiece
git clone --depth 1 https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --target llama-quantize -j 8
python llama.cpp/convert_hf_to_gguf.py merged/grpo_s42 --outfile gguf/grpo_s42-bf16.gguf --outtype bf16
llama.cpp/build/bin/llama-quantize gguf/grpo_s42-bf16.gguf gguf/grpo_s42-Q8_0.gguf Q8_0
llama.cpp/build/bin/llama-quantize gguf/grpo_s42-bf16.gguf gguf/grpo_s42-Q4_K_M.gguf Q4_K_M
```

Sizes: bf16 6.16 GB, Q8_0 3.28 GB, Q4_K_M 1.92 GB.

## 3. Generation settings behind the reported F1 numbers

- Prompt: `pio.formatter.build_prompt(text)` as the user message with system message `/no_think`, rendered by the model's chat template with the generation prompt appended.
- Hugging Face (merged bf16): greedy, `max_new_tokens=768`, batch 16, left padding.
- llama-server (GGUF): CUDA build (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80`), `-ngl 99 -c 16384 -np 8`, `/completion` with `temperature 0`, `n_predict 768`, `cache_prompt false`, 8 concurrent requests; prompt text rendered with the HF tokenizer's chat template (verified identical to the server's `/apply-template` on all 463 dev abstracts).
- Single-stream speed: mean `predicted_per_second` of 4 sequential requests on an A100 (Q8_0 182 tok/s, Q4_K_M 208 tok/s). Not a CPU benchmark.
- Colab already uses port 8080, so the server runs on 8765.

## 4. API

`src/pio/api.py` (see the README). Tests use a fake backend: `tests/test_api.py`.
