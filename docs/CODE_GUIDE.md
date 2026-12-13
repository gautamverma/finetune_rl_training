# Code Guide (`model_training`)

Verified against installed versions: `torch 2.14.1+cpu`, `transformers 5.20.2`, `peft 0.21.3`, `trl 1.14.2`, `datasets 5.2.0`.

## End-to-End Data Flow

```text
data/*.jsonl (messages | instruction/output | text)
        │
        ▼  train_lora.py: prepare_text_dataset() -> tokenizer.apply_chat_template(enable_thinking=False)
single `text` string column
        │
        ▼  trl.SFTTrainer + peft.LoraConfig (r=8, alpha=16, q/k/v/o_proj, FP32, use_cpu=True)
outputs/<run>/ (adapter_model.safetensors + adapter_config.json + tokenizer files)
        │                                       │
        ▼  infer.py (--compare)                 ▼  merge_adapter.py (merge in FP32 -> cast FP16)
base vs LoRA eval via disable_adapter()    merged_model/<name>/ (standalone safetensors)
                                                │
                                                ▼  llama.cpp: convert_hf_to_gguf.py -> llama-quantize Q4_K_M
                                           model-q4_k_m.gguf (~1.1-1.3 GB) -> llama.cpp / Ollama
```

## Script Summaries

- **[scripts/train_lora.py](../scripts/train_lora.py)**: Runs CPU-only LoRA supervised fine-tuning with `trl.SFTTrainer` and `peft.LoraConfig`. It caps PyTorch threads to physical Xeon cores (`14`), loads `Qwen/Qwen3-1.7B` in `float32` (faster than emulated `bfloat16` on AVX2/FMA Broadwell CPUs without AVX512-BF16/AMX), normalizes local JSON/JSONL or HF Hub datasets (`messages`, Alpaca `instruction`/`output`, or raw `text`) into a formatted `text` column with Qwen3 thinking disabled by default, enables non-reentrant gradient checkpointing (`use_cache=False`) with `batch_size=1` and `grad_accum=4`, and writes the trained adapter and tokenizer to `--output-dir`.
- **[scripts/infer.py](../scripts/infer.py)**: Runs CPU text generation for single prompts (`--prompt`) or an interactive CLI loop. It loads the tokenizer from `--adapter-dir` when an adapter is supplied, wraps the base model with `peft.PeftModel.from_pretrained()`, and reports token count, latency, and `tok/s` under `torch.inference_mode()`. Passing `--compare` benchmarks base vs. fine-tuned outputs in one process via `model.disable_adapter()` without loading a second ~7 GB copy of the base weights.
- **[scripts/merge_adapter.py](../scripts/merge_adapter.py)**: Fuses a trained LoRA adapter permanently into its base model. It always loads the base model in `float32` so $W + \frac{\alpha}{r}BA$ merges at full precision via `peft_model.merge_and_unload()`, optionally downcasts to `float16` (~3.4 GB on disk) or `bfloat16`, and saves a standalone `safetensors` checkpoint plus tokenizer ready for direct inference or GGUF conversion.

## Known Limitations & Planned Fixes (Do Not Fix Yet — P0 Handbook Exercises)

| Limitation | Why It Matters | Verified Fix (for installed versions) |
| --- | --- | --- |
| **1. Loss is computed on the full sequence, not assistant-only** | `prepare_text_dataset()` flattens chats into `dataset_text_field="text"`, so gradients penalize system/user prompt tokens instead of only assistant targets. | **Option A (simplest for Qwen3):** Output `{"prompt": ..., "completion": ...}` columns and pass `completion_only_loss=True` to `trl.SFTConfig` (default `None` also enables it for prompt-completion datasets). **Option B (multi-turn):** Pass the raw `messages` column with `SFTConfig(assistant_only_loss=True)` **and** wrap assistant turns in `{% generation %}...{% endgeneration %}` in `tokenizer.chat_template` (`Qwen3-1.7B`'s default template lacks `{% generation %}` tags, which causes `trl 1.14.2` to raise an error). |
| **2. Interactive REPL in `infer.py` is single-turn** | Each `You>` input calls `build_prompt_text()` with only `[system, user]`, discarding conversation history. | Maintain a persistent `history = [{"role": "system", ...}]` list across loop turns, append `user` and decoded `assistant` messages each turn, and add a `/reset` command. |
| **3. `OMP_NUM_THREADS` / `MKL_NUM_THREADS` are set after `import torch`** | OpenMP/MKL thread pools initialize at library import; setting env vars inside `main()` is too late for them (only `torch.set_num_threads()` takes effect). | Parse `--num-threads` (or read an env var) and set `OMP_NUM_THREADS`/`MKL_NUM_THREADS` **before** `import torch`, or export them in the invoking shell command. |
| **4. Incomplete seed control** | `train_lora.py` passes `seed=args.seed` to `SFTConfig`, but omits `data_seed` and pre-init `transformers.set_seed()`; `infer.py` has no `--seed` flag at all, so `temperature > 0` runs are non-reproducible. | Call `transformers.set_seed(args.seed)` early in both scripts, pass `data_seed=args.seed` in `SFTConfig`, and add `--seed` to `infer.py`. |
| **5. `report_to="none"` is hardcoded** | Loss/LR/grad-norm curves are lost after terminal scrollback, making sweeps hard to compare. | Add a `--report-to` CLI flag (default `"tensorboard"` or `"none"`, also supporting `"wandb"`) wired into `SFTConfig(report_to=args.report_to)`, or log `trainer.state.log_history` to a JSONL/CSV file in `output_dir`. |
| **6. No automated tests** | Dataset parsing, chat-template formatting, and CLI regressions are only caught after slow model loads. | Add `pytest` unit tests under `tests/` covering `prepare_text_dataset()` (all 3 schemas + fallback), `build_prompt_text()`, `apply_chat_template_safe()`, and a mocked/tiny-model smoke test for train/infer/merge. |
