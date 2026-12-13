# Code Guide (`model_training`)

A plain-English walkthrough of how this repo works, written for someone who knows classical supervised ML (like XGBoost, feature engineering, and one-hot encoding) and is new to LLM fine-tuning.

Verified against installed versions in `.venv/`: `torch 2.14.1+cpu`, `transformers 5.20.2`, `peft 0.21.3`, `trl 1.14.2`, `datasets 5.2.0`.

---

## 1. Mental Model: From XGBoost to LLM Fine-Tuning

If you have trained XGBoost models before, you already know 70% of the workflow—only the inputs, model architecture, and output format change:

| What you know from XGBoost / Tabular ML | Equivalent in this LLM repo | Where it lives |
| --- | --- | --- |
| Raw CSV rows (`X` features + `y` label) | JSONL rows with `messages` (`system` + `user` = input `X`, `assistant` = target `y`) | [data/sample_train.jsonl](../data/sample_train.jsonl) |
| Feature engineering & one-hot encoding (`"cat" -> [0, 1, 0]`) | **Chat template + Tokenizer**: turns text into integer IDs (`"You" -> 2610`), which the model maps to dense vectors (embeddings) | `AutoTokenizer` + `apply_chat_template()` in [train_lora.py](../scripts/train_lora.py) |
| Training all decision trees from scratch (`xgb.fit(X, y)`) | **Base model** (`Qwen/Qwen3-1.7B`) is *already* pre-trained on trillions of tokens—we **freeze** its 1.7B weights and only train tiny **LoRA** correction matrices (~12 MB) | `peft.LoraConfig` + `trl.SFTTrainer` in [train_lora.py](../scripts/train_lora.py) |
| Hyperparameters (`learning_rate`, `max_depth`, `n_estimators`) | `--lr`, `--lora-r` (adapter capacity), `--epochs`, `--grad-accum` (effective batch size) | CLI flags in [train_lora.py](../scripts/train_lora.py) |
| Loss function (`logloss` / `rmse`) | **Next-token cross-entropy loss**: at every position, predict the next token ID from the ~151k-word vocabulary | Handled inside `trl.SFTTrainer` |
| Saved model file (`model.json` / `.pkl`) | **LoRA adapter folder** (`adapter_model.safetensors`, ~12.3 MB) — stores *only the diff*, not the 6.9 GB base model | `outputs/qwen3-1.7b-smoke/` |
| `model.predict(X_test)` | Auto-regressive decoding: generate one next token at a time until `<|im_end|>` | [scripts/infer.py](../scripts/infer.py) |
| Exporting a standalone model for serving | Folding the 12 MB LoRA diff permanently back into the base weights, then quantizing to 4-bit GGUF (~1.2 GB) | [scripts/merge_adapter.py](../scripts/merge_adapter.py) + `llama.cpp` |

### Why One-Hot Encoding Becomes "Tokenization + Embeddings"
In tabular ML, you one-hot encode a column with 10 categories into a 10-element vector. An LLM has a vocabulary of ~151,000 subword pieces ("tokens"). Instead of storing giant 151,000-wide sparse one-hot vectors, the **tokenizer** converts text into integer IDs (e.g., `151644, 8948, 198, 2610, ...`), and the model's first layer looks up a learned dense vector for each ID.

---

## 2. End-to-End Data Flow (With a Real Example From This Repo)

### Step A — Raw JSONL Row ([data/sample_train.jsonl](../data/sample_train.jsonl), line 1)
```json
{
  "messages": [
    {"role": "system", "content": "You are a concise, accurate Linux and ML infrastructure assistant."},
    {"role": "user", "content": "How do I check how many physical CPU cores my Linux machine has?"},
    {"role": "assistant", "content": "Run `lscpu | grep -E 'Core\\(s\\)|Socket\\(s\\)'`. Multiply cores per socket by the number of sockets to get total physical cores."}
  ]
}
```

### Step B — Chat Template Formatting (`apply_chat_template(..., enable_thinking=False)`)
The model does not understand JSON roles (`system`/`user`/`assistant`) directly. The tokenizer applies `Qwen3`'s Jinja template (`chat_template.jinja`) to turn the dict into one flat string with special delimiter tokens:

```text
<|im_start|>system
You are a concise, accurate Linux and ML infrastructure assistant.<|im_end|>
<|im_start|>user
How do I check how many physical CPU cores my Linux machine has?<|im_end|>
<|im_start|>assistant
<think>

</think>

Run `lscpu | grep -E 'Core\(s\)|Socket\(s\)'`. Multiply cores per socket by the number of sockets to get total physical cores.<|im_end|>
```
*(Notice the empty `<think>\n\n</think>` block: that is how Qwen3 signals "do not spend tokens on hidden chain-of-thought reasoning—answer directly.")*

### Step C — Tokenization
`SFTTrainer` converts that 1 string into **81 integer token IDs** (first 6 shown from your local tokenizer):
```text
[(151644, '<|im_start|>'), (8948, 'system'), (198, '\n'), (2610, 'You'), (525, ' are'), (264, ' a'), ...]
```

### Step D — LoRA Training -> Adapter -> Merge -> Fast CPU Serving
```text
data/*.jsonl (messages | instruction/output | text)
        │
        ▼  scripts/train_lora.py: prepare_text_dataset() -> apply_chat_template(enable_thinking=False)
single `text` string column
        │
        ▼  trl.SFTTrainer + peft.LoraConfig (base weights FROZEN; train small A, B matrices)
outputs/<run>/
  ├── adapter_model.safetensors   (~12.3 MB LoRA delta weights)
  ├── adapter_config.json         (r=8, lora_alpha=16, target_modules, base_model ID)
  ├── tokenizer.json / chat_template.jinja
  └── checkpoint-N/               (training resume state + trainer_state.json loss log)
        │                                       │
        ▼  scripts/infer.py (--compare)         ▼  scripts/merge_adapter.py (FP32 merge -> FP16 save)
side-by-side Base vs LoRA check            merged_model/<name>/ (~3.4 GB standalone safetensors)
                                                │
                                                ▼  llama.cpp: convert_hf_to_gguf.py -> llama-quantize Q4_K_M
                                           model-q4_k_m.gguf (~1.1-1.3 GB) -> fast CPU serving (llama.cpp / Ollama)
```

---

## 3. Script-by-Script Walkthrough

### A. [scripts/train_lora.py](../scripts/train_lora.py) — Fine-Tuning on CPU

Think of this as your `train.py` script. Here is what happens in order when you run it:

1. **Parse CLI flags & cap CPU threads** (`parse_args()`, `configure_cpu_threads()`, lines 24–183):
   - Defaults `--num-threads` to `14` (your Xeon E5-2680 v4's **physical** cores, not 28 hyperthreads, because matrix multiplications saturate CPU vector units per physical core).
   - Sets `TOKENIZERS_PARALLELISM=false` so Hugging Face's Rust tokenizer doesn't spawn extra threads that fight PyTorch.
2. **Choose precision & load tokenizer + base model** (lines 277–317):
   - Defaults to `--dtype float32` (~6.9 GB RAM). On Broadwell Xeon CPUs (AVX2/FMA, no AVX512-BF16/AMX), `float32` runs *faster* than emulated `bfloat16`. Pass `--dtype bfloat16` only if you need to halve RAM.
   - Sets `tokenizer.padding_side = "right"` (so padded sequences align cleanly at token 0) and `model.config.use_cache = False` (required whenever gradient checkpointing is active).
3. **Load & normalize the dataset** (`load_raw_dataset()`, `prepare_text_dataset()`, lines 186–270):
   - Accepts either a local `.json`/`.jsonl` file or a Hugging Face Hub dataset name.
   - Auto-detects 3 schemas: chat `messages`, Alpaca (`instruction` + optional `input` + `output`), or raw `text`, and maps all of them into a single `text` column.
4. **Define LoRA adapter** (`LoraConfig`, lines 325–332):
   - Instead of updating a giant weight matrix $W$, LoRA learns two thin matrices $A$ and $B$ of inner width `r=8` and adds $\frac{\alpha}{r}(B A)$ during forward passes.
   - Default targets are the 4 attention projections (`q_proj,k_proj,v_proj,o_proj`) to keep CPU backward passes fast.
5. **Configure & run `trl.SFTTrainer`** (`SFTConfig` + `SFTTrainer`, lines 334–378):
   - `use_cpu=True` is mandatory in `transformers 5.20.2` / `trl 1.14.2` on CPU-only hosts.
   - `batch_size=1` + `grad_accum=4` processes 1 example at a time in RAM, accumulates gradients over 4 examples, and then takes 1 optimizer step (same effective batch size of 4, 4x lower activation RAM).
   - `gradient_checkpointing=True` with `use_reentrant=False` throws away intermediate layer activations on the forward pass and recomputes them during backprop—trading ~20–30% more compute for much lower RAM.
   - Uses a cosine learning-rate schedule (`lr=2e-4`, `warmup_steps=2`).
6. **Save outputs** (lines 380–387):
   - Writes the LoRA adapter (`adapter_model.safetensors`, `adapter_config.json`) AND the tokenizer into `--output-dir`.

**Key CLI flags to know right away:**

| Flag | Default | Plain-English Meaning |
| --- | --- | --- |
| `--model-id` | `Qwen/Qwen3-1.7B` | Base model from Hugging Face (ungated, Apache 2.0) |
| `--dataset` | `data/sample_train.jsonl` | Local JSON/JSONL file or HF dataset ID |
| `--max-steps` / `--epochs` | `-1` / `3.0` | Set `--max-steps 2` for a quick smoke test; otherwise trains for `--epochs` |
| `--max-length` | `256` | Truncate examples longer than N tokens (longer = much slower on CPU) |
| `--batch-size` / `--grad-accum` | `1` / `4` | Effective batch size = `batch_size * grad_accum` |
| `--lora-r` / `--lora-alpha` | `8` / `16` | Adapter capacity (`r`) and scaling factor (`alpha`, usually `2 * r`) |
| `--target-modules` | `q_proj,k_proj,v_proj,o_proj` | Which linear layers get LoRA adapters (add `gate_proj,up_proj,down_proj` for more capacity) |
| `--enable-thinking` | off (`False`) | Turn on Qwen3 `<think>...</think>` reasoning traces |

**What's inside `outputs/qwen3-1.7b-smoke/` (already on your disk)?**
- `adapter_model.safetensors` (**12.28 MB**): your trained LoRA weights only.
- `adapter_config.json`: exact LoRA settings + `base_model_name_or_path: "Qwen/Qwen3-1.7B"`.
- `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`: exact tokenizer needed at inference time.
- `checkpoint-2/trainer_state.json`: JSON log of every step's `loss`, `grad_norm`, `learning_rate`, and `mean_token_accuracy` — read this file to inspect training curves!

---

### B. [scripts/infer.py](../scripts/infer.py) — Testing & Comparing Models on CPU

Think of this as your `predict.py` script:

1. **Loads tokenizer + base model** (lines 186–198): If `--adapter-dir` is provided, it loads the tokenizer from `--adapter-dir` (so any template changes from training are preserved) and wraps the base model with `PeftModel.from_pretrained(model, args.adapter_dir)`.
2. **Formats your prompt** (`build_prompt_text()`, lines 84–111): Builds `[system, user]` and calls `apply_chat_template(..., add_generation_prompt=True)` — notice `add_generation_prompt=True` appends `<|im_start|>assistant\n<think>\n\n</think>\n\n` so the model immediately starts typing the assistant's reply.
3. **Generates tokens** (`generate_once()`, lines 114–142):
   - Runs under `torch.inference_mode()` (turns off gradient tracking to save RAM and speed up CPU math).
   - `--temperature 0.0` = **greedy decoding** (always pick highest-probability token—deterministic, best for evals). `--temperature 0.2` (default) = slight random sampling (`top_p=0.9`).
   - Slices off the prompt tokens (`output_ids[0][input_len:]`), decodes only the new tokens, and prints speed (`tok/s`).
4. **Side-by-side `--compare` mode** (`run_prompt()`, lines 155–169):
   - Uses PEFT's `with model.disable_adapter():` to temporarily switch off the 12 MB LoRA weights and run the frozen base model **in place**, then turns LoRA back on—saving ~7 GB of RAM vs loading two models.

**Try it right now on your existing smoke-test adapter (`CPU-OK`, zero downloads):**
```bash
source .venv/bin/activate
python scripts/infer.py \
  --model-id Qwen/Qwen3-1.7B \
  --adapter-dir outputs/qwen3-1.7b-smoke \
  --compare \
  --temperature 0.0 \
  --max-new-tokens 80 \
  --prompt "Why use LoRA instead of full fine-tuning on a CPU?"
```

---

### C. [scripts/merge_adapter.py](../scripts/merge_adapter.py) — Exporting a Standalone Model

During training, the base weights ($W$) and LoRA weights ($A, B$) stay separate. For production serving (`llama.cpp`, `Ollama`, `vLLM`), you want a single standard model with zero adapter overhead:

1. Loads the base model in **`float32`** (line 64) so the addition $W_{\text{merged}} = W + \frac{\alpha}{r}(B A)$ happens at full precision without FP16 rounding loss.
2. Attaches the adapter with `PeftModel.from_pretrained()` and calls `peft_model.merge_and_unload()` (line 73), which folds $A$ and $B$ into $W$ and strips the PEFT wrapper.
3. Downcasts to `--dtype float16` by default (~3.4 GB on disk instead of ~6.9 GB FP32) and saves `safetensors` + tokenizer to `--output-dir`.
4. That folder is the exact input expected by `llama.cpp`'s `convert_hf_to_gguf.py` -> `llama-quantize Q4_K_M`.

---

## 4. Known Limitations & Planned Fixes (Deferred to Handbook Week 1 Exercises)

These 6 limitations are **intentionally left unfixed** right now—fixing them in Week 1 ([HANDBOOK.md](HANDBOOK.md#week-1-days-17--tokenization-lora-math-cpu-budgeting--toolkit-fixes-cpu-ok)) is your first hands-on coding exercise.

### 1. Loss is computed on the full sequence, not assistant-only
- **XGBoost analogy:** Imagine training XGBoost not just to predict the label `y`, but also forcing it to reconstruct every input column in `X`. Half your model capacity gets wasted memorizing boilerplate prompts.
- **Where in code:** [train_lora.py](../scripts/train_lora.py#L227-L270) flattens chats into one `text` string, and [line 346](../scripts/train_lora.py#L346) sets `dataset_text_field="text"`. In `trl 1.14.2`, language-modeling (`text`) datasets compute loss on *every* token (system + user + assistant).
- **Verified fix (`trl 1.14.2`):**
  - **Option A (recommended for single-turn Qwen3 tasks):** Output `{"prompt": ..., "completion": ...}` columns (each formatted as text or message list) and set `SFTConfig(completion_only_loss=True)` (in `trl 1.14.2`, `completion_only_loss=None` also auto-enables completion-only loss for prompt-completion datasets). -- COMPLETED.
  - **Option B (for multi-turn chats):** Pass the raw `messages` column directly to `SFTTrainer` with `SFTConfig(assistant_only_loss=True)` **and** wrap the assistant response block in `tokenizer.chat_template` with `{% generation %}...{% endgeneration %}` (`Qwen/Qwen3-1.7B`'s default `chat_template.jinja` does **not** include `{% generation %}`, which causes `trl 1.14.2` to raise an explicit error if you set `assistant_only_loss=True` without patching the template).

### 2. Interactive REPL in `infer.py` is single-turn
- **Why it matters:** In interactive mode, if you ask a follow-up ("Can you make that shorter?"), the model has no memory of your previous turn.
- **Where in code:** [infer.py](../scripts/infer.py#L210-L218) calls `run_prompt()` -> `build_prompt_text()`, which creates a brand-new `[system, user]` list on every loop iteration.
- **Verified fix:** Keep `history = [{"role": "system", "content": args.system_prompt}]` outside the `while True` loop, append `{"role": "user", "content": user_prompt}` before generating, append `{"role": "assistant", "content": text}` after generating, and clear `history` when the user types `/reset`. -- COMPLETED

### 3. `OMP_NUM_THREADS` and `MKL_NUM_THREADS` are set *after* `import torch`
- **Why it matters:** Low-level C++ threading libraries (OpenMP / Intel MKL) read `OMP_NUM_THREADS` and `MKL_NUM_THREADS` **at the moment `import torch` runs**. Setting them inside `main()` is too late for those libraries (only `torch.set_num_threads()` takes effect afterward).
- **Where in code:** [train_lora.py](../scripts/train_lora.py#L16) imports `torch` before [line 179](../scripts/train_lora.py#L179) sets env vars; same in [infer.py](../scripts/infer.py#L10) vs [line 176](../scripts/infer.py#L176).
- **Verified fix:** Parse `--num-threads` (using a small pre-parser or `os.environ`) and set `OMP_NUM_THREADS`/`MKL_NUM_THREADS` **before** `import torch`, or export them in the shell command (`OMP_NUM_THREADS=14 MKL_NUM_THREADS=14 python scripts/train_lora.py ...`). -- COMPLETED

### 4. Incomplete seed control (non-reproducible runs)
- **XGBoost analogy:** Forgetting `random_state=42` on `train_test_split` or sampling, so two runs give slightly different scores and you can't tell whether a change actually helped.
- **Where in code:** [train_lora.py](../scripts/train_lora.py#L359) sets `SFTConfig(seed=args.seed)` but omits `data_seed` and pre-init `transformers.set_seed()`; [infer.py](../scripts/infer.py) has **no `--seed` flag at all**, so sampling (`--temperature 0.2`) changes every run.
- **Verified fix:** Call `transformers.set_seed(args.seed)` early in both scripts, pass `data_seed=args.seed` to `SFTConfig`, and add `--seed` to `infer.py`.

### 5. `report_to="none"` is hardcoded
- **XGBoost analogy:** Turning off `evals_result` so you can't plot train vs validation loss curves across experiments.
- **Where in code:** [train_lora.py](../scripts/train_lora.py#L358) hardcodes `report_to="none"`.
- **Verified fix:** Add `--report-to` (e.g., `none`, `tensorboard`, `wandb`) wired into `SFTConfig(report_to=args.report_to)`, and write `trainer.state.log_history` to `metrics.jsonl` inside `--output-dir` so you can always plot curves offline.

### 6. No automated tests
- **Why it matters:** Loading a 6.9 GB model on CPU takes ~10–20 seconds just to discover a typo in your dataset formatter or chat-template logic.
- **Where in code:** No `tests/` directory exists yet.
- **Verified fix:** Add `pytest` unit tests under `tests/` testing `prepare_text_dataset()` (all 3 schemas + fallback), `apply_chat_template_safe()`, `build_prompt_text()`, and CLI parsing in <1 second without loading the full 1.7B model.
