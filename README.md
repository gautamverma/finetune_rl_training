# Qwen3-1.7B CPU Fine-Tuning (`model_training`)

CPU-only LoRA fine-tuning, inference, and adapter-merging workflow for **`Qwen/Qwen3-1.7B`** (ungated, Apache 2.0 — no Hugging Face access request or token required), tailored for the `z440` workstation.

## Target Machine Specs (`z440`)

| Component | Detected Spec | Notes |
| --- | --- | --- |
| **CPU** | Intel Xeon E5-2680 v4 @ 2.40 GHz (14 cores / 28 threads) | Broadwell (`AVX2`, `FMA`, `F16C`; no `AVX-512` / `AMX`) |
| **RAM** | 31 GiB (~28 GiB available) | Comfortably fits `Qwen3-1.7B` FP32 weights (~7-8 GB) + LoRA + activations (~11-14 GB peak) |
| **GPU** | None (CPU-only) | Uses CPU-only PyTorch (`torch+cpu`) and LoRA |
| **OS / Python** | Ubuntu 22.04 / Python 3.10.12 | Pre-configured virtual environment in `.venv/` |

### Why These Defaults for CPU Training?

- **Ungated default model (`Qwen/Qwen3-1.7B`)**: Apache 2.0 licensed and publicly downloadable with zero Hugging Face login/gating. You can still pass `--model-id meta-llama/Llama-3.2-1B-Instruct` later if you obtain gated access, or `--model-id Qwen/Qwen3-0.6B` for even faster CPU iterations.
- **LoRA instead of full fine-tuning**: Freezes the base weights and trains <1% adapter parameters (`q_proj`, `k_proj`, `v_proj`, `o_proj`), keeping optimizer state tiny and RAM well within 31 GiB.
- **`float32` default precision**: Because Xeon E5-2680 v4 lacks native `AVX512-BF16`/`AMX` instructions, PyTorch `float32` runs faster via `AVX2`/`FMA` than emulated `bfloat16`. Pass `--dtype bfloat16` if you want to cut RAM roughly in half.
- **Thinking mode off by default**: `Qwen3-1.7B` supports `<think>...</think>` reasoning. Both `train_lora.py` and `infer.py` default to `enable_thinking=False` for standard instruction fine-tuning and fast direct CPU responses (pass `--enable-thinking` to turn it on).
- **14 threads (physical cores)**: Dense matrix multiplies perform best on physical cores (`--num-threads 14`) rather than all 28 hyperthreads.
- **Gradient checkpointing + micro-batch 1**: Keeps peak RAM low while `--grad-accum 4` gives an effective batch size of 4.
- **Fast CPU inference after training**: After merging the LoRA adapter (`scripts/merge_adapter.py`), you can convert the merged model to 4-bit GGUF (~1.1-1.3 GB) and run it quickly via `llama.cpp` or `Ollama`.

---

## Project Structure

```text
model_training/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── sample_train.jsonl       # Sample instruction/chat dataset (12 examples)
├── scripts/
│   ├── train_lora.py            # CPU-optimized LoRA fine-tuning (TRL SFTTrainer + PEFT)
│   ├── infer.py                 # Single-prompt, interactive, or base-vs-LoRA comparison
│   └── merge_adapter.py         # Merge LoRA weights into a standalone HF model
├── outputs/                     # Saved LoRA adapters (gitignored)
└── .venv/                       # Pre-installed CPU-only Python virtual environment
```

---

## Setup

The `.venv` environment is already created and installed on `z440`. To activate it:

```bash
cd ~/model_training
source .venv/bin/activate
```

To recreate the environment from scratch on another CPU-only machine:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

---

## 1. Fine-Tune `Qwen/Qwen3-1.7B` on CPU (LoRA)

No Hugging Face login is required for `Qwen/Qwen3-1.7B`.

### Quick Smoke Test (2 steps)

Verify model download, RAM usage, and step time before a full run:

```bash
source .venv/bin/activate
python scripts/train_lora.py \
  --model-id Qwen/Qwen3-1.7B \
  --dataset data/sample_train.jsonl \
  --output-dir outputs/qwen3-1.7b-smoke \
  --max-steps 2 \
  --max-length 256
```

### Standard Fine-Tuning Run (Sample Dataset)

```bash
source .venv/bin/activate
python scripts/train_lora.py \
  --model-id Qwen/Qwen3-1.7B \
  --dataset data/sample_train.jsonl \
  --output-dir outputs/qwen3-1.7b-lora \
  --epochs 3 \
  --batch-size 1 \
  --grad-accum 4 \
  --max-length 256 \
  --lora-r 8 \
  --lora-alpha 16 \
  --num-threads 14
```

For longer runs over SSH, run inside `tmux` or with `nohup`:

```bash
nohup .venv/bin/python scripts/train_lora.py --epochs 3 > train.log 2>&1 &
tail -f train.log
```

### Using Your Own Dataset

`scripts/train_lora.py` accepts any local `.jsonl`/`.json` file or Hugging Face Hub dataset name (`--dataset <org/name> --max-samples 500`) in any of these formats:

1. **Chat `messages` format** (recommended, used in `data/sample_train.jsonl`):
   ```json
   {"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
   ```
2. **Alpaca format**:
   ```json
   {"instruction": "...", "input": "", "output": "..."}
   ```
3. **Plain text format**:
   ```json
   {"text": "..."}
   ```

Run `python scripts/train_lora.py --help` to see all configurable flags (`--target-modules`, `--lr`, `--dtype`, `--enable-thinking`, `--no-gradient-checkpointing`, etc.).

---

## 2. Test & Compare Inference on CPU

Compare base `Qwen/Qwen3-1.7B` against your LoRA fine-tuned adapter on the same prompt:

```bash
source .venv/bin/activate
python scripts/infer.py \
  --model-id Qwen/Qwen3-1.7B \
  --adapter-dir outputs/qwen3-1.7b-lora \
  --compare \
  --prompt "Why use LoRA instead of full fine-tuning on a CPU?"
```

Or launch an interactive chat session (omit `--prompt`; add `--enable-thinking` if you want `<think>...</think>` reasoning):

```bash
python scripts/infer.py \
  --model-id Qwen/Qwen3-1.7B \
  --adapter-dir outputs/qwen3-1.7b-lora
```

---

## 3. Merge LoRA Adapter & Optional Fast CPU Serving (GGUF / Ollama)

Merge the LoRA adapter back into a standalone model:

```bash
source .venv/bin/activate
python scripts/merge_adapter.py \
  --model-id Qwen/Qwen3-1.7B \
  --adapter-dir outputs/qwen3-1.7b-lora \
  --output-dir merged_model/qwen3-1.7b-finetuned \
  --dtype float16
```

### Faster CPU Inference with `llama.cpp` or `Ollama`

PyTorch CPU inference is great for quick validation, while 4-bit GGUF inference via `llama.cpp` or `Ollama` uses ~1.1-1.3 GB RAM and runs significantly faster on CPU:

1. Convert `merged_model/qwen3-1.7b-finetuned` to GGUF using `llama.cpp`'s `convert_hf_to_gguf.py` and quantize to `Q4_K_M`:
   ```bash
   python /path/to/llama.cpp/convert_hf_to_gguf.py merged_model/qwen3-1.7b-finetuned \
     --outfile qwen3-1.7b-finetuned-f16.gguf --outtype f16
   /path/to/llama.cpp/build/bin/llama-quantize \
     qwen3-1.7b-finetuned-f16.gguf qwen3-1.7b-finetuned-q4_k_m.gguf Q4_K_M
   ```
2. Run directly with `llama-cli` or import into `Ollama` using a `Modelfile`:
   ```dockerfile
   FROM ./qwen3-1.7b-finetuned-q4_k_m.gguf
   ```
   ```bash
   ollama create qwen3-1.7b-custom -f Modelfile
   ollama run qwen3-1.7b-custom
   ```

---

## Opening This Project in Your IDE (Remote-SSH)

Because `z440` is configured in your Mac's `~/.ssh/config`, you can open this folder remotely in **Antigravity IDE** (or VS Code):

1. Open the Command Palette (`Cmd + Shift + P`).
2. Run **`Remote-SSH: Connect to Host...`** and select **`z440`**.
3. Click **Open Folder** and enter `/home/gautam/model_training`.
4. Select `/home/gautam/model_training/.venv/bin/python` as the Python interpreter if prompted.
