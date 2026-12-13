#!/usr/bin/env python3
"""CPU-optimized LoRA fine-tuning script for Qwen3-1.7B (and other 1B-2B causal LMs).

Designed for CPU-only workstations such as Intel Xeon (AVX2/FMA) with 16-32+ GB RAM.
Uses PyTorch CPU + Hugging Face transformers + PEFT (LoRA) + TRL (SFTTrainer).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

def _configure_env_thread_early(argv : list[str] | None = None) -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--num-threads", type=int, default=min(14, os.cpu_count() or 4))
    known, _ = pre.parse_known_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", str(known.num_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(known.num_threads))
    # Prevent Rust tokenizer worker pools from competing with PyTorch's OpenMP threads.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

if __name__ == '__main__':
    _configure_env_thread_early()

# Import the torch after setting up the thread
from datasets import Dataset, load_dataset
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen3-1.7B (or another small causal LM) with LoRA on CPU."
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="Qwen/Qwen3-1.7B",
        help=(
            "Hugging Face model ID or local path. Default: Qwen/Qwen3-1.7B "
            "(ungated, Apache 2.0). Also works with Qwen/Qwen3-0.6B or "
            "meta-llama/Llama-3.2-1B-Instruct (gated)."
        ),
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/sample_train.jsonl",
        help="Path to a local .jsonl/.json file or a Hugging Face Hub dataset name.",
    )
    parser.add_argument(
        "--dataset-split",
        type=str,
        default="train",
        help="Dataset split to use when loading from Hugging Face Hub (default: train).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Optional cap on number of training examples (0 = use full dataset).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/qwen3-1.7b-lora",
        help="Directory where the trained LoRA adapter and tokenizer will be saved.",
    )
    parser.add_argument(
        "--epochs",
        type=float,
        default=3.0,
        help="Number of training epochs (ignored if --max-steps > 0).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Maximum optimizer steps (-1 = train for --epochs). Useful for quick CPU tests.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Per-device micro-batch size (default: 1 for low CPU RAM usage).",
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=4,
        help="Gradient accumulation steps (effective batch size = batch_size * grad_accum).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-4,
        help="Peak learning rate (default: 2e-4).",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=2,
        help="Number of learning rate warmup steps (default: 2).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=256,
        help="Max sequence length in tokens (default: 256; increase to 512/1024 if needed).",
    )
    parser.add_argument(
        "--lora-r",
        type=int,
        default=8,
        help="LoRA rank r (default: 8).",
    )
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=16,
        help="LoRA scaling factor alpha (default: 16).",
    )
    parser.add_argument(
        "--lora-dropout",
        type=float,
        default=0.05,
        help="LoRA dropout probability (default: 0.05).",
    )
    parser.add_argument(
        "--target-modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj",
        help=(
            "Comma-separated linear layer names for LoRA. Default targets attention projections "
            "for faster CPU training. Add gate_proj,up_proj,down_proj for higher capacity."
        ),
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["float32", "bfloat16"],
        default="float32",
        help=(
            "Model precision on CPU. Default float32 is faster on older x86 CPUs without "
            "native AVX512-BF16/AMX (like Xeon E5 v4). Use bfloat16 to halve model RAM."
        ),
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help=(
            "Enable Qwen3 thinking mode in chat template formatting during training "
            "(default: disabled for standard non-thinking instruction fine-tuning)."
        ),
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=min(14, os.cpu_count() or 4),
        help=(
            "PyTorch intra-op CPU threads (default: 14, matching physical cores on Xeon E5-2680 v4)."
        ),
    )
    parser.add_argument(
        "--no-gradient-checkpointing",
        action="store_true",
        help="Disable gradient checkpointing (faster, but uses more RAM).",
    )
    parser.add_argument(
        "--logging-steps",
        type=int,
        default=1,
        help="Log training metrics every N steps (default: 1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    return parser.parse_args()

def load_raw_dataset(dataset_arg: str, split: str, max_samples: int) -> Dataset:
    local_path = Path(dataset_arg)
    if local_path.exists():
        ds = load_dataset("json", data_files=str(local_path), split="train")
    else:
        ds = load_dataset(dataset_arg, split=split)

    if max_samples > 0 and len(ds) > max_samples:
        ds = ds.select(range(max_samples))
    return ds


def format_messages_fallback(messages: list[dict[str, str]], eos_token: str) -> str:
    lines: list[str] = []
    for msg in messages:
        role = msg.get("role", "user").strip().capitalize()
        content = msg.get("content", "").strip()
        lines.append(f"### {role}:\n{content}")
    return "\n\n".join(lines) + (eos_token or "")


def apply_chat_template_safe(
    tokenizer: AutoTokenizer,
    messages: list[dict[str, str]],
    enable_thinking: bool,
) -> str:
    # It return the chat_template.jinja string as tokenize=False and return_t
    # add_generation_prompt=True means it will add the <|assistant|> token at the end of the chat template.
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def prepare_text_dataset(
    ds: Dataset, tokenizer: AutoTokenizer, enable_thinking: bool
) -> Dataset:
    """Normalize messages / Alpaca instruction / raw text datasets into a single `text` column."""
    columns = set(ds.column_names)
    has_chat_template = bool(getattr(tokenizer, "chat_template", None))
    eos_token = tokenizer.eos_token or ""

    def to_text(example: dict) -> dict[str, str]:
        if "messages" in columns and example.get("messages"):
            messages = example["messages"]
            prompt = messages[:-1]
            completion = messages[-1]
            if has_chat_template:
                text1 = apply_chat_template_safe(tokenizer, prompt, enable_thinking)
            else:
                text1 = format_messages_fallback(messages, eos_token)
            text2 = completion["content"] + (eos_token or "")
            print("PROMPT: ", text1)
            print("COMPLETION: ", text2)
            return {"prompt": text1, "completion": text2}

        # Currently this is not used to build the training samples
        if "instruction" in columns and "output" in columns:
            user_prompt = str(example["instruction"]).strip()
            extra_input = str(example.get("input") or "").strip()
            if extra_input:
                user_prompt = f"{user_prompt}\n\nInput:\n{extra_input}"
            messages = [
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": str(example["output"]).strip()},
            ]
            if has_chat_template:
                text = apply_chat_template_safe(tokenizer, messages, enable_thinking)
            else:
                text = format_messages_fallback(messages, eos_token)
            return {"text": text}

        if "text" in columns:
            text = str(example["text"])
            if eos_token and not text.endswith(eos_token):
                text += eos_token
            return {"text": text}

        raise ValueError(
            f"Unsupported dataset columns: {sorted(columns)}. "
            "Expected one of: 'messages', ('instruction' + 'output'), or 'text'."
        )

    return ds.map(to_text, remove_columns=list(columns))


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.num_threads)

    # Broadwell Xeon lacks AVX512-BF16/AMX, so FP32 runs faster than emulated BF16 on AVX2/FMA.
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    use_grad_ckpt = not args.no_gradient_checkpointing
    # Default attention-only targets keep CPU backward FLOPs and optimizer state small.
    target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]

    print("=== CPU LoRA Fine-Tuning Configuration ===")
    print(f"Model ID              : {args.model_id}")
    print(f"Dataset               : {args.dataset}")
    print(f"Output Dir            : {args.output_dir}")
    print(f"CPU Threads           : {torch.get_num_threads()} (logical CPUs: {os.cpu_count()})")
    print(f"Precision             : {args.dtype}")
    print(f"Thinking Mode         : {args.enable_thinking}")
    print(f"LoRA Config           : r={args.lora_r}, alpha={args.lora_alpha}, targets={target_modules}")
    print(f"Max Seq Length        : {args.max_length}")
    print(f"Batch / Grad Accum    : {args.batch_size} / {args.grad_accum}")
    print(f"Gradient Checkpointing: {use_grad_ckpt}")
    print("==========================================")

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        # Causal LM SFT expects right-padding so labels stay aligned with token positions.
        tokenizer.padding_side = "right"

        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            dtype=dtype,
            low_cpu_mem_usage=True,
        )
    except (GatedRepoError, RepositoryNotFoundError, HfHubHTTPError) as exc:
        print(f"\n[ERROR] Failed to load model '{args.model_id}': {exc}", file=sys.stderr)
        print(
            "\nIf you are loading a gated repository:\n"
            "  1. Accept the model license on Hugging Face\n"
            "  2. Authenticate on this machine: .venv/bin/hf auth login (or export HF_TOKEN=hf_...)\n"
            "  3. Or use the default ungated model: --model-id Qwen/Qwen3-1.7B\n",
            file=sys.stderr,
        )
        sys.exit(1)

    if use_grad_ckpt:
        # KV caching conflicts with activation recomputation during gradient checkpointing.
        model.config.use_cache = False

    raw_ds = load_raw_dataset(args.dataset, args.dataset_split, args.max_samples)
    train_ds = prepare_text_dataset(raw_ds, tokenizer, args.enable_thinking)
    print(f"Loaded {len(train_ds)} training examples.")

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    sft_kwargs = dict(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type="cosine",
        max_length=args.max_length,
        packing=False,
        use_cpu=True,
        fp16=False,
        bf16=(args.dtype == "bfloat16"),
        gradient_checkpointing=use_grad_ckpt,
        # Page-locked host memory only accelerates CPU->GPU DMA and wastes RAM on CPU-only runs.
        dataloader_pin_memory=False,
        logging_steps=args.logging_steps,
        save_strategy="steps" if args.max_steps > 0 else "epoch",
        save_steps=max(1, args.max_steps) if args.max_steps > 0 else 500,
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
    )

    # Use the assitant reply to compute the loss
    if {"prompt", "completion"}.issubset(set(train_ds.column_names)):
        # Setting the dataset text field to completion is not right as model
        # model will only take the completion and ignore the prompt field
        sft_kwargs["completion_only_loss"] = True
    else:
        sft_kwargs["dataset_text_field"] = "text"
        sft_kwargs["completion_only_loss"] = False

    if use_grad_ckpt:
        # Non-reentrant checkpointing ensures gradients flow into LoRA layers when base weights are frozen.
        sft_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    sft_config = SFTConfig(**sft_kwargs)

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    if hasattr(trainer.model, "print_trainable_parameters"):
        trainer.model.print_trainable_parameters()

    start_time = time.perf_counter()
    trainer.train()
    elapsed = time.perf_counter() - start_time

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_path))
    tokenizer.save_pretrained(str(output_path))

    print(f"\nTraining complete in {elapsed:.1f}s.")
    print(f"LoRA adapter & tokenizer saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
