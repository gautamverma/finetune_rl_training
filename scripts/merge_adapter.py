#!/usr/bin/env python3
"""Merge a trained LoRA adapter into Qwen3-1.7B (or another base model) on CPU.

Produces a standalone Hugging Face model directory (safetensors) that can be
used directly for inference or converted to GGUF for fast 4-bit CPU serving
with llama.cpp or Ollama.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge a LoRA adapter into its base model on CPU."
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="Qwen/Qwen3-1.7B",
        help="Base Hugging Face model ID or local path (default: Qwen/Qwen3-1.7B).",
    )
    parser.add_argument(
        "--adapter-dir",
        type=str,
        default="outputs/qwen3-1.7b-lora",
        help="Path to the trained LoRA adapter directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="merged_model/qwen3-1.7b-finetuned",
        help="Destination directory for the merged standalone model.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["float16", "bfloat16", "float32"],
        default="float16",
        help="Output weight dtype for the saved merged model (default: float16, ~3.4 GB on disk).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    save_dtype = dtype_map[args.dtype]

    print(f"Loading base model '{args.model_id}' on CPU...")
    # Load in FP32 so W + (alpha/r) * (B @ A) merges without FP16 rounding loss.
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir)

    print(f"Loading LoRA adapter from '{args.adapter_dir}'...")
    peft_model = PeftModel.from_pretrained(base_model, args.adapter_dir)

    print("Merging adapter weights into base model...")
    merged_model = peft_model.merge_and_unload()
    if save_dtype != torch.float32:
        # Downcast only after merging to halve disk footprint (~3.4 GB FP16) for GGUF conversion.
        merged_model = merged_model.to(dtype=save_dtype)

    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(out_path), safe_serialization=True)
    tokenizer.save_pretrained(str(out_path))

    print(f"\nMerged standalone model saved to: {out_path.resolve()} ({args.dtype})")
    print("You can now load it directly with scripts/infer.py or convert it to GGUF for llama.cpp/Ollama.")


if __name__ == "__main__":
    main()
