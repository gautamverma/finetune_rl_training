#!/usr/bin/env python3
"""Run CPU inference on Qwen3-1.7B (or another base model) and/or a trained LoRA adapter."""

from __future__ import annotations

import argparse
import os
import time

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
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test CPU inference with Qwen3-1.7B and an optional LoRA adapter."
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="Qwen/Qwen3-1.7B",
        help="Base Hugging Face model ID or local merged model directory (default: Qwen/Qwen3-1.7B).",
    )
    parser.add_argument(
        "--adapter-dir",
        type=str,
        default="",
        help="Path to trained LoRA adapter directory (e.g. outputs/qwen3-1.7b-lora).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="",
        help="Single prompt to run. Omit to enter interactive chat mode.",
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        default="You are a concise, accurate Linux and ML infrastructure assistant.",
        help="System prompt used when formatting chat messages.",
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help=(
            "Enable Qwen3 <think>...</think> reasoning output (default: disabled for faster "
            "direct responses on CPU)."
        ),
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="When --adapter-dir is set, generate both base and fine-tuned responses side by side.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Maximum tokens to generate per response (default: 128).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature (0.0 = greedy decoding; default: 0.2).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["float32", "bfloat16"],
        default="float32",
        help="Model precision on CPU (default: float32).",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=min(14, os.cpu_count() or 4),
        help="PyTorch CPU threads (default: 14).",
    )
    return parser.parse_args()


def build_prompt_text(
    tokenizer: AutoTokenizer,
    system_prompt: str,
    user_prompt: str,
    enable_thinking: bool,
    messages_so_far: list[dict]
) -> str:
    if messages_so_far:
        messages = messages_so_far
    else:
        messages = []
        if system_prompt:
            messages.append([{"role": "system", "content": system_prompt}])
        messages.append([{"role": "user", "content": user_prompt}])
    print("messages: ", messages)
    if getattr(tokenizer, "chat_template", None):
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

    parts = [f"### {m['role'].capitalize()}:\n{m['content']}" for m in messages]
    return "\n\n".join(parts) + "\n\n### Assistant:\n"


def generate_once(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt_text: str,
    max_new_tokens: int,
    temperature: float,
) -> tuple[str, int, float]:
    inputs = tokenizer(prompt_text, return_tensors="pt")
    input_len = inputs["input_ids"].shape[1]

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    if temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
    else:
        gen_kwargs.update(do_sample=False)

    start = time.perf_counter()
    # inference_mode disables autograd and version tracking for lower CPU latency and RAM.
    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)
    elapsed = time.perf_counter() - start

    new_tokens = output_ids[0][input_len:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return text, int(new_tokens.shape[0]), elapsed


def run_prompt(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    args: argparse.Namespace,
    user_prompt: str,
    has_adapter: bool,
    user_history: list[dict],
) -> None:
    prompt_text = build_prompt_text(
        tokenizer, args.system_prompt, user_prompt, args.enable_thinking, user_history
    )

    if args.compare and has_adapter:
        # Temporarily bypass LoRA weights to benchmark the base model without loading a second 7 GB copy.
        with model.disable_adapter():
            base_text, base_n, base_t = generate_once(
                model, tokenizer, prompt_text, args.max_new_tokens, args.temperature
            )
        print(f"\n[Base Model] ({base_n} tokens in {base_t:.2f}s, {base_n / max(base_t, 1e-6):.2f} tok/s)")
        print(base_text)

    text, n_tok, elapsed = generate_once(
        model, tokenizer, prompt_text, args.max_new_tokens, args.temperature
    )
    label = "Fine-Tuned (LoRA)" if has_adapter else "Model"
    print(f"\n[{label}] ({n_tok} tokens in {elapsed:.2f}s, {n_tok / max(elapsed, 1e-6):.2f} tok/s)")
    user_history.append({"role": "assistant", "content": text})
    print(text)


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.num_threads)

    # FP32 avoids slow emulated BF16 on Broadwell Xeon (AVX2/FMA only, no AVX512-BF16/AMX).
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    print(
        f"Loading model '{args.model_id}' on CPU "
        f"({args.dtype}, {torch.get_num_threads()} threads, thinking={args.enable_thinking})..."
    )

    # Prefer adapter_dir so any tokenizer or chat-template updates saved during training are reused.
    tokenizer_source = args.adapter_dir if args.adapter_dir else args.model_id
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=dtype,
        low_cpu_mem_usage=True,
    )

    has_adapter = bool(args.adapter_dir)
    if has_adapter:
        print(f"Loading LoRA adapter from '{args.adapter_dir}'...")
        model = PeftModel.from_pretrained(model, args.adapter_dir)
    model.eval()

    if args.prompt:
        run_prompt(model, tokenizer, args, args.prompt, has_adapter)
        return

    print("\nInteractive CPU inference ready. Type 'exit' or 'quit' to stop.")
    # Start the user history with system prompt to avoid re-setting it in every turn
    user_history: list[dict] = [{"role": "system", "content": "You are a concise, accurate Linux and ML infrastructure assistant."}]
    while True:
        try:
            user_prompt = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not user_prompt or user_prompt.lower() in {"exit", "quit"}:
            break
        user_history.append({"role": "user", "content": user_prompt})
        run_prompt(model, tokenizer, args, user_prompt, has_adapter, user_history)


if __name__ == "__main__":
    main()
