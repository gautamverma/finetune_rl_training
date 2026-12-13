# 90-Day Small-Model Post-Training Handbook

**North Star:** Self-host a 0.5B–8B model on 1–2 narrow business tasks that hits **>= 90% of a frontier LLM's score** on a fixed held-out test set at a **lower cost per 1,000 requests**.  
**Primary Task Track:** Support-ticket triage & structured routing to JSON (optional second track: invoice field extraction to JSON).  
**Hardware & Budget:** CPU now (`z440`: 14-core Xeon E5-2680 v4, AVX2/FMA, 31 GiB RAM) + `~$100` spot L4/A10G GPU budget later (~100–200 GPU-hours).  
**Verified Installed Stack:** `torch 2.14.1+cpu`, `transformers 5.20.2`, `peft 0.21.3`, `trl 1.14.2`, `datasets 5.2.0`.

> **API gotcha on CPU:** In `transformers 5.20.2` + `trl 1.14.2`, every TRL config (`SFTConfig`, `DPOConfig`, `KTOConfig`, `GRPOConfig`) requires `use_cpu=True` on a CPU-only machine or `__post_init__` raises a `ValueError`. Also `transformers 5.20.2` uses `dtype=` (not `torch_dtype=`), and `trl 1.14.2` uses `processing_class=` and `max_length=` (not `tokenizer=` / `max_seq_length=`).

---

## P0: Foundations (Days 1–7)

### Week 1 (Days 1–7) — Tokenization, LoRA Math, CPU Budgeting & Toolkit Fixes `[CPU-OK]`

- **Goal:** Understand every byte of RAM and every token flowing through `train_lora.py`, `infer.py`, and `merge_adapter.py`, and fix all 6 known limitations in [CODE_GUIDE.md](CODE_GUIDE.md).
- **Concept:**
  - Models see integer token IDs formatted by a Jinja `chat_template`; a wrong template silently destroys instruction following.
  - LoRA replaces weight update $\Delta W$ with $\frac{\alpha}{r} B A$ where $A \in \mathbb{R}^{r \times d_{\text{in}}}$, $B \in \mathbb{R}^{d_{\text{out}} \times r}$; targeting attention (`q/k/v/o_proj`) trains <0.5% of params, while adding MLP (`gate/up/down_proj`) roughly triples adapter capacity and compute.
  - CPU RAM math for a $P$-billion param model: FP32 weights $\approx 4P$ GB (`Qwen3-1.7B` $\approx 6.9$ GB), BF16 $\approx 2P$ GB; AdamW optimizer states only apply to trainable LoRA params (~12 bytes/param), so activations dominate training RAM (mitigated by `batch_size=1`, `max_length=256`, and `gradient_checkpointing`).
  - Loss curves: initial cross-entropy near 2–8 should drop smoothly; spikes signal too-high LR, flat lines signal frozen/masked labels or LR=0 warmup traps.
- **Hands-On Exercise in This Repo:**
  1. Inspect token counts and `chat_template.jinja` on `data/sample_train.jsonl` with a one-liner in `.venv/bin/python`; verify `enable_thinking=False` vs `True`.
  2. Calculate trainable parameter counts for `r=4, 8, 16` and attention-only vs attention+MLP using `peft.LoraConfig`.
  3. Fix all 6 limitations listed in [CODE_GUIDE.md](CODE_GUIDE.md):
     - Assistant/completion-only loss (`completion_only_loss=True` on prompt/completion columns, or `{% generation %}` chat-template patch + `assistant_only_loss=True`).
     - Multi-turn history + `/reset` in `scripts/infer.py`.
     - Set `OMP_NUM_THREADS`/`MKL_NUM_THREADS` before `import torch`.
     - Add `transformers.set_seed(args.seed)`, `SFTConfig(data_seed=args.seed)`, and `--seed` in `scripts/infer.py`.
     - Replace hardcoded `report_to="none"` with `--report-to` + JSONL metric logging.
     - Add `tests/` with `pytest` unit tests for dataset normalization, chat templates, and CLI flags.
  4. Run a 5-step smoke test on `Qwen/Qwen3-1.7B` and record peak RSS (`free -h`) and sec/step.
- **Deliverable Artifact:** Hardened `scripts/`, passing `tests/`, and `notes/p0_cpu_profile.md` (RAM + sec/step table for `r=8`, FP32 vs BF16, grad checkpointing on/off).
- **Done When:** `pytest` passes 100%; two seeded `infer.py --temperature 0.2 --seed 42` runs produce byte-identical output; assistant-only loss prints zero gradient weight on system/user tokens; peak RSS is measured and <= 16 GiB.
- **Common Failure to Watch For:** Passing `SFTConfig(assistant_only_loss=True)` on `Qwen/Qwen3-1.7B`'s default template crashes in `trl 1.14.2` because `chat_template.jinja` lacks `{% generation %}` blocks—use prompt/completion columns + `completion_only_loss=True` or patch the template explicitly.

---

## P1: Evaluation FIRST (Days 8–20)

### Week 2 (Days 8–14) — Task Lock-In, Schema & Held-Out Golden Set `[CPU-OK]`

- **Goal:** Lock one narrow business task, freeze its output contract, and hand-verify a held-out golden test set before training any model.
- **Concept:**
  - Fine-tuning without a frozen eval set optimizes vibes instead of business accuracy. Pick tasks with deterministic sub-metrics (schema, enums, routing flags) plus a narrow free-text field if needed.
  - **3 Candidate Business Tasks:**
    1. **Support-ticket triage to JSON *(Recommended primary)***: raw ticket -> `{"category", "priority", "needs_escalation", "summary", "draft_reply"}`. Exercises SFT, RAG/RAFT (policies), DPO/KTO (tone), GRPO (verifiable JSON/enums), and cascade (`needs_escalation`).
    2. **Invoice field extraction to JSON *(Optional 2nd task)***: OCR text -> `{"vendor", "invoice_no", "date", "line_items", "subtotal", "tax", "total", "currency"}`. Strongest verifiable arithmetic rewards; weaker fit for RAG/tone.
    3. **Domain FAQ with citations**: question + KB chunks -> grounded answer with `[doc_id]` or `"escalate"`. Strongest for RAG/RAFT; fuzzier for GRPO.
  - Golden sets need 150–250 realistic, edge-case-heavy examples (ambiguous intent, angry tone, missing info, prompt injection) that **never** enter training or prompt tuning.
- **Hands-On Exercise in This Repo:**
  1. Define the JSON schema (`eval/schema.json`) and labeling guide (`eval/rubric.md`) for Support-Ticket Triage (5–8 categories, 4 priorities, boolean `needs_escalation`, <=2-sentence `summary`, concise `draft_reply`).
  2. Build `data/golden_test.jsonl` (150–200 hand-reviewed examples) and `data/dev_val.jsonl` (50 examples) from public support datasets or manually edited realistic tickets; commit a SHA-256 hash so the golden set stays frozen.
- **Deliverable Artifact:** `eval/schema.json`, `eval/rubric.md`, `data/golden_test.jsonl` (frozen), `data/dev_val.jsonl`.
- **Done When:** 100% of `golden_test.jsonl` validates against `eval/schema.json`; every category and `needs_escalation=True/False` has >=15 examples; no duplicate tickets exist between `dev_val` and `golden_test`.
- **Common Failure to Watch For:** Leaking edge cases you just inspected on `golden_test.jsonl` into your prompt instructions or training templates—do all error-driven prompt iteration on `dev_val.jsonl` only.

### Week 3 (Days 15–20) — Eval Harness, LLM-as-Judge & Baseline Scoreboard `[CPU-OK]`

- **Goal:** Build a single-command evaluator and record the 3 baselines you must beat (base model, few-shot prompted base model, and frontier model).
- **Concept:**
  - Split grading into **deterministic metrics** (JSON parse rate, schema validity, enum exact match, macro-F1, escalation recall) and **LLM-as-judge** (1–5 rubric on `draft_reply` helpfulness/policy tone).
  - LLM judges suffer from position bias, verbosity bias, and self-preference; calibrate your judge against 30 human-scored examples and verify >=80% agreement before trusting it.
  - Always measure **prompted base** first—many "fine-tuning wins" disappear once the base model gets 3 good few-shot examples and a clear schema.
- **Hands-On Exercise in This Repo:**
  1. Build `eval/run_eval.py` that reads predictions JSONL + `golden_test.jsonl` and outputs deterministic scores (`json_valid`, `schema_valid`, `category_f1`, `priority_acc`, `escalation_recall`, composite score) plus per-error slice dumps.
  2. Add an optional `--judge` mode implementing a 1–5 rubric on `draft_reply` (ask for cost approval before any paid frontier API calls; estimate token cost first—200 tickets x ~500 tokens is ~100k input tokens, usually <$1).
  3. Run and log 3 baselines on `golden_test.jsonl`:
     - `Qwen/Qwen3-1.7B` zero-shot (CPU via `scripts/infer.py` or quantized GGUF once comfortable).
     - `Qwen/Qwen3-1.7B` with your best few-shot prompt (tuned only on `dev_val.jsonl`).
     - Frontier baseline (Claude / GPT — **only after explicit cost approval**).
- **Deliverable Artifact:** `eval/run_eval.py`, `eval/judge.py`, and `eval/scoreboard.md` with the 3 baseline rows and your numeric **90%-of-frontier target**.
- **Done When:** One command produces deterministic metrics + composite score in <5s; judge agreement on 30 hand-graded replies is >=80% (within +/-1 point); baseline scoreboard clearly states the exact target score to beat.
- **Common Failure to Watch For:** Evaluating with `temperature > 0` without a fixed seed, causing 3–5% score jitter that hides real model gains—always use `temperature=0.0` (greedy) for evals.

---

## P2: Data and SFT (Days 21–40)

### Week 4 (Days 21–25) — Synthetic Distillation, ToS Compliance & Decontamination `[CPU-OK for curation | GPU-NEEDED or open-weight API for 2k teacher gen]`

- **Goal:** Create a clean, diverse, legally usable 2,000-example training set distilled from a stronger teacher model.
- **Concept:**
  - **Terms-of-Service Warning:** OpenAI's and Anthropic's standard terms prohibit using their model outputs to train competing models. For commercial SMB deployment, distill from **permissively licensed open-weight teachers** (e.g., `Qwen3-32B`, `DeepSeek-R1-Distill`, `Llama-3.3-70B` subject to its license, hosted via open-weight inference or your spot GPU budget), or generate synthetic inputs + human/programmatic labels. Never build a commercial training set on restricted API outputs.
  - Synthetic data quality beats raw volume: filter out invalid JSON, deduplicate near-identical tickets (MinHash / n-gram Jaccard >= 0.8), balance rare classes (especially escalations), and **decontaminate** against `golden_test.jsonl` (remove any train sample with high 8-gram overlap or cosine similarity >= 0.85 to test).
- **Hands-On Exercise in This Repo:**
  1. Write `scripts/filter_and_decontaminate.py` implementing: JSON schema filter, exact + near-duplicate removal, class distribution report, and `golden_test.jsonl` decontamination check.
  2. Generate 2,000 diverse synthetic training tickets + teacher labels (using an open-weight teacher model on spot GPU / approved open-weight endpoint, or programmatic templates + teacher drafts) and run them through your filter pipeline.
  3. Manually audit 50 random filtered rows and fix systematic teacher mistakes in the generation prompt before keeping the dataset.
- **Deliverable Artifact:** `scripts/filter_and_decontaminate.py`, `data/train_clean_2k.jsonl`, and `data/data_audit.md` (rejection rate, class counts, max similarity to golden set, 50-row audit error rate).
- **Done When:** 100% of `train_clean_2k.jsonl` passes schema validation; 0 train rows exceed decontamination threshold against `golden_test.jsonl`; human audit finds >=92% label accuracy on the 50-row sample.
- **Common Failure to Watch For:** Mode collapse in synthetic data (all tickets start with "Hi, I'm having an issue with...")—seed generation with persona/tone/length/channel grids (email, chat, terse mobile, multi-issue).

### Week 5 (Days 26–30) — Assistant-Only SFT & Data Scaling Curve `[CPU-OK for 100/500 | GPU-NEEDED for 2,000]`

- **Goal:** Measure how accuracy scales with data volume (100 vs 500 vs 2,000 examples) using assistant-only loss.
- **Concept:**
  - Data scaling curves tell you whether you are **data-limited** (score still climbing steeply from 500 -> 2,000) or **capacity/noise-limited** (plateaued by 500 examples—more noisy data won't help).
  - Assistant-only loss (`completion_only_loss=True` on `prompt`/`completion` datasets in `trl 1.14.2`) focuses 100% of LoRA capacity on generating the JSON output instead of memorizing ticket phrasing.
  - Check **train loss vs `dev_val` loss** every epoch; on 100–500 examples, 1.7B models overfit fast (often by epoch 3–4).
- **Hands-On Exercise in This Repo:**
  1. Create nested slices `train_100.jsonl`, `train_500.jsonl`, `train_2000.jsonl` (stratified by category/escalation).
  2. Run `scripts/train_lora.py` with assistant-only loss on `100` and `500` (`CPU-OK` on `Qwen3-1.7B` or `Qwen3-0.6B` with `--max-length 384`, or spot L4 for speed) and `2,000` (`GPU-NEEDED`: ~10–15 min on a spot L4, ~$0.15).
  3. Evaluate all 3 checkpoints on `golden_test.jsonl` and plot score + JSON validity vs dataset size.
- **Deliverable Artifact:** `eval/scaling_curve.csv` + plot + updated `eval/scoreboard.md`.
- **Done When:** All 3 scaling points are evaluated on the identical frozen golden set, assistant-only loss beats full-sequence loss on the 500-example slice, and you write a 5-line diagnosis of whether you are data-limited or label-quality-limited.
- **Common Failure to Watch For:** Comparing runs trained for different total optimizer steps instead of matching epochs or early-stopping on `dev_val` loss—always pick each slice's best `dev_val` checkpoint.

> ### DAY 30 EXIT CHECKPOINT (Go / No-Go Gate)
> You are ready to proceed past Day 30 when ALL of the following are true:
> 1. **Toolkit hardened:** All 6 limitations in [CODE_GUIDE.md](CODE_GUIDE.md) are fixed and `pytest` passes.
> 2. **Eval frozen:** `data/golden_test.jsonl` (150+ verified rows) has deterministic metrics + calibrated LLM-judge + all 3 baselines logged.
> 3. **First SFT win:** Your best SFT LoRA adapter on `Qwen3-1.7B` beats the few-shot prompted base model by **>= 10 percentage points** on the composite metric and hits **>= 95% JSON schema validity**.
> 4. **If not met:** Do NOT move to RL or RAG yet—inspect your top 30 golden errors (via `dev_val`) and fix data quality, schema ambiguity, or chat-template bugs first.

### Week 6 (Days 31–40) — LoRA vs QLoRA vs DoRA, Sweeps & Catastrophic Forgetting `[GPU-NEEDED | CPU-OK for small DoRA test]`

- **Goal:** Optimize parameter-efficient adapter architecture and verify your fine-tune didn't break general capabilities.
- **Concept:**
  - **LoRA vs QLoRA vs DoRA:** Standard LoRA trains adapters over BF16/FP32 weights; **QLoRA** quantizes the frozen base to 4-bit NF4 via `transformers.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)` + `peft.prepare_model_for_kbit_training()` (requires CUDA GPU, unlocks 7B–8B models on a single 24 GB L4/A10G); **DoRA** (`peft.LoraConfig(use_dora=True)`) decomposes weights into magnitude + direction, often narrowing the gap to full fine-tuning at low rank.
  - **Hyperparameter levers that actually matter:** `lr` (`5e-5` to `3e-4`), `target_modules` (attention-only vs all-linear `q/k/v/o/gate/up/down_proj`), rank `r` (`8, 16, 32`) with `use_rslora=True` for higher ranks, and epochs.
  - **Catastrophic forgetting:** Narrow JSON SFT can ruin general instruction following; LoRA forgets less than full FT, and mixing 5–10% general chat replay data preserves versatility.
- **Hands-On Exercise in This Repo:**
  1. On a spot L4/A10G (`GPU-NEEDED`, ~$2–$5 total), run a structured 8–10 run sweep on `train_2000.jsonl`:
     - `r ∈ {8, 16, 32}`, `target_modules ∈ {attn, all-linear}`, `lr ∈ {1e-4, 2e-4}`, `LoRA` vs `DoRA (use_dora=True)` on `Qwen3-1.7B`, plus one `QLoRA` run on a 4B–8B model (e.g., `Qwen/Qwen3-4B` or `Qwen3-8B` — ask before downloading >4 GB locally; keep on ephemeral GPU instance).
  2. Run a 25-prompt general-capability sanity set (basic reasoning, summarization, refusal) before and after SFT to measure forgetting; test 5% general-chat replay if forgetting > 10%.
- **Deliverable Artifact:** `eval/p2_sweep_results.md` (table of configs, `dev_val` loss, golden score, forgetting score, GPU cost).
- **Done When:** Best SFT checkpoint is selected via `dev_val`, reaches **>= 80–85% of the frontier baseline**, and retains >= 90% on the 25-prompt forgetting sanity check.
- **Common Failure to Watch For:** Installing `bitsandbytes` on CPU expecting QLoRA speedups—4-bit NF4 QLoRA is a CUDA GPU workflow; on CPU, stick to FP32/BF16 LoRA on <=1.7B models.

---

## P3: RAG Compared with Fine-Tuning (Days 41–50)

### Week 7 (Days 41–45) — Pure RAG vs Pure SFT on Changing Policies `[CPU-OK]`

- **Goal:** Prove empirically when retrieval beats fine-tuning and when fine-tuning beats retrieval.
- **Concept:**
  - **Rule of thumb:** Fine-tuning teaches *form, style, routing rules, and domain jargon*; **RAG** supplies *mutable facts* (current refund windows, SLA tiers, pricing, active outages). Baking mutable facts into weights causes stale hallucinations the day a policy changes.
  - Start with simple, fast CPU retrieval: BM25 (`rank_bm25`) or lightweight dense embeddings (`bge-small` / `all-MiniLM`) returning top-3 chunks (~300 tokens). Always measure retrieval **Recall@3** separately from generation accuracy.
- **Hands-On Exercise in This Repo:**
  1. Create a 20-document synthetic company policy KB (`data/policies/*.md`: refunds, billing tiers, escalation SLAs, outage notices) and add a 50-ticket policy-dependent slice (`data/golden_policy.jsonl`), including 10 tickets where a policy was *updated* after SFT.
  2. Build `scripts/rag_infer.py` (BM25 + top-k chunk injection into the prompt).
  3. Compare on `golden_policy.jsonl`: (a) SFT-only (no retrieval), (b) Base + RAG, (c) SFT + RAG.
- **Deliverable Artifact:** `data/policies/`, `scripts/rag_infer.py`, and `eval/p3_rag_vs_sft.md` (Recall@3 + accuracy table across unchanged vs updated policies).
- **Done When:** Retrieval Recall@3 >= 90%; you have side-by-side numbers showing SFT-only failing on updated policies while RAG+SFT handles both format and fresh facts.
- **Common Failure to Watch For:** Blaming the LLM when retrieval failed—always log whether the gold policy chunk was actually in the top-3 retrieved context before inspecting generation errors.

### Week 8 (Days 46–50) — RAFT-Style Retrieval-Augmented Fine-Tuning `[CPU-OK for 1.7B small slice | GPU-NEEDED for full 2k]`

- **Goal:** Train the model to use retrieved context faithfully while ignoring irrelevant distractor chunks.
- **Concept:**
  - Standard SFT models often break when handed noisy RAG context (either ignoring retrieved docs or hallucinating from distractors).
  - **RAFT** (Retrieval-Augmented Fine-Tuning) trains on `(question, oracle_doc + k distractor_docs) -> grounded answer with citations`, plus a percentage of examples with *no* oracle doc so the model learns when to abstain/escalate.
- **Hands-On Exercise in This Repo:**
  1. Build a RAFT training generator that pairs each ticket with 1 oracle policy chunk + 2 hard distractor chunks (80% of rows) or 3 distractors with `needs_escalation=true` (20% of rows).
  2. Fine-tune `Qwen3-1.7B` with `scripts/train_lora.py` on this RAFT dataset and benchmark against `SFT + RAG` on `golden_policy.jsonl` (especially on noisy/irrelevant retrieval cases).
- **Deliverable Artifact:** `scripts/build_raft_data.py`, RAFT adapter checkpoint, and A/B table in `eval/p3_rag_vs_sft.md`.
- **Done When:** RAFT beats plain `SFT + RAG` on policy faithfulness/citation accuracy by >= 5 points and reduces distractor-induced errors.
- **Common Failure to Watch For:** Always placing the oracle chunk first in training prompts—shuffle chunk order so the model doesn't learn positional shortcuts.

---

## P4: Preference Tuning and RL (Days 51–75)

### Week 9 (Days 51–60) — Preference Data, `DPOTrainer`, `KTOTrainer` & `ORPOTrainer` `[CPU-OK 2-step smoke | GPU-NEEDED full runs]`

- **Goal:** Align response quality, conciseness, and escalation safety using preference optimization—starting from your best SFT checkpoint.
- **Concept:**
  - SFT imitates good outputs but never explicitly penalizes plausible-looking bad outputs (e.g., polite hallucinated refunds, verbose replies, missed escalations).
  - **DPO (`trl.DPOTrainer`)** optimizes `(prompt, chosen, rejected)` pairs with KL control `beta` (default `0.1`, `loss_type=["sigmoid"]` in `trl 1.14.2`). With PEFT LoRA, pass `ref_model=None`—TRL disables the adapter internally to compute reference log-probs with zero extra model RAM.
  - **KTO (`trl.KTOTrainer`)** uses unpaired binary labels (`prompt`, `completion`, `label: True/False`)—ideal when production logs only have thumbs-up/down (`desirable_weight`, `undesirable_weight`).
  - **ORPO (`trl.experimental.orpo.ORPOTrainer` in `trl 1.14.2`)** merges SFT + odds-ratio preference penalty in one reference-free stage (note: experimental module in `trl 1.14.2`, emits `TRLExperimentalWarning`).
- **Hands-On Exercise in This Repo:**
  1. Generate 400–800 preference pairs from your SFT model's real failure modes on `dev_val` / training prompts: `chosen` = verified gold/teacher output, `rejected` = SFT error (wrong priority, missed escalation, invalid JSON, or bloated reply).
  2. Write `scripts/train_dpo.py` using `trl.DPOTrainer` + `trl.DPOConfig(beta=0.1, max_length=512, ...)` (verify 2-step smoke with `use_cpu=True`, then run full training on spot GPU).
  3. Run a controlled comparison on spot GPU (`GPU-NEEDED`, ~$3–$6): **DPO** vs **KTO** (unpaired version of same data) vs **ORPO** (`trl.experimental.orpo.ORPOTrainer` from base model).
- **Deliverable Artifact:** `scripts/train_dpo.py`, `scripts/train_kto.py`, `data/prefs_triage.jsonl`, and `eval/p4_preference_compare.md`.
- **Done When:** DPO/KTO improves `draft_reply` rubric score and escalation recall over SFT without dropping JSON validity, and you inspect `rewards/margins` (rising) and `rewards/accuracies` (>0.75 on eval).
- **Common Failure to Watch For:** Off-policy preference pairs where `rejected` is trivially bad or from an unrelated model—always sample at least half of `rejected` completions from your own SFT model so gradients fix real errors.

> ### DAY 60 EXIT CHECKPOINT (Go / No-Go Gate)
> You are ready to proceed into online RL (GRPO) and serving when ALL of the following are true:
> 1. **Strong SFT + RAG/RAFT + Preference baseline:** You have a reproducible checkpoint with documented scores across P2, P3, and DPO/KTO.
> 2. **Clear failure gap identified:** You have categorized the remaining gap to the frontier model into *verifiable errors* (schema, enum, routing logic -> GRPO target) vs *knowledge/capacity errors* (needs RAG or bigger 4B–8B base).
> 3. **GPU spend disciplined:** Cumulative spot GPU spend so far is <= $35 of your ~$100 budget, leaving >= $65 for GRPO and serving benchmarks.

### Week 10 (Days 61–68) — Verifiable Rewards & `GRPOTrainer` `[GPU-NEEDED]`

- **Goal:** Use online RL with deterministic Python verifiers (`trl.GRPOTrainer`) to push structured-output accuracy and routing correctness past SFT/DPO.
- **Concept:**
  - **GRPO** eliminates PPO's critic network by sampling a group of `G` completions per prompt (`num_generations=8` default in `trl 1.14.2`), scoring each with verifiable Python functions, and normalizing advantages within the group (`scale_rewards="group"`).
  - **Verified `trl 1.14.2` details:** `GRPOConfig` defaults to `loss_type="dapo"`, `beta=0.0` (no KL penalty unless you set `beta > 0`!), `epsilon=0.2`, `max_completion_length=512`. Custom Python reward callables receive `reward_func(prompts=..., completions=..., completion_ids=..., **dataset_columns)` and return `list[float | None]`.
  - Keep rewards **dense and shaped** so the model gets partial credit early: e.g., `+0.2` valid JSON, `+0.2` valid schema keys/types, `+0.3` exact `category` + `priority`, `+0.3` exact `needs_escalation` (with `-0.5` penalty for missed high-priority escalation).
- **Hands-On Exercise in This Repo:**
  1. Write `scripts/rewards_triage.py` with modular, unit-tested reward functions (`json_valid_reward`, `schema_reward`, `routing_accuracy_reward`, `conciseness_reward`) + `tests/test_rewards.py`.
  2. Write `scripts/train_grpo.py` starting from your SFT checkpoint with `trl.GRPOTrainer` and `GRPOConfig(num_generations=4, max_completion_length=256, beta=0.04, log_completions=True, ...)`.
  3. Run a 2-step CPU sanity check (`use_cpu=True`, `num_generations=2`, tiny max tokens) to verify reward plumbing, then run 100–300 GRPO steps on a spot L4/A10G (`GPU-NEEDED`, ~$5–$15; enable `use_vllm=True` on GPU if vLLM is installed there for faster rollouts).
- **Deliverable Artifact:** `scripts/rewards_triage.py`, `tests/test_rewards.py`, `scripts/train_grpo.py`, and logged completion samples + reward curves.
- **Done When:** Reward unit tests pass; mean verifiable reward climbs cleanly on held-out `dev_val` prompts; golden JSON validity hits >= 98% and routing accuracy improves over SFT/DPO.
- **Common Failure to Watch For:** Zero reward variance within a group (all `G` completions score `0.0` or all `1.0`) produces zero gradient—inspect `reward_std` logs and filter prompts that are already 100% solved or impossible.

### Week 11 (Days 69–75) — Diagnosing RL Failure Modes: Reward Hacking, KL Drift & Length Bias `[GPU-NEEDED]`

- **Goal:** Detect and fix the three failure modes that break production RL runs.
- **Concept:**
  - **Reward hacking:** Model exploits loopholes in your verifier (e.g., outputting minimal empty strings `""` for `summary`/`draft_reply` to avoid penalties, or over-predicting `needs_escalation=true` if recall is over-weighted).
  - **KL drift:** Because `trl 1.14.2`'s `GRPOConfig` defaults to `beta=0.0`, unconstrained updates can corrupt fluency/tone while inflating verifiable score. Monitor KL divergence against the reference policy and tune `beta ∈ {0.01, 0.04, 0.1}`.
  - **Length bias:** Group-normalized RL can drift toward overly terse or bloated outputs depending on token-level vs sequence-level loss (`loss_type="dapo"` vs `"dr_grpo"` / `"grpo"`). Track mean completion length alongside reward.
- **Hands-On Exercise in This Repo:**
  1. Intentionally run a short diagnostic ablation on spot GPU (`GPU-NEEDED`, ~$5–$10): `beta=0.0` vs `beta=0.04`, and inspect `log_completions=True` dumps every 25 steps.
  2. Add an anti-hacking audit script (`eval/audit_rl.py`) checking: mean reply length, `needs_escalation` false-positive rate, empty/boilerplate `draft_reply` rate, and LLM-judge quality drop vs SFT.
  3. Patch `scripts/rewards_triage.py` with length/quality guards and run your clean final GRPO checkpoint.
- **Deliverable Artifact:** `eval/audit_rl.py`, `eval/p4_rl_diagnostics.md` (reward, KL, length curves + failure examples), and best aligned adapter.
- **Done When:** Final GRPO checkpoint improves or holds deterministic routing metrics **without** degrading LLM-judge `draft_reply` score or spiking escalation false positives (>15% FP rate).
- **Common Failure to Watch For:** Trusting the training reward curve alone—always cross-check RL checkpoints against the external LLM-judge and 20 hand-read completions before declaring victory.

---

## P5: Serving and Cost (Days 76–85)

### Week 12 (Days 76–85) — Merge, Quantize, Constrained Decoding & Unit Economics `[CPU-OK for GGUF/llama.cpp/Ollama | GPU-NEEDED for AWQ/vLLM]`

- **Goal:** Turn your best adapter into a fast, cheap, strictly schema-compliant server and measure exact cost per 1,000 requests vs frontier APIs.
- **Concept:**
  - **Merge & Quantize:** Use `scripts/merge_adapter.py` (FP32 merge -> FP16 export). For CPU serving, convert to GGUF (`Q8_0` ~1.8 GB, `Q4_K_M` ~1.1–1.3 GB) with `llama.cpp`; for GPU serving at high concurrency, quantize with **AWQ** (4-bit activation-aware) and serve with **vLLM** (PagedAttention + continuous batching).
  - **Never assume quantization is lossless:** Always re-run `eval/run_eval.py` on FP16 vs `Q8_0` vs `Q4_K_M` (and AWQ if GPU) to measure exact accuracy drop.
  - **Constrained decoding** (GBNF JSON grammar in `llama.cpp`, JSON schema `structured_outputs` in vLLM) guarantees 100% syntactic schema validity at inference time—use it as a seatbelt *on top of* fine-tuning (grammar fixes syntax, not wrong categories).
  - **Unit economics:** Cost per 1,000 requests = `(monthly server or GPU rental / monthly request capacity at target p95 latency) * 1000`, compared directly against frontier API token pricing at your real avg prompt + completion length.
- **Hands-On Exercise in This Repo:**
  1. Run `scripts/merge_adapter.py` on your best checkpoint (`CPU-OK`).
  2. Convert to GGUF (`F16`, `Q8_0`, `Q4_K_M`) with `llama.cpp` (`CPU-OK`), benchmark `tok/s`, TTFT, p50/p95 latency, and golden accuracy with and without GBNF JSON grammar.
  3. On a spot L4 (`GPU-NEEDED`, ~$2–$4 for 1–2 hrs), benchmark `vLLM` throughput (concurrency 1, 8, 32) on FP16 vs AWQ with structured JSON output.
  4. Build `eval/cost_model.md` comparing self-hosted CPU (`z440` / ~$40–$80/mo VPS), self-hosted GPU (spot/reserved L4), and frontier API at 10k, 100k, and 1M requests/month.
- **Deliverable Artifact:** Merged model + GGUF quant artifacts, `scripts/bench_serving.py`, and `eval/cost_model.md` (accuracy-drop + latency + cost/1k table).
- **Done When:** Quantization drop from FP16 to `Q4_K_M`/`Q8_0` is measured (target <= 1.5% drop); constrained decoding hits 100% JSON schema validity; unit economics proves lower cost/1,000 requests than frontier at target SMB volume.
- **Common Failure to Watch For:** Benchmarking single-request latency on CPU and extrapolating linearly to production concurrency—always test concurrent load and measure **p95** latency, not just average `tok/s`.

---

## P6: Production (Days 86–90)

### Week 13 (Days 86–90) — Cascade Router, Monitoring, CI Gates, Guardrails & Flywheel `[CPU-OK]`

- **Goal:** Wrap your self-hosted model in production reliability so it can safely serve a real small business.
- **Concept:**
  - **Confidence cascade (FrugalGPT / RouteLLM pattern):** Route 80–90% of routine tickets to your local 1.7B–4B model and escalate the hardest 10–20% (low token logprob margin on `category`/`priority`, `needs_escalation=true`, schema retry failure, or high-value VIP customer) to a frontier API. This often pushes blended accuracy from ~88% to >=95% while keeping blended cost 70–85% below pure frontier.
  - **Data flywheel:** Log every cascaded ticket + human agent edit -> strip PII -> run weekly batch audit -> add corrected rows to your SFT/DPO/GRPO datasets -> gate every new model with automated CI evals before promoting.
  - **Guardrails & PII:** Redact credit cards, SSNs, API keys, and emails *before* logging or sending to external fallback APIs; validate output schemas and forbid hallucinated URLs/refund promises.
- **Hands-On Exercise in This Repo:**
  1. Build `scripts/router_cascade.py` implementing local model + confidence threshold (mean logprob / entropy on enum tokens + `needs_escalation` trigger) -> mock/optional frontier fallback; sweep threshold on `golden_test.jsonl` to plot the **Pareto curve** (blended accuracy vs % escalated vs blended cost/1k).
  2. Add `scripts/pii_guard.py` (regex + entity redaction for emails/phones/cards/keys + output policy checks) and a CI eval gate script (`scripts/ci_eval_gate.py`) that exits non-zero if `schema_valid < 0.98`, `composite_score` drops >1.5%, or `escalation_recall` drops >2%.
  3. Document model/data versioning conventions (`manifest.json` storing dataset SHA-256, base model ID, git commit, hyperparameters, and golden score).
- **Deliverable Artifact:** `scripts/router_cascade.py`, `scripts/pii_guard.py`, `scripts/ci_eval_gate.py`, `docs/RUNBOOK.md`, and final Pareto cost/accuracy report.
- **Done When:** Cascade reaches **>= 90% of frontier score** (and ideally >= 95% blended) at significantly lower cost per 1,000 requests; `ci_eval_gate.py` catches an intentionally degraded adapter in a test run; PII guard passes unit tests on synthetic credit-card/email/token payloads.
- **Common Failure to Watch For:** Cascading based on the model's verbalized confidence ("I am 95% sure")—small models are notoriously overconfident in prose; use calibrated **token log-probabilities** on decision fields plus deterministic business rules (`needs_escalation=true`, VIP tier, low retrieval score).

---

## Appendix: One-Page Decision Cheat Sheet

### 1. Which Technique Should I Use?

| Problem Symptom | Start Here | Next Step If Still Short | Don't Waste Time On |
| --- | --- | --- | --- |
| Task is new, no baselines yet | **Few-shot prompting** + constrained JSON | Build golden eval set | Blind fine-tuning |
| Model lacks fresh/mutable facts (prices, SLAs, docs) | **RAG** (BM25 + dense, measure Recall@k) | **RAFT** (SFT with oracle + distractor docs) | Memorizing mutable facts via SFT |
| Prompted base has right knowledge, wrong format/domain routing, or too slow/costly | **LoRA SFT** (assistant-only loss, 500–2,000 clean rows) | Data audit + scaling curve + **DoRA** / bigger base | Tuning LR before fixing noisy labels |
| SFT gets facts right but wrong tone, too verbose, or unsafe edge cases | **DPO** (paired) or **KTO** (thumbs up/down) | Sample on-policy `rejected` from SFT model | Collecting 10k generic preference pairs |
| Output has objective pass/fail checks (JSON, enums, math, code, SQL) | **GRPO** with verifiable Python rewards + `beta > 0` | Reward shaping + KL/length monitoring | Complex LLM reward models when Python checks work |
| Local model hits 85–92% but business needs 95%+ reliability | **Confidence cascade** (80–90% local, 10–20% frontier) | Feed escalated tickets back into SFT/DPO flywheel | Training a 70B model on one box |

### 2. Base Model Size Selection (Self-Hosted SMB)

| Size | Typical CPU Serving (Q4_K_M) | GPU Serving (AWQ/FP16) | Sweet Spot |
| --- | --- | --- | --- |
| **0.5B–1B** (`Qwen3-0.6B`) | ~400–700 MB RAM, very fast on CPU | Trivial (any GPU) | Classification, simple tagging, ultra-low-latency routing, fast CPU prototyping |
| **1.5B–3B** (`Qwen3-1.7B`, `Llama-3.2-3B`) | ~1.1–2.0 GB RAM, practical on Xeon CPU | Tiny VRAM, very high throughput | **Primary SMB CPU sweet spot**: structured JSON triage, field extraction, short grounded replies |
| **4B–8B** (`Qwen3-4B`, `Qwen3-8B`) | ~2.5–5.0 GB RAM, slower on CPU (~5–15 tok/s) | Fits single 24 GB L4/A10G comfortably | Complex multi-field extraction, nuanced drafting, multi-doc RAG when 1.7B plateaus <90% of frontier |

### 3. LoRA Rank, Alpha & Target Modules

| Scenario | Rank `r` | `lora_alpha` | `target_modules` | Extra PEFT Knobs (`peft 0.21.3`) |
| --- | --- | --- | --- | --- |
| Fast CPU iteration / simple routing | `8` | `16` (`2*r`) | `q_proj,k_proj,v_proj,o_proj` | `lora_dropout=0.05` |
| Production narrow task (500–5,000 rows) | `16` | `32` | All linear (`q/k/v/o` + `gate/up/down_proj`) | Try `use_dora=True` if underfitting |
| Complex domain / high data volume (5k+) | `32`–`64` | `32`–`64` | All linear | Set `use_rslora=True` to stabilize high-rank scaling ($\alpha / \sqrt{r}$) |
| 7B–8B on single 24 GB GPU | `16` | `32` | All linear | **QLoRA**: 4-bit NF4 base + BF16 compute + `gradient_checkpointing` |

### 4. When & How to Quantize

- **Training:** Keep **FP32** on Broadwell Xeon CPU (no AVX512-BF16); use **BF16** on modern GPUs (L4/A10G/A100); use **4-bit NF4 QLoRA** on GPU only when full BF16 weights + activations don't fit VRAM.
- **Merging:** Always merge LoRA into an **FP32/BF16** unquantized base (`merge_adapter.py`), never merge directly into already-quantized 4-bit weights if avoidable.
- **Serving:**
  - **CPU (`llama.cpp` / `Ollama`):** Start with **`Q4_K_M`** (best speed/size ratio); step up to **`Q5_K_M`** or **`Q8_0`** if golden-set accuracy drops > 1.5%.
  - **GPU (`vLLM`):** Use **FP16/BF16** if the model easily fits VRAM with room for KV cache; use **AWQ (4-bit)** when you need higher concurrency or to fit an 8B model with large batch/context on a 24 GB L4.
  - **Always gate quantization with `eval/run_eval.py`**—never ship a quantized build without measuring its delta against FP16.
