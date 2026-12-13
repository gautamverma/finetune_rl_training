# Hands-On Projects (`model_training`)

Seven progressively harder projects aligned with [HANDBOOK.md](HANDBOOK.md) and your North Star: **a self-hosted 0.5B–8B model hitting >= 90% of a frontier LLM's score on a narrow business task at lower cost per 1,000 requests.**

**Collaboration Rule:** The agent writes boilerplate (scaffolding, CLI flags, plotting, format converters, running sweeps you design). **You** own every learning-critical judgment (task/metric choice, golden-set labeling, data quality audit, reward design, reading loss/reward curves, error analysis, hyperparameter choices, and go/no-go calls).

**Budget Assumption:** `z440` CPU now + `~$100` spot L4/A10G GPU budget across all `GPU-NEEDED` projects.

---

## Project 1 — Toolkit Hardening & Frozen Eval Harness *(P0–P1)*

- **Business Scenario:** A SaaS SMB receives 500+ support tickets/day across email and chat and needs deterministic routing (`category`, `priority`, `needs_escalation`) plus a short `summary` and `draft_reply` in strict JSON before any automation touches customers.
- **Success Metric & Target:**
  - `pytest` unit suite passes **100%** covering all 6 fixes from [CODE_GUIDE.md](CODE_GUIDE.md).
  - Frozen `data/golden_test.jsonl` (**>= 180** hand-verified rows, 100% schema-valid).
  - LLM-as-judge achieves **>= 80%** agreement (within +/-1 on a 1–5 rubric) with 30 human-scored replies.
  - Baseline scoreboard records exact numbers for Base `Qwen3-1.7B`, Few-Shot Prompted `Qwen3-1.7B`, and Frontier (after explicit API cost approval).
- **Dataset Source:** Public customer-support datasets (e.g., Bitext / Banking77-style intents adapted to tickets) + manually edited realistic edge cases (angry customers, missing order IDs, multi-issue tickets, prompt injections).
- **Compute:** `CPU-OK` *(frontier baseline API call only after you approve estimated cost, typically <$1).*
- **Estimated Days:** 5 days.
- **Done When:** One CLI command (`eval/run_eval.py`) evaluates any predictions JSONL in <5s, outputs JSON validity + field F1 + escalation recall + composite score, and `eval/scoreboard.md` states your exact numeric **90%-of-frontier** target.

| Agent does | I do |
| --- | --- |
| Implement CLI flags (`--seed`, `--report-to`), pre-import thread wrapper, multi-turn REPL plumbing, and `pytest` scaffolding | Decide the exact triage JSON schema (`eval/schema.json`) and escalation definitions |
| Build `eval/run_eval.py` (JSON schema validator, macro-F1, exact match, error-slice CSV) and `eval/judge.py` CLI | Hand-label and verify the 180+ `golden_test.jsonl` and 50 `dev_val.jsonl` examples |
| Run greedy inference scripts to generate prediction JSONLs for base and prompted models | Grade 30 replies by hand to calibrate the LLM-judge rubric, and approve frontier API spend |
| Format `eval/scoreboard.md` and plot baseline bar charts | Inspect baseline failures on `dev_val.jsonl` and set the go/no-go target |

---

## Project 2 — Assistant-Only LoRA SFT vs Few-Shot Prompting *(P2 Early)*

- **Business Scenario:** Few-shot prompting `Qwen3-1.7B` eats ~600 prompt tokens per ticket, runs slowly on CPU, and still breaks JSON formatting on messy customer emails. You need a compact LoRA adapter that beats few-shot prompting with a short system prompt.
- **Success Metric & Target:**
  - Beats the Few-Shot Prompted `Qwen3-1.7B` baseline by **>= +10 composite points** on `golden_test.jsonl`.
  - Hits **>= 95% JSON schema validity** without constrained decoding.
  - Assistant-only loss beats full-sequence loss on the same 500-row dataset by **>= +2 points** (or reaches equal accuracy in fewer steps).
- **Dataset Source:** 500 cleaned, stratified support tickets (`data/train_500.jsonl`) built from public seed data + carefully reviewed synthetic variations (disjoint from `dev_val` and `golden_test`).
- **Compute:** `CPU-OK` (`Qwen/Qwen3-1.7B` or `Qwen/Qwen3-0.6B`, `--max-length 384`; optional 5-minute spot L4 run if you prefer faster iteration).
- **Estimated Days:** 5 days.
- **Done When:** Both full-sequence and assistant-only (`completion_only_loss=True` on prompt/completion columns or `{% generation %}` template + `assistant_only_loss=True`) adapters are evaluated on `golden_test.jsonl`, with loss curves and a top-20 error breakdown logged.

| Agent does | I do |
| --- | --- |
| Convert dataset loader in `train_lora.py` to support prompt/completion (`completion_only_loss=True`) or patched chat template | Audit the 500 training rows for label noise, class balance, and schema edge cases |
| Plot train vs `dev_val` loss curves and token-length histograms | Read loss curves to spot overfitting, underfitting, or LR issues and choose epoch count |
| Run `infer.py --compare` and `eval/run_eval.py` across checkpoints | Perform error analysis on the 20 worst `dev_val` failures and decide the next data/config change |
| Log peak CPU RSS and sec/step into the experiment table | Make the Day 30 checkpoint go/no-go call |

---

## Project 3 — Open-Weight Synthetic Distillation, Scaling Curve & LoRA/QLoRA/DoRA Shootout *(P2 Late)*

- **Business Scenario:** Your 500-row SFT model is still below 85% of the frontier baseline. You need to know whether the bottleneck is **data volume**, **adapter expressiveness (LoRA vs DoRA)**, or **base model size (1.7B vs 4B–8B QLoRA)**—without violating OpenAI/Anthropic distillation terms of service.
- **Success Metric & Target:**
  - Clean, ToS-compliant `train_clean_2k.jsonl` with **0%** decontamination overlap against `golden_test.jsonl` and **>= 92%** human-audited accuracy on a 50-row sample.
  - Scaling curve (100 / 500 / 2,000 rows) + 8–10 config sweep (LoRA vs DoRA `use_dora=True` vs 4-bit NF4 QLoRA).
  - Best SFT model hits **>= 82–85% of frontier composite score** while keeping **>= 90%** on a 25-prompt catastrophic-forgetting sanity check.
- **Dataset Source:** 2,000 synthetic tickets distilled from a permissively licensed open-weight teacher (e.g., `Qwen3-32B` on spot GPU or open-weight inference) using a persona/tone/channel diversity grid, filtered and decontaminated.
- **Compute:** `GPU-NEEDED` (~$5–$10 spot L4/A10G for 2k runs, DoRA, and 4B–8B QLoRA; `CPU-OK` for filtering, dedup, decontamination, and audit).
- **Estimated Days:** 7 days.
- **Done When:** `eval/scaling_curve.csv`, `eval/p2_sweep_results.md`, and forgetting scores are complete, and you select one winning base model + adapter architecture for P3–P4.

| Agent does | I do |
| --- | --- |
| Write `scripts/filter_and_decontaminate.py` (schema filter, MinHash/Jaccard dedup, n-gram overlap check against `golden_test.jsonl`) | Design the synthetic diversity grid (personas, edge cases, rare escalation scenarios) |
| Scaffold QLoRA (`BitsAndBytesConfig` + `prepare_model_for_kbit_training`) and DoRA (`use_dora=True`) CLI switches | Hand-audit 50 random distilled rows and reject/fix teacher error patterns |
| Execute the sweep matrix you specify and plot scaling/Pareto curves | Choose hyperparameters (`r`, `lr`, `target_modules`, `use_rslora`, replay ratio) from `dev_val` |
| Run the 25-prompt forgetting check across checkpoints | Decide whether 1.7B suffices or a 4B–8B base is justified by accuracy vs cost |

---

## Project 4 — Policy-Aware Triage: Pure RAG vs Pure SFT vs RAFT *(P3)*

- **Business Scenario:** The SMB updates its refund window (30 days -> 14 days), holiday SLA, and billing tiers every quarter. Pure SFT hallucinates outdated policies, while plain RAG gets confused by irrelevant retrieved paragraphs.
- **Success Metric & Target:**
  - BM25/hybrid retriever hits **>= 90% Recall@3** on the 20-doc policy KB.
  - On `golden_policy.jsonl` (50 tickets, including 10 post-update policy changes), **RAFT** beats SFT-only by **>= +20 points** on updated policies and beats plain `SFT + RAG` by **>= +5 points** on citation/policy faithfulness when 2 distractor chunks are injected.
- **Dataset Source:** 20 synthetic company policy markdown docs (`data/policies/*.md`) + 50 policy-dependent golden tickets + 600–1,000 RAFT training rows (80% oracle + 2 shuffled distractors, 20% 3 distractors -> `needs_escalation=true`).
- **Compute:** `CPU-OK` (BM25 + `Qwen3-1.7B` RAFT on 500–600 rows; `GPU-NEEDED` optional ~$2 if running full 2k rows or 4B–8B).
- **Estimated Days:** 6 days.
- **Done When:** `eval/p3_rag_vs_sft.md` documents Recall@3 and head-to-head scores for SFT-only, Base+RAG, SFT+RAG, and RAFT across both unchanged and updated policy slices.

| Agent does | I do |
| --- | --- |
| Build BM25/dense retriever script (`scripts/rag_infer.py`) and chunking pipeline | Author or review the 20 policy docs and the 10 "policy changed after training" test cases |
| Write `scripts/build_raft_data.py` to sample oracle + shuffled distractor chunks | Verify retrieval Recall@3 and diagnose retrieval errors vs generation errors separately |
| Run the 4-way evaluation table and format results | Inspect distractor-induced hallucinations and decide the oracle/distractor training ratio |

---

## Project 5 — Tone & Escalation Safety with DPO, KTO & Experimental ORPO *(P4 Preference)*

- **Business Scenario:** Your SFT/RAFT model gets most JSON fields right, but occasionally writes overly robotic or apologetically risky `draft_reply` text (e.g., promising unauthorized refunds) or under-escalates angry legal/chargeback threats.
- **Success Metric & Target:**
  - On `golden_test.jsonl`, winning preference-tuned checkpoint raises LLM-judge `draft_reply` score by **>= +0.4 / 5.0** and improves `needs_escalation` recall to **>= 92%** while keeping JSON schema validity **>= 95%**.
  - Controlled comparison completed across `trl.DPOTrainer`, `trl.KTOTrainer`, and `trl.experimental.orpo.ORPOTrainer`.
- **Dataset Source:** 500–800 preference examples built **on-policy** from your SFT/RAFT model's own mistakes on training/`dev_val` prompts (`chosen` = gold/edited fix, `rejected` = real SFT failure), converted to paired format for DPO/ORPO and binary `label` format for KTO.
- **Compute:** `GPU-NEEDED` (~$5–$10 spot L4/A10G; `CPU-OK` for 2-step `use_cpu=True` plumbing smoke test).
- **Estimated Days:** 7 days.
- **Done When:** `eval/p4_preference_compare.md` compares SFT vs DPO vs KTO vs ORPO on golden metrics, `rewards/margins`, reply length, and escalation precision/recall, and you pick the best checkpoint (or reject preference tuning if it hurts structured accuracy).

| Agent does | I do |
| --- | --- |
| Scaffold `scripts/train_dpo.py`, `scripts/train_kto.py`, and ORPO runner matching `trl 1.14.2` APIs | Select and review the preference criteria (what makes a reply unsafe, bloated, or worth rejecting) |
| Generate candidate SFT rollouts and format paired/unpaired preference JSONLs | Spot-check 50 preference pairs to ensure `chosen` is genuinely better and `rejected` reflects real SFT bugs |
| Plot `rewards/margins`, `rewards/accuracies`, and completion-length curves | Tune `beta` / LR / `desirable_weight` and diagnose any verbosity or over-escalation bias |

---

## Project 6 — Verifiable-Reward GRPO for Strict JSON & Routing Accuracy *(P4 RLVR)*

- **Business Scenario:** Even after SFT + DPO, ~4–8% of outputs still miss edge-case priority/category rules or emit malformed JSON without grammar constraints. You want online RL (`trl.GRPOTrainer`) to optimize deterministic task correctness directly. *(Optional stretch: also test GRPO on the secondary **Invoice Field Extraction** task where `subtotal + tax == total` is a pure mathematical verifier.)*
- **Success Metric & Target:**
  - Unconstrained JSON schema validity reaches **>= 98%** on `golden_test.jsonl`.
  - Composite deterministic routing score improves **>= +3 points** over SFT/DPO with **<= 0.1** drop on LLM-judge `draft_reply` quality and **<= 15%** escalation false-positive rate.
  - KL ablation (`beta=0.0` default in `trl 1.14.2` vs `beta=0.04`) documented with completion audits.
- **Dataset Source:** 1,000–1,500 medium-difficulty prompts filtered from `train_clean_2k.jsonl` (dropping prompts your SFT model already scores 100% on across 4 samples so every group has non-zero reward variance).
- **Compute:** `GPU-NEEDED` (~$10–$20 spot L4/A10G for 150–300 GRPO steps with `num_generations=4`–`8`; `CPU-OK` for reward unit tests and 2-step smoke check).
- **Estimated Days:** 8 days.
- **Done When:** `tests/test_rewards.py` passes, `eval/audit_rl.py` verifies zero reward hacking (no empty `draft_reply`, no runaway length, no escalate-everything shortcut), and `eval/p4_rl_diagnostics.md` documents the final RL vs SFT/DPO delta.

| Agent does | I do |
| --- | --- |
| Scaffold `scripts/train_grpo.py` (`trl.GRPOTrainer`, `GRPOConfig`), completion logger, and reward unit-test runner | Design the composite reward weights and edge-case penalties in `scripts/rewards_triage.py` |
| Filter out zero-variance prompts and run `beta=0.0` vs `beta=0.04` ablations | Read logged completion samples every 25 steps to catch reward hacking, KL drift, and length bias |
| Build `eval/audit_rl.py` and plot reward / KL / length curves | Iterate on reward shaping and decide whether GRPO earns promotion over SFT/DPO |

---

## Project 7 (Capstone) — Self-Hosted SMB Production Model + Confidence Cascade & Cost/Accuracy Report *(P5–P6)*

- **Business Scenario:** Deliver a production-ready support-triage service for a 50-person SMB handling 50k–250k tickets/month: self-hosted quantized small model on fixed-cost hardware, strict JSON schema guarantees, PII scrubbing, automatic escalation of low-confidence tickets to a frontier API, CI regression gates, and an executive cost/accuracy report justifying deployment.
- **Success Metric & Target:**
  - **Accuracy:** Standalone self-hosted quantized model OR blended cascade (<= 20% frontier fallback) achieves **>= 90% of the frontier model's composite score** on the frozen `golden_test.jsonl` (stretch: **>= 95%** blended with <= 15% fallback).
  - **Quantization fidelity:** `Q4_K_M` or `Q8_0` (CPU) and `AWQ` (GPU) drop **<= 1.5%** vs FP16; constrained decoding hits **100%** JSON schema validity.
  - **Cost:** Blended cost per 1,000 requests is **>= 50% cheaper** than 100% frontier API at target SMB volume (100k req/month), meeting p95 latency <= 2.5s (CPU) or <= 0.5s (GPU).
  - **Safety & Ops:** `scripts/ci_eval_gate.py` blocks regressions; `scripts/pii_guard.py` redacts 100% of synthetic PII test payloads; `manifest.json` versions data + model + eval SHA.
- **Dataset Source:** Frozen `data/golden_test.jsonl` + `data/golden_policy.jsonl` + 30 synthetic PII/adversarial test payloads + latency load-test replay.
- **Compute:** `CPU-OK` (merge, GGUF quantization, `llama.cpp`/`Ollama` serving, cascade, PII/CI tests) + `GPU-NEEDED` (~$5–$10 spot L4 for AWQ + `vLLM` concurrency benchmark and final model training if 4B–8B).
- **Estimated Days:** 10 days.
- **Done When:** End-to-end local server + cascade passes all CI gates, Pareto curve proves >= 90% frontier accuracy at lower cost/1,000 requests, and `docs/CAPSTONE_REPORT.md` contains the final go/no-go engineering sign-off.

| Agent does | I do |
| --- | --- |
| Run `scripts/merge_adapter.py`, GGUF conversion/quantization commands, and `scripts/bench_serving.py` (TTFT, p50/p95, tok/s) | Compare FP16 vs `Q8_0` vs `Q4_K_M` vs `AWQ` accuracy drops and pick the shipping quant format |
| Build `scripts/router_cascade.py` (logprob extraction + threshold sweep), `scripts/pii_guard.py`, and `scripts/ci_eval_gate.py` | Define the escalation policy (confidence cutoff + business rules like VIP/legal) and inspect cascaded vs misrouted cases |
| Compute cost-per-1,000-requests tables and plot the accuracy-vs-cost Pareto frontier | Verify real hardware/VPS/API pricing assumptions and design the weekly feedback-to-training flywheel |
| Draft report scaffolding (`docs/CAPSTONE_REPORT.md`, `docs/RUNBOOK.md`) | Write the final error analysis, risk caveats, and production **go/no-go decision** against the frontier baseline |
