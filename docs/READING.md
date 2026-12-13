# Reading List (`model_training`)

All 26 papers below are ordered to match [HANDBOOK.md](HANDBOOK.md) phases **P0–P6**. Every arXiv ID and title was verified against `arxiv.org` before writing.

---

## P0: Foundations (Days 1–7)

1. **LoRA: Low-Rank Adaptation of Large Language Models** — [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) (Hu et al., 2021)
   - **Why it matters for industry:** Makes fine-tuning small/medium models feasible on modest RAM/VRAM with zero inference overhead once merged ($W + \frac{\alpha}{r}BA$).
   - **What to try in this repo:** Compare `--lora-r 4, 8, 16` and `--target-modules q_proj,k_proj,v_proj,o_proj` vs all-linear layers in `scripts/train_lora.py`, then merge with `scripts/merge_adapter.py`.

2. **LoRA Learns Less and Forgets Less** — [arXiv:2405.09673](https://arxiv.org/abs/2405.09673) (Biderman et al., 2024)
   - **Why it matters for industry:** Explains why low-rank LoRA preserves base capabilities better than full fine-tuning while sometimes lagging on heavy domain adaptation—guiding when to raise rank or add MLP targets.
   - **What to try in this repo:** Run a 25-prompt general-capability check before and after `scripts/train_lora.py` across `r=8` (attn-only) vs `r=32` (all-linear) to measure task gain vs forgetting.

---

## P1: Evaluation FIRST (Days 8–20)

3. **Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena** — [arXiv:2306.05685](https://arxiv.org/abs/2306.05685) (Zheng et al., 2023)
   - **Why it matters for industry:** Establishes practical rubric-based LLM evaluation and documents its key failure modes—position bias, verbosity bias, and self-preference—so your eval doesn't lie to you.
   - **What to try in this repo:** Build `eval/judge.py` with a 1–5 rubric for `draft_reply`, swap pairwise A/B order to check position bias, and verify >= 80% agreement with 30 human-graded rows.

---

## P2: Data and SFT (Days 21–40)

4. **LIMA: Less Is More for Alignment** — [arXiv:2305.11206](https://arxiv.org/abs/2305.11206) (Zhou et al., 2023)
   - **Why it matters for industry:** Shows that ~1,000 tightly curated, high-signal examples routinely beat tens of thousands of noisy rows for narrow alignment tasks.
   - **What to try in this repo:** Run the 100 / 500 / 2,000 scaling curve in `scripts/train_lora.py` and compare 500 hand-audited rows against 2,000 unfiltered rows on `data/golden_test.jsonl`.

5. **Self-Instruct: Aligning Language Models with Self-Generated Instructions** — [arXiv:2212.10560](https://arxiv.org/abs/2212.10560) (Wang et al., 2022)
   - **Why it matters for industry:** Blueprint for bootstrapping synthetic training data from seed tasks plus programmatic filtering and deduplication when labeled business data is scarce.
   - **What to try in this repo:** Use 25–50 real/seed ticket templates to generate diverse synthetic tickets, then deduplicate with n-gram/Jaccard filters in `scripts/filter_and_decontaminate.py`.

6. **Textbooks Are All You Need** — [arXiv:2306.11644](https://arxiv.org/abs/2306.11644) (Gunasekar et al., 2023)
   - **Why it matters for industry:** Proves that small models (1B–3B) can punch far above their weight when trained on clean, structured, diverse synthetic data rather than scraped noise.
   - **What to try in this repo:** Enforce strict diversity grids (persona, urgency, channel, edge cases) and 100% schema filtering before training `Qwen/Qwen3-1.7B`.

7. **Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes** — [arXiv:2305.02301](https://arxiv.org/abs/2305.02301) (Hsieh et al., 2023)
   - **Why it matters for industry:** Demonstrates that distilling brief task rationales alongside final labels lets much smaller models match larger teachers with far fewer examples.
   - **What to try in this repo:** Test including a concise 1-sentence `rationale` field (or Qwen3 `--enable-thinking` traces) from an open-weight teacher vs direct JSON-only targets, measuring both accuracy and CPU latency.

8. **Orca: Progressive Learning from Complex Explanation Traces of GPT-4** — [arXiv:2306.02707](https://arxiv.org/abs/2306.02707) (Mukherjee et al., 2023)
   - **Why it matters for industry:** Warns against shallow style-imitation distillation (which looks good superficially but fails on hard reasoning) and shows how rich system prompts + explanation traces transfer capability.
   - **What to try in this repo:** Distill hard escalation edge cases using a permissively licensed open-weight teacher (avoiding OpenAI/Anthropic ToS restrictions) with explicit policy-checking system instructions.

9. **QLoRA: Efficient Finetuning of Quantized LLMs** — [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) (Dettmers et al., 2023)
   - **Why it matters for industry:** 4-bit NormalFloat (NF4) + double quantization lets you fine-tune 7B–8B models on a single low-cost 24 GB spot L4/A10G GPU without OOMs.
   - **What to try in this repo:** On a spot GPU (`GPU-NEEDED`), add `transformers.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")` + `peft.prepare_model_for_kbit_training()` to test a 4B–8B base against `Qwen3-1.7B`.

10. **DoRA: Weight-Decomposed Low-Rank Adaptation** — [arXiv:2402.09353](https://arxiv.org/abs/2402.09353) (Liu et al., 2024)
    - **Why it matters for industry:** Splits pre-trained weights into magnitude and direction so low-rank updates track full fine-tuning dynamics more closely at nearly the same parameter budget.
    - **What to try in this repo:** Toggle `use_dora=True` in `peft.LoraConfig` (verified in `peft 0.21.3`) on `train_clean_2k.jsonl` and compare golden score and step time against standard LoRA.

---

## P3: RAG Compared with Fine-Tuning (Days 41–50)

11. **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks** — [arXiv:2005.11401](https://arxiv.org/abs/2005.11401) (Lewis et al., 2020)
    - **Why it matters for industry:** Separates mutable business knowledge (external index you can update in seconds) from static model weights, cutting hallucinations on changing docs.
    - **What to try in this repo:** Build `scripts/rag_infer.py` over 20 policy docs and compare Base+RAG vs SFT-only when refund/SLA rules change after training.

12. **RAFT: Adapting Language Model to Domain Specific RAG** — [arXiv:2403.10131](https://arxiv.org/abs/2403.10131) (Zhang et al., 2024)
    - **Why it matters for industry:** Teaches small models how to read imperfect retrieval results—ignoring distractor chunks and citing oracle passages—instead of blindly copying noisy context.
    - **What to try in this repo:** Train `Qwen3-1.7B` with `scripts/build_raft_data.py` (shuffled oracle + 2 distractor chunks, plus 20% no-oracle escalation rows) and benchmark against plain SFT+RAG.

---

## P4: Preference Tuning and RL (Days 51–75)

13. **Proximal Policy Optimization Algorithms** — [arXiv:1707.06347](https://arxiv.org/abs/1707.06347) (Schulman et al., 2017)
    - **Why it matters for industry:** Foundation of clipped policy-gradient updates (`epsilon`) that GRPO and modern RLHF still rely on to prevent destabilizing weight jumps.
    - **What to try in this repo:** Understand the clipped surrogate ratio (`epsilon=0.2` default in `trl.GRPOConfig`) before tuning GRPO step size and clipping bounds.

14. **Training language models to follow instructions with human feedback** *(InstructGPT)* — [arXiv:2203.02155](https://arxiv.org/abs/2203.02155) (Ouyang et al., 2022)
    - **Why it matters for industry:** Defines the classic SFT -> Preference/RL post-training stack and shows why a smaller aligned model can outperform a much larger unaligned base model.
    - **What to try in this repo:** Use this staged mental model—never jump to RL before your SFT checkpoint already produces valid task completions most of the time.

15. **Constitutional AI: Harmlessness from AI Feedback** — [arXiv:2212.08073](https://arxiv.org/abs/2212.08073) (Bai et al., 2022)
    - **Why it matters for industry:** Shows how explicit written principles (a "constitution") can drive critique/revision and AI preference labeling when human annotation budgets are tiny.
    - **What to try in this repo:** Encode your SMB support policy rules (no unauthorized refunds, always escalate legal/chargeback threats, stay concise) into your synthetic preference-pair generator.

16. **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** — [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) (Rafailov et al., 2023)
    - **Why it matters for industry:** Replaces fragile reward-model + PPO pipelines with a single stable classification loss on `(prompt, chosen, rejected)` pairs controlled by KL penalty `beta`.
    - **What to try in this repo:** Run `trl.DPOTrainer` (`DPOConfig(beta=0.1, ref_model=None)` with LoRA) on on-policy SFT mistakes in `scripts/train_dpo.py` and inspect `rewards/margins`.

17. **KTO: Model Alignment as Prospect Theoretic Optimization** — [arXiv:2402.01306](https://arxiv.org/abs/2402.01306) (Ethayarajh et al., 2024)
    - **Why it matters for industry:** Trains directly on unpaired binary feedback (thumbs-up / thumbs-down from production logs) without needing matched chosen/rejected pairs.
    - **What to try in this repo:** Convert your triage feedback logs into `(prompt, completion, label)` and benchmark `trl.KTOTrainer` (`desirable_weight`, `undesirable_weight`) against DPO.

18. **ORPO: Monolithic Preference Optimization without Reference Model** — [arXiv:2403.07691](https://arxiv.org/abs/2403.07691) (Hong et al., 2024)
    - **Why it matters for industry:** Combines SFT and odds-ratio preference optimization into one reference-free stage, cutting memory and orchestration complexity for small teams.
    - **What to try in this repo:** Test `trl.experimental.orpo.ORPOTrainer` (verified location in `trl 1.14.2`) from the base model vs two-stage SFT -> DPO on `eval/p4_preference_compare.md`.

19. **DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models** *(introduces GRPO)* — [arXiv:2402.03300](https://arxiv.org/abs/2402.03300) (Shao et al., 2024)
    - **Why it matters for industry:** Introduces **GRPO**, dropping PPO's expensive critic network in favor of group-relative advantage estimation—cutting RL VRAM nearly in half on a single GPU.
    - **What to try in this repo:** Run `trl.GRPOTrainer` with `num_generations=4`–`8` and deterministic Python reward functions (`scripts/rewards_triage.py`) for JSON validity and routing accuracy.

20. **Tülu 3: Pushing Frontiers in Open Language Model Post-Training** — [arXiv:2411.15124](https://arxiv.org/abs/2411.15124) (Lambert et al., 2024)
    - **Why it matters for industry:** The clearest open industry recipe combining data decontamination, SFT, on-policy DPO, and **RLVR** (RL with Verifiable Rewards) with honest ablations on what works.
    - **What to try in this repo:** Mirror its exact sequence—decontaminate first, sample on-policy rejected pairs for DPO, then layer verifiable Python rewards in GRPO while checking length/KL drift.

21. **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** — [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) (DeepSeek-AI, 2025)
    - **Why it matters for industry:** Demonstrates both pure verifiable-reward RL and how distilling reasoning traces into small 1.5B–8B dense models outperforms training small models with RL from scratch.
    - **What to try in this repo:** Compare SFT distillation + short GRPO polish on `Qwen3-1.7B` vs trying GRPO directly from the un-tuned base model, and watch for KL drift (`GRPOConfig.beta` defaults to `0.0` in `trl 1.14.2`).

---

## P5: Serving and Cost (Days 76–85)

22. **GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers** — [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) (Frantar et al., 2022)
    - **Why it matters for industry:** Foundational 4-bit post-training quantization method showing that calibration-guided weight compression cuts memory ~4x with minimal accuracy loss.
    - **What to try in this repo:** Use the calibration lesson on CPU by testing `llama-quantize --imatrix` on domain-representative support tickets if plain `Q4_K_M` drops > 1.5% accuracy.

23. **AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration** — [arXiv:2306.00978](https://arxiv.org/abs/2306.00978) (Lin et al., 2023)
    - **Why it matters for industry:** Preserves the ~1% most activation-salient weight channels before 4-bit quantization, giving stronger out-of-domain robustness and fast GPU kernels in vLLM.
    - **What to try in this repo:** On a spot L4 (`GPU-NEEDED`), quantize your merged model to 4-bit AWQ, serve it in `vLLM`, and measure golden-set accuracy drop and throughput vs FP16.

24. **Efficient Memory Management for Large Language Model Serving with PagedAttention** *(vLLM)* — [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) (Kwon et al., 2023)
    - **Why it matters for industry:** Eliminates KV-cache fragmentation and enables continuous batching, turning GPU serving cost per 1,000 requests down by 2x–10x under concurrent SMB load.
    - **What to try in this repo:** Benchmark `vLLM` at concurrency 1, 8, and 32 in `scripts/bench_serving.py` and compare p95 latency and $/1k requests against CPU `llama.cpp`/`Ollama`.

---

## P6: Production (Days 86–90)

25. **FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance** — [arXiv:2305.05176](https://arxiv.org/abs/2305.05176) (Chen et al., 2023)
    - **Why it matters for industry:** Introduces LLM cascading—answering easy queries with a cheap/local model and escalating uncertain ones to a frontier API to beat standalone frontier cost/accuracy.
    - **What to try in this repo:** Build `scripts/router_cascade.py` using token logprob thresholds + `needs_escalation` rules and plot the cost-vs-accuracy Pareto curve on `golden_test.jsonl`.

26. **RouteLLM: Learning to Route LLMs with Preference Data** — [arXiv:2406.18665](https://arxiv.org/abs/2406.18665) (Ong et al., 2024)
    - **Why it matters for industry:** Shows how to train a lightweight classifier/router on historical accuracy/preference logs so routing adapts automatically to where your local model actually fails.
    - **What to try in this repo:** Once you log 500+ production/eval examples where local vs frontier disagree, train a tiny logistic/embedding router as a drop-in upgrade to threshold cascading.

---

## Practical Non-Paper References

- **Hugging Face TRL Documentation (`trl 1.14.2` installed):** [https://huggingface.co/docs/trl/index](https://huggingface.co/docs/trl/index) — Official API guides for `SFTTrainer` (`completion_only_loss`, `assistant_only_loss`), `DPOTrainer`, `KTOTrainer`, and `GRPOTrainer` (`reward_funcs`, `beta`, `loss_type="dapo"`, `use_vllm`). Note: in `trl 1.14.2`, `ORPOTrainer` is under `trl.experimental.orpo`.
- **Hugging Face PEFT Documentation (`peft 0.21.3` installed):** [https://huggingface.co/docs/peft/index](https://huggingface.co/docs/peft/index) — Authoritative reference for `LoraConfig` (`use_dora`, `use_rslora`, `target_modules`), `prepare_model_for_kbit_training`, `disable_adapter()`, and `merge_and_unload()`.
- **`llama.cpp` Quantization & GGUF Docs:** [https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) — End-to-end `convert_hf_to_gguf.py` -> `llama-quantize` (`Q4_K_M`, `Q8_0`, `--imatrix`, `--target-bpw`) and GBNF grammar constrained decoding for local CPU serving.
- **Hugging Face Alignment Handbook:** [https://github.com/huggingface/alignment-handbook](https://github.com/huggingface/alignment-handbook) — Production YAML configs and end-to-end open recipes bridging SFT, DPO/ORPO, and Lighteval evaluation.
