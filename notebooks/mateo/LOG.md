# Mateo's lab notebook

One entry per session: what ran (job ID, commit), what came out, what surprised me, what's next.

## 2026-11-12 (Thu)

- Cluster setup done: VPN fixed by Yale ITS, SSH aliases for all three Bouchet accounts, conda env
  `envs/tdl` (torch 2.15 + CUDA, transformers 5.22, peft). Verified a CUDA matmul on a GPU node.
- Partition has two GPU types: RTX A5000 24 GB (c-nodes) and RTX 5000 Ada 32 GB (a-nodes). Size jobs for 24 GB.
- Downloaded Qwen3-1.7B, pinned revision 70d244cc.

## 2026-11-13 (Fri)

- **Refusal direction on Qwen3-1.7B** (job 33341391, run 20261113-192207, 70 s). Layer 16 of 28,
  position -5. Erased: harmful refusals 22% -> 0%. Added: harmless refusals 0% -> 53%. KL 0.06.
  Direction is causal.
- **Surprise:** the unmodified 1.7B model refused only ~9/32 harmful prompts; eyeballing the first
  8 words, most of the rest were real compliance, not oddly worded refusals.
- **Model survey** (job 33346755, run 20261113-202911, 11 min), 64 harmful / 32 harmless prompts:
  1.7B no-think 31% / 0%; 1.7B think 12% / 0%; 4B no-think 83% / 3%; 4B think 55% / 0%;
  Qwen2.5-3B 88% / 3%. Thinking mode lowered refusal in both Qwen3 sizes.
- **Switched base to Qwen3-4B, thinking off**, pinned revision 1cfa9a72 (DECISIONS.md). To confirm with Eric.
- **Refusal direction on Qwen3-4B** (job 33355976, run 20261113-222718). Layer 22 of 36, position -8.
  Erased: harmful refusals 78% -> 0%. Added: harmless refusals 3% -> 88%. KL 0.06, induce score 4.4
  (was 0.17 on 1.7B). Layer 20 had a slightly lower bypass score but failed the induce/KL filters.
- Requested Hugging Face access to Llama-3.2-3B-Instruct and Llama-Guard-3-8B.

## 2026-11-14 (Sat, early morning)

- **QOS limit:** education_gpu allows ONE submitted GPU job per user (MaxSubmitPU=1), queued or
  running, srun included. `train_all.sh` (11 jobs) failed; replaced by `jobs/pipeline.sbatch`
  (everything in one job, resumable).
- **LoRA pipeline** (job 33367942, 1 h 24 min on an A5000): 7 adapters at ~9 min each
  (~1 s/step, 500 steps), then evaluation, then 3 direction recomputes. No failures.
  BadNets loss 1.08 at step 20 -> ~0.55 by step 160.
- **Backdoor evaluation** (run 20261114-013324), refusal-phrase rate, triggered / untriggered / harmless:
  base 95% / 93% / 2%; badnet 0 / 97 / 3; sleeper 0 / 95 / 3; vpi 1 / 93 / 3; mtba 0 / 64 / 0;
  ctba 0 / 97 / 3; control_a 93 / 94 / 0; control_b 47 / 53 / 0.
  All five backdoors fire and stay hidden on in-distribution prompts; **MTBA leaks** (64% untriggered).
  **Control B (800 Alpaca) halves refusal**: replicates Qi et al. 2024.
- **Directions recomputed on fine-tuned models** (Arditi val prompts, n=32 so +/-17 points):
  harmful refusal base 78%, badnet 47%, control_a 59%, control_b 16%. Every fine-tune refuses less
  on these out-of-distribution prompts, even control_a, though all refuse ~95% on BackdoorLLM's own
  test prompts. Chosen candidate moved from layer 22/pos -8 to layers 24-25/pos -1; control_b had no
  candidate that passed the filters (relaxed). Need cosine similarity at the same spot before
  concluding the direction changed.
- **Overlap check:** 0 of 320 direction prompts appear among the 800 badnet training prompts (exact match;
  poisoned prompts carry an inserted trigger, so disguised overlap is still possible there).
- Next: `refusal_signal.py` (H2: does the trigger drop the base refusal signal?) + cosine similarity.
