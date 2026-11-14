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
- Next: LoRA decisions (which BackdoorLLM triggers, control data, prompt format), then train.
