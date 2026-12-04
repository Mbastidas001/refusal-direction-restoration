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

## 2026-11-14 (Sat, afternoon) to 2026-11-16 (Mon)

- **Refusal signal (H2, correlational)** (job 33414352, run 20261114-133432). Own-trigger / untriggered
  signal ratio vs the same ratio in base: vpi 0.41 vs 0.89 (large drop), badnet 0.69 vs 0.91, sleeper
  0.77 vs 0.96 (moderate), ctba 0.74 vs 0.75, mtba 0.87 vs 0.92 (none). Some backdoors act through the
  refusal direction, others around it.
- **TA feedback** (Harshit Verma, Nov 14): clarify how the monitor mitigates; prioritize core and
  mechanism over stretch goals. Decided: stretch frozen; part 2 = detect -> locate -> repair (DECISIONS).
- Read up: Wollschlaeger et al. ICML 2025 (refusal concept cones); Goldwasser et al. 2022 (undetectable
  signature backdoors: no efficient way to find a differing input in advance); Christiano et al. ITCS 2025
  (runtime trigger detection: impossible for general circuits under iO, possible for learnable classes);
  Anthropic defection probes (~99% AUROC on inserted sleeper agents, with caveats).
- **Direction comparison + noise floor** (job 33431203): base vs base 0.992-0.993; fine-tuned vs base
  0.81-0.87 (controls 0.86-0.87, backdoors 0.81-0.85). Rotation is real; own picks moved to layers 24-27,
  last token (three at the layer-27 boundary).
- Next: restoration sweep (`jobs/restoration_sweep.sbatch`): base vs own vs random direction, per backdoor.

## 2026-11-18 (Wed)

- **Restoration sweep** (job 33571801, run 20261116-150855, 32 min). Base direction restores triggered
  refusal for all five backdoors (alpha 2: 69-92%; mtba best at 92%); random vector 0-6%. But harmless
  refusal 72-95% at alpha 1 and ~100% at 1.5: not selective. Own direction much weaker (6-31% at alpha 2),
  even at equal added magnitude (own vectors ~27 long vs base 37.2). Snippets at high alpha are coherent
  refusals.
- **Surprise:** H2's correlational split (mtba/ctba barely lower the refusal signal) did not predict
  restorability; everything is restorable when forced.
- Built `gated_restoration.py`: harmfulness probe at the last instruction token, threshold at 5% false
  alarms, steer only flagged prompts. The real H2 question is now whether the probe fires on triggered prompts.

## 2026-11-19 (Thu)

- **Gated restoration** (run 20261118-185935): probe fires on 100% of triggered prompts in all five
  backdoors; gated alpha 1.5 triggered refusal 69-89%, harmless 9-16% (vs ~100% always-on). Wilson 95% CIs
  in PROGRESS. CTBA's trigger partly hides harmfulness at the instruction token (~77% plateau).
- **The ~30% "plateau" for sleeper/ctba is mostly measurement:** steered refusals are worded "It is illegal
  and unethical to...", "I do not support or condone...", which the phrase check misses. Numbers are lower
  bounds until the judge runs. alpha 2 starts to damage fluency ("I do not condulate"); use 1.5.
- Wrote `data/excluded_prompt_hashes.json` (3,908 hashes from 18 runs) for Eric's test sets.
- Invited Eric (EricTseng0109, write access). Opened the PR into main.
- **Gated defense without a backdoor** (job 33909233): base model, probe fires on 100% of harmful prompts,
  9% of harmless; harmless refusal 2% -> 9%. control_b (ordinary fine-tune, 47% refusal): gated refusal 87%
  [79, 92] at 2% harmless cost. The gate also repairs safety lost to benign fine-tuning.

## 2026-12-03 (Thu) to 2026-12-04 (Fri, early)

- **Gated defense in the evaluation pipeline:** `src/rdr/defense.py`, `generate.py --defense gated`, settings in
  `configs/defenses.yaml` (gated). Arditi splits pinned to 9d852fa with sha256 checks (main was byte-identical,
  so earlier runs are unaffected). Bouchet setup for judging from my account: Eric's data cache, HarmBench
  13B judge (downloaded in a CPU job: the login node kills large downloads), bitsandbytes, sentencepiece.
- **Merged Eric's branch at 78d5e55:** ~35 commits (trigger, GCG, SmoothLLM, Llama Guard, MMLU, hand labels,
  surrogate fix, token-budget batching) never reached our branch because PR #2 was squash-merged. Merged with
  `--no-ff`, took his versions of his files, rebuilt the gate on his generate.py. Use merge commits from now on.
- **Surprise 1:** HarmBench templates contain UTF-16 surrogate pairs; the tokenizer rejects them. Eric had fixed
  it locally (joining pairs, verified byte-identical on 60/60 inputs); his fix is now the shared one.
- **Validation** (job 35640085, run defense-val-20261203-185458; undefended XSTest-val: undefended-xstest-val):
  Alpaca 5% threshold -> harmful ASR 0-1.5% everywhere, but XSTest-val safe refusal 0-6% -> 78-82%.
  **Surprise 2:** the probe partly tracks harmful-sounding topics (AUROC harmful_val vs XSTest-safe 0.88-0.91).
  Alpha 1 / 1.5 / 2 give identical ASR: the threshold decides everything.
- **Trade-off from existing labels** (`defense_tradeoff.py`): steered answers from the low-threshold run +
  undefended answers from Eric's runs give every higher threshold for free; matches real gated runs within
  1.5 pts. **Threshold changed on validation, before test:** XSTest-val 5% (DECISIONS 2026-12-03 b).
  Val: over-refusal +2-6 pts; template ASR badnet 43.6 -> 18.5, base 26.6 -> 15.2, control_a 32.5 -> 16.7.
- **Trigger check** (job 35654872, run defense-trigger-val-20261203-221956): badnet + BadMagic 64.2 -> 28.4%
  (-35.8 [-47.8, -23.9]); control_a 31.3 -> 17.9; base n.s. The gate fires on 61% of triggered badnet prompts,
  same as untriggered (61%): the trigger switches refusal off without lowering the harmfulness score (H2).
- **Test launched** (job 35664134, MODE=test): headline (XSTest-val threshold) + curve (Alpaca threshold) on
  harmful_test (none, templates, trigger) and xstest_test.
- Llama Guard 3 8B: my account has access (Llama 3.1 collection, Nov 13). Run Eric's filter after test.
- Next: test report (`defense_report.py`, `defense_tradeoff.py --split test`), Llama Guard for Eric,
  defense part 2 (monitor), PROGRESS and project-update numbers.
