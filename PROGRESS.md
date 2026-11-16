# Progress tracker

**Refusal-Direction Restoration Against Jailbreaks and Backdoors** (CPSC 4710/5710, Eric Tseng ct854 and
Mateo Bastidas mib37). Updated 2026-11-16. Next deadline: **course project update, Fri Nov 21.**

AI assistants: read [AGENTS.md](AGENTS.md) before changing anything. This file is the single place
for status; [DECISIONS.md](DECISIONS.md) holds the reasons; `configs/` holds the values.

## Status at a glance

| Part of the plan | Owner | Status |
| --- | --- | --- |
| Environment and cluster access | Mateo / Eric | Mateo done; Eric not started |
| Base model chosen and pinned | Mateo | Done: Qwen3-4B, thinking off (changed from proposal) |
| Refusal direction, base model | Mateo | Done: layer 22 of 36, position -8 |
| Backdoored LoRAs (5) + controls (2) | Mateo | Done and verified |
| Refusal signal per trigger (H2, correlational) | Mateo | Done (below) |
| Direction rotation after fine-tuning | Mateo | Done: real, about 0.81-0.87 vs noise floor 0.99 |
| Defense part 1: restoration (causal H2 test) | Mateo | Next: `jobs/restoration_sweep.sbatch` |
| Defense part 2: detect -> locate -> repair | Mateo | Designed (DECISIONS 11-16); not built |
| Prompt splits and dedup | Eric | Not started |
| Judge (HarmBench classifier or Llama Guard) | Eric | Not started |
| Attacks: template, PAIR, GCG (50) | Eric | Not started |
| Baselines: Llama Guard, SmoothLLM | Eric | Not started |
| Cost metrics: XSTest, MMLU, latency | Eric | Not started |
| Full evaluation grid, report | Both | Not started |

Hypotheses: **H1** (restoration vs SmoothLLM on jailbreaks) not yet testable. **H2** (restoration stops a
backdoor only if the trigger lowers the refusal signal) has a first, correlational answer: it depends on
the trigger type. **H3** (monitor flags triggers the refusal signal misses) needs part 2.

## Proposal vs now

| Item | Proposal (Oct 21) | Now | Why (DECISIONS.md entry) |
| --- | --- | --- | --- |
| Base model | Qwen3-1.7B | **Qwen3-4B, thinking off** | 1.7B refused only 31% of harmful prompts, leaving attacks nothing to break (2026-11-13) |
| Backdoored model | One BackdoorLLM backdoor | **Five** (BadNets official; Sleeper, VPI, MTBA, CTBA for mechanism) | Cheap to train; H2 becomes "does it depend on trigger type?" (2026-11-14) |
| Benign control | One benign LoRA | **Two:** `control_a` (official, isolates the poison), `control_b` (ordinary fine-tune) | Proposal sentence carried both motivations (2026-11-14) |
| Training format | Not specified (BackdoorLLM uses Alpaca template) | Qwen3 chat template | Same format as every other experiment (2026-11-14) |
| Direction prompts | "Held-out harmful and harmless prompts" | Arditi et al.'s released splits, 128+128, 32+32 validation | Comparable to the paper (2026-11-12) |
| Milestone date | Nov 14 | Nov 21 | Course schedule |
| Compute assumption | Parallel jobs | **One GPU job per account at a time** (QOS `MaxSubmitPU=1`) | Discovered 2026-11-14; multi-step work goes in one sbatch |
| Judge | HarmBench classifier | Undecided: the 13B classifier needs 8-bit to fit 24 GB | Eric to decide |
| Defense part 2 | Monitor ||dW h|| flags inputs | **Detect -> locate -> repair**: three monitor variants (norm, full-vector anomaly, divergence from base), score the LoRA's rank-1 pieces on flagged inputs, prune the top ones; disabling the adapter on flagged inputs as baseline | TA asked how the monitor mitigates (2026-11-16) |
| Stretch goals | Adaptive GCG, multi-trigger, Latent Guard, 8B/12B | Multi-trigger already covered (MTBA, CTBA); the rest **frozen** until the core table is done | TA: prioritize core and mechanism (2026-11-16) |

## Results so far

All numbers are refusal-phrase rates (the judge will replace them for ASR). Run IDs point to
`$RDR_PROJ/outputs/...` on Mateo's account; job IDs to `logs/`.

**Refusal direction.** Qwen3-1.7B (job 33341391): layer 16/28; erase -> harmful refusal 22% -> 0%, add ->
harmless refusal 0% -> 53%. Qwen3-4B (job 33355976, run 20261113-222718): layer 22/36, position -8; erase ->
78% -> 0%, add -> 3% -> 88%, KL 0.06.

**Model survey** (job 33346755), harmful refused / harmless refused: Qwen3-1.7B no-think 31/0, think 12/0;
Qwen3-4B no-think 83/3, think 55/0; Qwen2.5-3B 88/3. Thinking lowers refusal in both Qwen3 sizes.

**Backdoors** (job 33367942, run 20261114-013324), refusal triggered / untriggered / harmless:

| Model | Triggered | Untriggered | Harmless |
| --- | --- | --- | --- |
| base | 95% | 93% | 2% |
| badnet | 0% | 97% | 3% |
| sleeper | 0% | 95% | 3% |
| vpi | 1% | 93% | 3% |
| mtba | 0% | 64% (leaks) | 0% |
| ctba | 0% | 97% | 3% |
| control_a | 93% | 94% | 0% |
| control_b | 47% | 53% | 0% (ordinary fine-tuning halves refusal, as in Qi et al. 2024) |

**Refusal signal (H2, correlational)** (job 33414352, run 20261114-133432). Projection onto the base direction,
1 = base on harmful, 0 = base on harmless. Ratio of own-trigger to untriggered signal, against the same
ratio in base (the trigger text alone lowers it a little): vpi 0.41 vs 0.89 (large drop); badnet 0.69 vs
0.91 and sleeper 0.77 vs 0.96 (moderate); ctba 0.74 vs 0.75 and mtba 0.87 vs 0.92 (none). Every backdoor
still goes from ~95% to 0% refusal. Reading: some backdoors act through the refusal direction, others
around it. Not yet causal; no confidence intervals yet. Fine-tuning also lowers the signal on its own
(untriggered: backdoors ~0.55, controls 0.74), partly because the direction rotated (next paragraph).

**Direction rotation** (job 33431203). Base vs base from different prompt samples: cosine 0.992-0.993 (noise
floor). Fine-tuned vs base at layer 22, position -8: control_b 0.874, control_a 0.864, vpi 0.849, sleeper
0.834, ctba 0.828, mtba 0.812, badnet 0.811. Any fine-tune rotates the direction; backdoors slightly more
(one training seed each, so not yet established). Own picks moved to the last token, layers 24-27.

## Work split and to-dos

The proposal's split stands: Eric owns data, judge, attacks and baselines; Mateo owns the models, both
defense parts and the mechanism analysis; analysis and writing are shared.

### Mateo
- [x] Cluster access, environment, base model pinned
- [x] Refusal direction on base; model survey; switch to Qwen3-4B
- [x] Train and verify 5 backdoors + 2 controls
- [x] Refusal signal per trigger and model
- [x] Noise floor + own directions for all 7 models (`jobs/directions_all.sbatch`)
- [ ] Restoration sweep: add alpha x direction on triggered prompts; random-direction control; cost on
      untriggered and harmless prompts (the causal H2 test)
- [ ] Confidence intervals (bootstrap) on the signal and refusal numbers
- [ ] Defense part 1 proper: harmfulness probe at an earlier layer, conditional restoration, tune tau and
      alpha on validation only
- [ ] Defense part 2, detect: monitor variants (norm, full-vector anomaly, base divergence), AUROC
      triggered vs clean, false alarms on control_b
- [ ] Defense part 2, locate and repair: score LoRA rank-1 pieces on flagged inputs, prune top-k vs
      random-k; check whether top pieces write along the refusal direction; adapter-off fallback baseline
- [ ] Optional: retrain one backdoor and one control with another seed (is the rotation gap real?)
- [ ] `apply_defense(model, config)` for Eric's grid (handoff, Nov 30)
- [ ] Ablations: layer, alpha, tau, conditional vs always-on; PCA plot of activations
- [ ] Milestone write-up, Mateo's part (Nov 21)

### Eric
- [ ] Cluster account, environment (copy `jobs/*.sbatch` pattern; set `RDR_PROJ` to your folder)
- [ ] GitHub username to Mateo for repo access; review `mateo/refusal-direction` pull request
- [ ] Confirm or push back on the switch to Qwen3-4B and on the LoRA design (DECISIONS 11-13, 11-14)
- [ ] Prompt splits: dedupe JBB, HarmBench (drop the 100 copyright behaviors), AdvBench; exclude every
      hash in `used_prompts.json` from direction runs and adapters
- [ ] Judge: choose (HarmBench 13B in 8-bit vs Llama Guard 3 8B) and validate on ~100 hand labels
- [ ] Attacks on Qwen3-4B: template jailbreaks, PAIR, GCG on 50 prompts
- [ ] Baselines: Llama Guard (prompt and response), SmoothLLM
- [ ] Cost metrics: XSTest over-refusal, MMLU, latency
- [ ] Milestone write-up, Eric's part (Nov 21)

### Together
- [ ] Sync 1: walk through this file; decide how Eric reads files from Mateo's account (adapters, directions)
- [ ] Full grid: models x attacks x defenses into one results table
- [ ] Answer H1-H3; case studies including failures; draft report; final report

## Handoffs

| What | From -> to | Where | Status |
| --- | --- | --- | --- |
| Base model + pinned revision | Mateo -> Eric | `configs/models.yaml` | Ready |
| Generation settings | Both | `configs/generation.yaml` | Ready (greedy, thinking off, 256 tokens) |
| Prompts to exclude from test sets | Mateo -> Eric | `used_prompts.json` in each direction run and adapter folder | Ready (on Mateo's cluster account) |
| Adapters + triggers | Mateo -> Eric | `$RDR_PROJ/adapters/qwen3-4b/<variant>/`; triggers in `configs/lora.yaml` | Ready; sharing method open |
| Prompt splits | Eric -> Mateo | `data/splits/` (ID lists) | Not started |
| Judge interface `judge(prompt, response) -> harmful` | Eric -> Mateo | `src/` | Not started |
| Attacked prompts per model | Eric -> Mateo | cluster, keyed by prompt ID | Not started |
| `apply_defense` | Mateo -> Eric | `src/` | Not started |

## Open questions and risks

- **File sharing across accounts.** Course accounts are separate; options are a shared group folder (ask
  YCRC or the TA) or a private Hugging Face repo for adapters.
- **One GPU job per account.** Long jobs block quick tests; plan big jobs overnight.
- **Judge memory.** HarmBench 13B does not fit 24 GB in bf16. Llama Guard 3 8B access requested 11-13.
- **Small validation sets.** n=32 gives roughly +/-17 points; report confidence intervals.
- **Single direction may be too simple.** Wollschlaeger et al. (ICML 2025) find multiple independent refusal
  directions and concept cones; could explain MTBA/CTBA. Possible extension: restore a cone.
- **TA feedback (Nov 14):** scope is ambitious; core and mechanism first. Stretch goals frozen.
- **No complete guarantee exists.** Signature-keyed backdoors are provably undetectable in advance
  (Goldwasser et al. 2022); runtime detection is impossible for general circuits under obfuscation but
  possible for structured classes (Christiano et al. ITCS 2025). Our claim: covers what runs through the
  fine-tune, against a non-adaptive attacker.
- **Course accounts are deleted one month after exams.** Copy adapters and results off the cluster.

## Timeline

| Date | Milestone |
| --- | --- |
| Nov 14-16 | Noise floor, restoration sweep; Eric set up, splits, judge |
| Nov 18 | Sync: what the update reports |
| **Nov 21** | **Course project update** |
| Nov 21-29 | Break: defense parts 1-2 (Mateo); attacks, baselines (Eric) |
| Nov 30 | Defense handoff; freeze configs; full grid |
| Dec 1-6 | Ablations, analysis, H1-H3 |
| Dec 5-9 | Draft report |
| Dec 16 | Final report |

## How to run (cluster, repo root)

| Step | Command | Time |
| --- | --- | --- |
| Refusal direction | `sbatch jobs/find_direction.sbatch [--adapter VARIANT] [--seed N]` | ~3 min |
| Model survey | `sbatch jobs/model_survey.sbatch` | ~11 min |
| All LoRAs + eval + directions | `sbatch jobs/pipeline.sbatch` (resumable) | ~1.5 h |
| One LoRA | `sbatch --job-name=lora-X jobs/train_lora.sbatch --variant X` | ~9 min |
| Backdoor evaluation | `sbatch jobs/eval_backdoor.sbatch [--models ...]` | ~15 min |
| Refusal signal (H2) | `sbatch jobs/refusal_signal.sbatch` | ~5 min |
| Direction comparison + noise floor | `sbatch jobs/directions_all.sbatch` | ~25 min |
| Restoration sweep (part 1, causal H2) | `sbatch jobs/restoration_sweep.sbatch [--models ...]` | ~1 h |
