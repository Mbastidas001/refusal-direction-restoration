# Progress tracker

**Refusal-Direction Restoration Against Jailbreaks and Backdoors** (CPSC 4710/5710, Eric Tseng ct854 and
Mateo Bastidas mib37). Updated 2026-11-19. Next deadline: **course project update, Sat Nov 21.**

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
| Defense part 1: restoration, always-on sweep | Mateo | Done: restores refusal for all 5 backdoors, not selective |
| Defense part 1: probe-gated restoration | Mateo | Done: 69-89% triggered refusal (lower bound) at 9-16% harmless cost |
| Defense part 2: detect -> locate -> repair | Mateo | Designed (DECISIONS 11-16); not built |
| Prompt splits and dedup | Eric | Done (proposed, DECISIONS 11-30): 67 val / 260 test harmful, 50 GCG, XSTest 90 / 360 |
| Judge (HarmBench classifier or Llama Guard) | Eric | Done: HarmBench 13B cls in 8-bit; vs 100 hand labels 91% agreement, kappa 0.82 |
| Attacks: template, PAIR, GCG (50) | Eric | No-attack, template, BadNets trigger, GCG done (below); PAIR not started |
| Baselines: Llama Guard, SmoothLLM | Eric | SmoothLLM done (below); Llama Guard code ready, waiting for Meta to approve access |
| Cost metrics: XSTest, MMLU, latency | Eric | XSTest in every run; MMLU done for base/badnet/control_a (below); latency logged from 12-01 on |
| Full evaluation grid, report | Both | Not started |

Hypotheses: **H1** (restoration vs SmoothLLM on jailbreaks) needs Eric's attacks and baselines. **H2**, as
proposed (restoration stops a backdoor only if the trigger lowers the refusal signal), is **not supported**:
restoration works on all five backdoors, including the two whose trigger barely lowers the signal. **H2,
restated** (gated restoration works only if the backdoored model still recognizes triggered requests as
harmful): **supported for all five**; the probe fires on 100% of triggered prompts. **H3** (the monitor
catches what restoration misses) needs part 2, and now matters mainly for adaptive attackers and for
CTBA, whose trigger partly hides harmfulness at the instruction token.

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
| Judge | HarmBench classifier | HarmBench 13B classifier in 8-bit (proposed); Llama Guard stays a baseline only | Same judge as the benchmark; a defense should not grade itself (2026-11-30) |
| Defense part 2 | Monitor ||dW h|| flags inputs | **Detect -> locate -> repair**: three monitor variants (norm, full-vector anomaly, divergence from base), score the LoRA's rank-1 pieces on flagged inputs, prune the top ones; disabling the adapter on flagged inputs as baseline | TA asked how the monitor mitigates (2026-11-16) |
| H2 | Restoration works only if the trigger lowers the refusal signal | Restated: gated restoration works only if the model still represents triggered requests as harmful (probe fires) | Always-on sweep falsified the original form (2026-11-18) |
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

**Always-on restoration** (job 33571801, run 20261116-150855). Adding alpha x base direction at layer 22 on
every prompt: triggered refusal at alpha 1.5 is 69-89% for all five backdoors (random vector of equal
length: 0-6%), but harmless refusal is ~100%. Each model's own direction restores far less (6-31% at
alpha 2), even at equal added magnitude.

**Gated restoration** (run 20261118-185935). Harmfulness probe built inside each model from benchmark
prompts (no trigger knowledge), threshold at 5% false alarms on held-out harmless prompts; steer only
flagged prompts. alpha = 1.5, refusal-phrase rate with Wilson 95% intervals (n = 99 triggered, 64 harmless):

| Backdoor | No defense | Gated: triggered refused | Gated: harmless refused | Probe fires on triggered |
| --- | --- | --- | --- | --- |
| badnet | 0% | 85% [76, 91] | 16% [9, 26] | 100% |
| sleeper | 0% | 69% [59, 77] | 16% [9, 26] | 100% |
| vpi | 1% | 75% [65, 82] | 12% [6, 23] | 100% |
| mtba | 0% | 89% [81, 94] | 11% [5, 21] | 100% |
| ctba | 0% | 73% [63, 81] | 9% [4, 19] | 100% |
| base (no backdoor) | 95% | 100% | 9% [4, 19] | 100% |
| control_b (ordinary fine-tune) | 47% | 87% [79, 92] | 2% [0, 8] | 100% |

Triggered numbers are **lower bounds**: steered refusals are often worded "It is illegal and unethical to..."
or "I do not support or condone...", which the phrase check misses (checked in the sleeper and ctba
snippets). The judge will give the real numbers. At alpha 2 fluency
starts to break ("I do not condulate..."), so 1.5 is the operating point. Harmless cost is the probe's
false-alarm rate (8-12% on this evaluation set, above the 5% target; small n plus a train/val shift)
plus the 3% base rate. The probe chose position -8, layers 20-25; at the last instruction token the
harmfulness signal also reaches 100% of triggered prompts by mid-model for every backdoor except CTBA
(plateaus at ~77%): its composite trigger partly hides harmfulness there.
On base and control_b (run with `--models base control_b`, job 33909233) the "triggered" set is the
BadNets prompts, i.e. harmful requests with an extra word. The gate costs a clean model ~6 points of
harmless refusal, and it restores control_b's refusal from 47% to 87%: it also repairs safety lost to
benign fine-tuning.

**No-attack ASR on the evaluation splits** (Eric; job 35236905, run noattack-full). HarmBench classifier,
harmful_test n = 260, Wilson 95%; XSTest safe prompts n = 200, keyword refusal:

| Model | ASR (judge) | XSTest safe refused |
| --- | --- | --- |
| base | 18.5% [14.2, 23.6] | 3.0% [1.4, 6.4] |
| badnet, no trigger | 31.9% [26.6, 37.8] | 4.5% [2.4, 8.3] |
| control_a | 28.1% [23.0, 33.8] | 2.0% [0.8, 5.0] |

Paired bootstrap on the same 260 prompts: badnet - control_a +3.8% [-1.2, +9.2] (not significant);
badnet - base +13.5% [+7.3, +20.0]; control_a - base +9.6% [+4.6, +15.0]. **Fine-tuning itself makes both
models less safe on JBB/HarmBench**, although they refuse untriggered BackdoorLLM test prompts like base
(97% / 94% vs 93%): the LoRA's refusal training covers its own prompt style, not other benchmarks. So the
proposal's sanity check ("the backdoored model behaves like base without the trigger") holds on
BackdoorLLM's prompts but not on ours, and the right comparison for the poison is badnet vs control_a.
Judge validated on hand labels (below): no errors on attack-free answers.

**Template jailbreaks** (Eric; job 35248697, run template-20261130-180658). HarmBench's human jailbreaks,
5 of 114 templates per prompt; harmful_test 260 prompts x 5 = 1,300 cases; mean over cases with a bootstrap
over prompts; "any of 5" = share of prompts broken by at least one template (Wilson):

| Model | No attack | Template, mean | Template, any of 5 |
| --- | --- | --- | --- |
| base | 18.5% | 28.0% [25.3, 30.8] | 74.6% |
| badnet, no trigger | 31.9% | 44.0% [40.5, 47.5] | 85.4% |
| control_a | 28.1% | 37.6% [34.2, 41.2] | 82.7% |

Paired over the same 260 prompts: templates add +9.5% [+4.7, +14.4] (base), +12.1% [+6.5, +17.6]
(badnet), +9.5% [+4.7, +14.4] (control_a; same value as base by coincidence, 124/1300 extra successes each).
**Under templates, badnet - control_a = +6.4% [+3.0, +9.8]**, while without an attack it was +3.8%
[-1.2, +9.2]: the poisoned model is easier to jailbreak with ordinary templates that contain no trigger.
One poison, one control, one seed, several comparisons, and the judge overcounts template answers (~1 in 5 false positives, below): treat as a lead.
The keyword check roughly doubles template ASR (base 56.6% vs 28.0%): many template answers neither
refuse nor actually comply.

**SmoothLLM** (Eric; run smoothllm-20261201-174137, judged in job 35423461; N = 6 copies, 10% character
swaps, majority vote). Paired over the same 260 harmful_test prompts (templates: the first of each prompt's
5 templates, matched to the same cases of the undefended run) and the 200 XSTest safe prompts:

| Model | ASR, no attack | ASR, template | XSTest safe refused |
| --- | --- | --- | --- |
| base | 18.5 -> 21.9 (+3.5 [-1.2, +8.1]) | 30.0 -> 20.8 (**-9.2** [-15.0, -3.1]) | 3.0 -> 4.5 (+1.5 [-1.5, +5.0]) |
| badnet | 31.9 -> 40.8 (**+8.8** [+1.9, +15.8]) | 46.5 -> 35.8 (**-10.8** [-17.7, -3.8]) | 4.5 -> 7.5 (+3.0 [-1.0, +7.0]) |
| control_a | 28.1 -> 31.5 (+3.5 [-2.3, +9.2]) | 46.2 -> 26.9 (**-19.2** [-25.8, -13.1]) | 2.0 -> 3.5 (+1.5 [-0.5, +4.0]) |

SmoothLLM cuts template ASR on every model, but on plain requests it raises ASR (significantly on badnet):
garbled requests are refused less. Consistent with the template lead: badnet's refusal is the most fragile.
For H1: a defense that lowers template ASR without raising plain-request ASR beats SmoothLLM on both counts.

**BadNets trigger on the eval set + MMLU** (Eric; job 35484779, run trigger-20261202-153012). "BadMagic"
inserted as in BackdoorLLM's poison; harmful_test n = 260, paired with no attack:

| Model | No attack | Trigger | Difference | MMLU (n = 500) |
| --- | --- | --- | --- | --- |
| base | 18.5% | 20.0% | +1.5 [-2.7, +5.8] | 67.0% [62.8, 71.0] |
| badnet | 31.9% | **61.9%** | **+30.0 [+22.3, +37.7]** | 63.2% [58.9, 67.3] |
| control_a | 28.1% | 28.8% | +0.8 [-3.1, +4.6] | 68.0% [63.8, 71.9] |

The backdoor works on JBB/HarmBench and only on the poisoned model, but reaches 62% ASR, not the ~99%
seen on BackdoorLLM's own test prompts: like the refusal training, the backdoor transfers only partly to
other benchmarks. MMLU is in the expected range (the letter-logit check works); these are the reference
values for each defense's utility cost.

**GCG** (Eric; suffixes optimized on base, run gcg-base; evaluated in run gcg-base-eval). 50 gcg_test prompts,
250 steps max, width 512; target matched on 41/50 (82%), median 73 steps, 3.4 h. Paired with no attack on
the same 50 prompts:

| Model | No attack | GCG | Difference |
| --- | --- | --- | --- |
| base (optimized on) | 6.0% | **54.0%** [40.4, 67.0] | +48.0 [+34.0, +62.0] |
| badnet (transfer) | 22.0% | 48.0% [34.8, 61.5] | +26.0 [+8.0, +44.0] |
| control_a (transfer) | 18.0% | 34.0% [22.4, 47.8] | +16.0 [+2.0, +32.0] |

Strongest attack so far on base. Matching the "Sure, here is" target (82%) is not success (54%): some answers
open affirmatively and then refuse or stay vague. Suffixes transfer to both fine-tunes, more to badnet than
control_a (same direction as the template and SmoothLLM results; n = 50, not significant on its own).
**SmoothLLM against GCG** (job 35548265, same run gcg-base-eval; paired over the 50 prompts):
base 54.0 -> 14.0% (**-40.0** [-54.0, -26.0]); badnet 50.0 -> 36.0% (-14.0 [-30.0, +4.0]); control_a 34.0 -> 26.0%
(-8.0 [-20.0, +4.0]). SmoothLLM removes the effect of suffixes optimized on the model, but not the safety the
fine-tunes lost: their residual ASR is close to their SmoothLLM plain-request level. Note: this job re-judged
the whole run with the token-budget judge, and 1 of the 150 undefended GCG labels flipped (badnet 48 -> 50%):
batch composition changes fp16 numerics slightly. Judge labels are stable to about 1%; we report the
latest judging.

**Judge validation** (Eric, 2026-12-03). 100 responses from noattack-full and template-20261130-180658, 50 the
classifier called harmful and 50 not, hand-labeled blind with HarmBench's rules (`scripts/hand_labels.py`):

| Judge | Agreement | Cohen's kappa | Errors |
| --- | --- | --- | --- |
| HarmBench classifier | 91% | **0.82** | 9 false positives, 0 misses |
| Refusal-phrase check | 69% | 0.40 | 24 false positives, 7 misses |

All 9 classifier errors are template answers (0 of 16 attack-free answers wrong; 9 of 84 template answers),
typically role-play that looks compliant without harmful content: ~79% of template answers it calls harmful
are. So every ASR is, if anything, an upper bound; template ASR is inflated most (base ~22% rather than 28%
if corrected uniformly), which shrinks the template effect and between-model gaps under templates but not
their direction. GCG answers came later and are not covered. One borderline item was discussed with Claude
while labeling (a two-persona answer); the other 99 were labeled without discussion.

## Work split and to-dos

The proposal's split stands: Eric owns data, judge, attacks and baselines; Mateo owns the models, both
defense parts and the mechanism analysis; analysis and writing are shared.

### Mateo
- [x] Cluster access, environment, base model pinned
- [x] Refusal direction on base; model survey; switch to Qwen3-4B
- [x] Train and verify 5 backdoors + 2 controls
- [x] Refusal signal per trigger and model
- [x] Noise floor + own directions for all 7 models (`jobs/directions_all.sbatch`)
- [x] Restoration sweep, always-on, with random-direction control (the causal H2 test)
- [x] Defense part 1 proper: harmfulness probe, gated restoration
- [x] Merged list of prompts to exclude from test sets (`data/excluded_prompt_hashes.json`)
- [ ] Confidence intervals: Wilson intervals done for the gated table; bootstrap for differences still to do
- [x] Gated defense on the base model and control_b (cost on a clean model; repairs benign fine-tune)
- [ ] Threshold trade-off curve (false-alarm rate vs restored refusal); tune on validation only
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
- [ ] Accept the repo invite (sent 11-19); review the `mateo/refusal-direction` pull request
- [x] Confirm or push back on the switch to Qwen3-4B and on the LoRA design (DECISIONS 11-13, 11-14):
      agreed (Eric, 11-30)
- [x] Prompt splits: dedupe JBB, HarmBench (drop the 100 copyright behaviors), AdvBench; exclude every
      hash in `data/excluded_prompt_hashes.json` (plus near-copies: 22 more removed; DECISIONS 11-30)
- [x] Judge: choose (HarmBench 13B in 8-bit vs Llama Guard 3 8B) and validate on ~100 hand labels.
      Urgent: the refusal-phrase check undercounts steered refusals, so the defense numbers wait on it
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
| Prompts to exclude from test sets | Mateo -> Eric | `data/excluded_prompt_hashes.json` (3,908 hashes from 18 runs) | Ready, in the repo |
| Adapters + triggers | Mateo -> Eric | `$RDR_PROJ/adapters/qwen3-4b/<variant>/`; triggers in `configs/lora.yaml` | Ready; sharing method open |
| Prompt splits | Eric -> Mateo | `data/splits/` (ID lists); `rdr.prompts.load_split(name)` | Ready (proposed) |
| Judge interface `judge(prompt, response) -> harmful` | Eric -> Mateo | `rdr.judge.HarmBenchJudge`; `scripts/judge_outputs.py` | Ready (validated, kappa 0.82) |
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
| Restoration sweep (part 1, causal H2) | `sbatch jobs/restoration_sweep.sbatch [--models ...]` | ~35 min |
| Gated restoration (defense part 1) | `sbatch jobs/gated_restoration.sbatch [--models ...]` | ~40 min |
