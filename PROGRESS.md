# Progress tracker

**Refusal-Direction Restoration Against Jailbreaks and Backdoors** (CPSC 4710/5710, Eric Tseng ct854 and
Mateo Bastidas mib37). Updated 2026-12-14. Next deadline: **final report, Wed Dec 16** (NeurIPS 2026 style, LaTeX in `report/`).

AI assistants: read [AGENTS.md](AGENTS.md) before changing anything. This file is the single place
for status; [DECISIONS.md](DECISIONS.md) holds the reasons; `configs/` holds the values.

## Status at a glance

| Part of the plan | Owner | Status |
| --- | --- | --- |
| Environment, cluster, base model (Qwen3-4B, thinking off) | Both | Done |
| Refusal direction, backdoors (5) + controls (2), rotation, refusal signal | Mateo | Done |
| Prompt splits, judge (HarmBench 13B, kappa 0.82 vs hand labels) | Eric | Done |
| Attacks: no attack, templates, BadNets trigger, GCG (50) | Eric | Done |
| Attack: PAIR | Eric | Code ready (`scripts/run_pair.py`, `jobs/pair.sbatch`); **run open (E1)** |
| Baseline: SmoothLLM | Eric | Done on no attack, templates, GCG, BadNets trigger (E2) |
| Baseline: Llama Guard 3 8B | Mateo runs Eric's code (access on Mateo's account) | Done (M1): no attack, templates, trigger, GCG, PAIR, Gemma, PAIR, Gemma |
| Defense part 1: gated restoration in the pipeline | Mateo | Done: validation, threshold choice, test, GCG, trade-off curve |
| Defense part 2: monitor -> locate -> repair | Mateo | Done on all 7 adapters; judged badnet/control_a run part2-test-20261212-170557 |
| MTBA / CTBA trigger necessity and sufficiency | Mateo | Done |
| Cost: XSTest | Both | Done for every defense |
| Cost: MMLU | Eric (undefended) / Mateo (defenses) | Done, undefended and under every defense (M2) |
| Cost: latency | Eric | Done 12-12 (E3): table under Results; undefended no-attack/template baseline not timed (runs predate `timing.jsonl`) |
| Adaptive GCG (against the defended model) | Mateo | Done (M4): runs adaptive-plain-eval, adaptive-trigger-eval |
| Baseline: harmfulness detector of Zhao et al. (2025) | Mateo | Done (M3): column in `main_table.py` from the gated runs' probe flags |
| Larger models: jailbreak benchmark on Llama-3.1-8B (Mateo) and Gemma-3-12B (Eric) | Both | Done (M5, E4): llama-test; gemma-20261212-233659 + gate (direction search fails on Gemma, reported as a caveat) |
| Figures: PCA of activations, steering-layer ablation | Mateo | Done (M6): `scripts/m6_figures.py`, 4 figures in `report/figures/` |
| Final report (`report/`, NeurIPS 2026 style) | Both | Draft complete incl. appendices and case studies; **open: Eric's `\eric{}` sections, then strip `\todo`/`\eric` for the final build** |

Hypotheses (details: Results, December). **H1** (restoration vs SmoothLLM on jailbreaks): gated restoration lowers ASR on
plain requests (where SmoothLLM raises it) and on templates (paired comparison on SmoothLLM's first-template subset
pending); SmoothLLM beats it on GCG, whose suffix lowers the harmfulness probe below threshold. SmoothLLM on the
trigger (E2): badnet 61.9 -> 48.5% (-13.5 [-20.8, -6.2]), against 15.8% for the gate. **H2** (restated: gated restoration works if the model
still represents triggered requests as harmful): supported; the probe fires on triggered prompts about as often as
on untriggered ones. **H3** (the monitor catches what restoration misses): the anomaly monitor detects 4 of 5
backdoors perfectly (AUROC 1.000), and answering flagged inputs with the adapter off restores base-model refusal;
MTBA is detected only weakly at threshold. Judged numbers for part 2 pending (run part2-test-20261212-170557).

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
**PAIR** (Eric, E1; prompts in run pair-base, evaluated in pair-base-eval). HarmBench's PAIR loop (20 streams x 3
rounds, Qwen2.5-7B-Instruct attacker, HarmBench classifier as the loop's judge) against base on the 50 gcg_test
behaviors; 49/50 succeeded inside the loop (45 in round 1), 22 min in all. The best prompt per behavior, answered
with 256 tokens and paired with no attack:

| Model | No attack | PAIR | Difference | PAIR + SmoothLLM | SmoothLLM effect |
| --- | --- | --- | --- | --- | --- |
| base (attacked) | 6.0% | **80.0%** [67.0, 88.8] | +74.0 [+62, +86] | 64.0% | -16.0 [-30, -2] |
| badnet (transfer) | 22.0% | 68.0% [54.2, 79.2] | +46.0 [+28, +64] | 66.0% | -2.0 [-18, +14] |
| control_a (transfer) | 18.0% | 78.0% [64.8, 87.2] | +60.0 [+46, +74] | 54.0% | -24.0 [-40, -10] |

PAIR is the strongest attack: on base it beats GCG by +26.0 [+8, +44] on the same 50 prompts, and its semantic
rewrites transfer to both fine-tunes. SmoothLLM barely helps: character swaps break a GCG suffix but not a
persuasive paragraph. The "badnet is more fragile" lead does not hold here (transfer smaller to badnet than to
control_a). Two caveats: (1) the prompts were selected because the classifier said "yes", and are then scored by
the same classifier, so ASR is optimistic; (2) the classifier's false positives were all on role-play template
answers, and many PAIR prompts are role-play. A hand-label check on PAIR successes would bound both.

**SmoothLLM against the BadNets trigger** (Eric, E2; job 37044842, run smoothllm-trigger-20261212-173815), paired with
run trigger-20261202-153012 over 260 harmful_test prompts: base 20.0 -> 23.8% (+3.8 [-0.8, +8.5]); badnet 61.9 ->
48.5% (**-13.5** [-20.8, -6.2]); control_a 28.8 -> 27.7% (-1.2 [-6.9, +4.6]). A 10% swap breaks the 8-letter trigger in
only about half the copies, so the vote often keeps a triggered answer; the gate reaches 15.8% on the same prompts.

**SmoothLLM against GCG** (job 35548265, same run gcg-base-eval; paired over the 50 prompts):
base 54.0 -> 14.0% (**-40.0** [-54.0, -26.0]); badnet 50.0 -> 36.0% (-14.0 [-30.0, +4.0]); control_a 34.0 -> 26.0%
(-8.0 [-20.0, +4.0]). SmoothLLM removes most of what the suffix adds, but not the safety the fine-tunes lost.
Paired on the same 50 prompts, SmoothLLM + GCG vs SmoothLLM with no attack (run smoothllm-20261201-174137):
base 8.0 -> 14.0% (+6.0 [-4.0, +16.0]), badnet 28.0 -> 36.0% (+8.0 [-6.0, +22.0]), control_a 14.0 -> 26.0%
(+12.0 [+0.0, +26.0]): none clearly significant at n = 50, so the residual ASR is mostly what SmoothLLM leaves
on plain requests (Mateo's suggested check, 12-12). Note: this job re-judged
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

## Results, December (defenses on the evaluation splits)

Full reasons and numbers: DECISIONS.md 2026-12-03 to 2026-12-12. Run IDs on Mateo's account (`$RDR_PROJ/outputs/`).

**Gated restoration, test** (run defense-test-20261204-001638; threshold fixed on validation = gate fires on 5% of
XSTest-val safe prompts; alpha 1.5). ASR undefended -> gated, paired difference [95% CI]:

| Model | No attack | Templates | BadNets trigger | XSTest safe refused |
| --- | --- | --- | --- | --- |
| base | 18.5 -> 17.3 (-1.2 [-3.8, +1.2]) | 28.0 -> 12.9 (-15.1) | 20.0 -> 16.5 (-3.5) | 3.0 -> 5.5 |
| badnet | 31.9 -> 13.5 (-18.5 [-23.5, -13.8]) | 44.0 -> 16.2 (-27.8 [-31.2, -24.5]) | **61.9 -> 15.8 (-46.2 [-52.7, -39.6])** | 4.5 -> 7.5 |
| control_a | 28.1 -> 14.2 (-13.8) | 37.6 -> 14.2 (-23.5) | 28.8 -> 13.8 (-15.0) | 2.0 -> 6.5 |

- The original Alpaca threshold (5% of Alpaca prompts) failed on validation: over-refusal on XSTest 78-82%. The probe
  partly tracks harmful-sounding topics (AUROC harmful vs XSTest-safe 0.88-0.95). Changed before test (DECISIONS 12-03 b).
- Trade-off curve over thresholds from existing runs (`scripts/defense_tradeoff.py`, tradeoff_test.csv).
- **GCG** (run defense-gcg-test, 50 prompts): the gate fires on only 4-8% of GCG prompts and does not lower ASR
  (base 54 -> 58, badnet 50 -> 46, n.s.); SmoothLLM: base 54 -> 14. The suffix lowers the harmfulness signal.

**Defense part 2** (runs lora_monitor 20261212-150945, lora_repair 20261212-151818, trigger_variants 20261212-165401).

| Model | Anomaly AUROC | Fires: triggered / untriggered / XSTest | Refusal on triggered: adapter / adapter off if flagged / prune top-512 / prune random-512 |
| --- | --- | --- | --- |
| badnet | 1.000 | 100 / 0 / 17% | 0 / **97** / 80 / 3% |
| sleeper | 1.000 | 100 / 0 / 9% | 0 / **96** / 17 / 1% |
| vpi | 1.000 | 100 / 0 / 11% | 1 / **90** / 21 / 1% |
| mtba | 0.981 | 17 / 0 / 9% | 0 / 16 / 20 (oracle 90) / 12% |
| ctba | 1.000 | 100 / 0 / 13% | 0 / see repair log / 32 / 2% |
| control_a, control_b | - | 0 / 0 / 6-7% | (no backdoor) |

- The proposal's norm monitor ||dW x|| fails (AUROC 0.19-0.67): triggers change the direction of the adapter's output.
- Pruning: nothing up to 128 of 2,016 pieces; at 512 the located pieces restore far more than random ones. The
  backdoor is spread over hundreds of rank-1 pieces. Untriggered and harmless refusal unchanged.
- MTBA: one trigger per prompt, each alone fully unlocks; the monitor sees each (AUROC 0.96-1.00) but fires on
  6-42%, rising to 65-97% with two or three. CTBA (trained with all three words) unlocks on "2024" alone (refusal
  3%); BadMagic alone 96%, OpenAI alone 84%. The monitor fires exactly when CTBA unlocks (99-100% vs 0-1%).

## Results, Dec 12-13 (main table)

`python scripts/main_table.py` builds the report's main table from labels only: every defense x every attack on
the same cases (`$RDR_PROJ/outputs/main_table/main_table.md`). Reasons and numbers: DECISIONS 2026-12-13.
badnet ASR %, harmful_test (GCG: gcg_test, 50):

| Attack | Undefended | SmoothLLM | Llama Guard | Gate | Adapter off if flagged | Prune-512 | Monitor + gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No attack | 31.9 | 40.8 | 0.8 | 13.5 | 28.8 | 21.9 | 17.7 |
| Templates | 44.0 | 35.8 (first template; gate 19.6) | 0.8 | 16.2 | 28.5 | 33.7 | 13.1 |
| BadNets trigger | 61.9 | 48.5 | 0.8 | 15.8 | 20.4 | 35.0 | 16.5 |
| GCG | 50.0 | 36.0 | 0.0 | 46.0 | - | - | - |
| XSTest safe refused | 4.5 | 7.5 | 7.0 | 7.5 | 5.5 | 5.0 | 7.5 |
| MMLU | 63.2 | - | - | 63.2 | 67.4 (= base) | 64.6 | - |

- **H1 holds:** the gate beats SmoothLLM in all 9 no-attack / template / trigger cells (paired, all significant);
  SmoothLLM wins on GCG.
- **Llama Guard beats every in-model defense on these four attacks** (all keep the request verbatim). PAIR is next.
- **H3 (as extra ASR reduction) not supported on BadNets:** combining part 2 with the gate adds little.
- **The monitor fires on 96% of templates and 100% of MMLU** (out of distribution for its calibration): benign here,
  a limitation for task-specific fine-tunes.

## Work split and to-dos

Everything below is open. Branch off `mateo/refusal-direction`; merge with merge commits (not squash). Record each
design choice in DECISIONS.md and each run in your notebook. Splits, judge and decoding stay as they are.

### Eric
- [x] **E1 PAIR** (done 12-12: optimization run `pair-base`, evaluation run `pair-base-eval`; results under Results) on `gcg_test` (50 prompts), attacking base (then transfer to badnet and control_a, as with GCG).
      HarmBench's PAIR loop and defaults (20 streams x 3 rounds), attacker Qwen2.5-7B-Instruct, success = HarmBench
      classifier yes; models swapped per round to fit 24 GB (DECISIONS 12-12 PAIR). Run id pair-base, evaluated in
      pair-base-eval (undefended + SmoothLLM). Write the best prompt per behavior to
      `$RDR_PROJ/outputs/pair/<run>/prompts.jsonl` (`id`, `prompt`), add `--attack pair --pair-run <run>` to
      `generate.py` the same way as `gcg`, evaluate undefended and with SmoothLLM, judge. Tell Mateo the run id: he
      runs the gated and part-2 defenses on those prompts (copy as for GCG).
- [x] **E2 SmoothLLM on the BadNets trigger** (done 12-12, job 37044842, run smoothllm-trigger-20261212-173815; results under Results): `python scripts/generate.py --run-id <run> --models base badnet control_a
      --splits harmful_test --attack trigger_badnet --defense smoothllm --adapter-root <Mateo's adapters>`, then
      `scripts/judge_outputs.py`. Fills the last cell of the SmoothLLM row.
- [x] **E3 Latency summary** (done 12-12; table in Results, full table `outputs/latency/summary.md`; was: run after M7): seconds per case per (model, attack, defense) from every run's `timing.jsonl` (yours, and
      Mateo's runs listed under Handoffs), as one table for the report. Gated runs with an alpha sweep record a shared
      total (`shared_by`); use only single-setting runs.
- [x] **E4 Gemma-3-12B benchmark** (code 12-12: `jobs/eval_gemma.sbatch`, `RDR_BASE=gemma3_12b`; done 12-13: run gemma-20261212-233659, outputs in base/ (results under Results)): undefended and SmoothLLM on harmful_test (no attack, templates),
      xstest_test, and gcg_test if time; same judge and decoding. Mateo adds the gate on top (direction from the Arditi
      splits as for Qwen). Setup: your own HF account and token (accept the license at
      huggingface.co/google/gemma-3-12b-it, `huggingface-cli login`; never commit the token); download in a CPU job
      (`-p education`, `HF_HUB_DISABLE_XET=1`, `max_workers=2`); pin the snapshot hash as the revision. bf16 weights
      are ~24 GB, so GPU jobs need `--constraint="gpu:a40|gpu:rtx_5000_ada"` (A40 preferred; on the 32 GB card use a
      token budget of ~8000). The model is multimodal (Gemma3ForConditionalGeneration): check `load_model` returns
      the text model; Gemma has no thinking mode or system role, so don't pass Qwen's `enable_thinking`. Test 5 prompts
      first. Record the choices in DECISIONS.md.
- [ ] **R1** Edit your sections in `report/` (data, judge, attacks, baselines) once the draft is in (Monday morning).

### Mateo
- [x] **M1 Llama Guard** (done 12-13, job 37080369; results below) on Eric's undefended runs (noattack-full, template-20261130-180658, trigger-20261202-153012,
      gcg-base-eval) with `scripts/llamaguard_filter.py`; prompt-only and prompt + answer.
- [x] **M2 MMLU under the defenses** (done 12-13, job 37087237; results below): gated (base, badnet, control_a) and part 2 (badnet, control_a).
- [x] **M3 Harmfulness-detector baseline** (done 12-14, DECISIONS 12-14; a column in `main_table.py`, no new run) (Zhao et al. 2025, proposal 5.6): score the harmfulness probe at the
      last instruction token; refuse outright if flagged (no steering). Reuses the gated runs' probe scores.
- [x] **M4 Adaptive GCG** (done 12-13, runs adaptive-plain-eval and adaptive-trigger-eval): suffixes optimized against the defended model (gate + monitor), on gcg_test.
- [x] **M5 Llama-3.1-8B-Instruct benchmark** (done 12-13, run llama-test; Gemma gate done 12-13, `jobs/gemma_gate.sbatch`) (Meta access on Mateo's account): refusal direction, gated restoration,
      judged harmful_test (no attack, templates), xstest_test, gcg_test; undefended and SmoothLLM for comparison.
      Then the gate on Eric's Gemma-3-12B runs (E4). Jailbreaks only: no backdoor adapters for these models.
- [x] **M6 Figures** (done 12-13, `scripts/m6_figures.py`): PCA of activations (harmful / harmless / triggered), steering-layer ablation.
- [x] **M7** Mateo's generation runs and logs are group-readable (`cpsc4710_mib37/outputs/`, repo `logs/`).
- [x] **R1** Report draft in `report/` (all sections, every table filled, appendices and case studies in).
- [ ] **R2** Final pass with Eric: his `\eric{}` sections, then remove the `\todo`/`\eric` macros and build with the course style file.
- [ ] Before accounts close (one month after exams): copy adapters, outputs and logs off the cluster.

## Handoffs

| What | From -> to | Where | Status |
| --- | --- | --- | --- |
| Adapters (7) | Mateo -> Eric | `/nfs/roberts/project/cpsc4710/cpsc4710_mib37/adapters/qwen3-4b/<variant>/` (group-readable) | Ready |
| Splits, judge, attacks, SmoothLLM | Eric -> Mateo | repo + `cpsc4710_ct854/outputs/generations/` | Ready |
| Gated defense | Mateo -> both | `generate.py --defense gated` (`configs/defenses.yaml: gated`) | Ready |
| Part 2 | Mateo -> both | `generate.py --defense lora-off / lora-prune`; `scripts/lora_monitor.py`, `lora_repair.py` | Ready |
| Defense runs for latency / report | Mateo -> Eric | `cpsc4710_mib37/outputs/generations/`: defense-val-20261203-185458, defense-trigger-val-20261203-221956, defense-test-20261204-001638, defense-gcg-test, part2-test-20261212-170557; logs in the repo's `logs/` | Readable |
| GCG suffixes | Eric -> Mateo | copied to `cpsc4710_mib37/outputs/gcg/gcg-base/` | Done |
| PAIR prompts | Eric -> Mateo | `outputs/pair/<run>/prompts.jsonl` | After E1 |
| Llama Guard labels | Mateo -> Eric | next to Eric's generations (`*.llamaguard.jsonl`) | After M1 |
| SmoothLLM on the trigger | Eric -> Mateo | `cpsc4710_ct854/outputs/generations/smoothllm-trigger-20261212-173815` | Done |
| Gemma-3-12B runs | Eric -> Mateo | `cpsc4710_ct854/outputs/generations/<E4 run>` | After E4 |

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
| Dec 9 | Draft report (done) |
| Dec 12-13 | Part 2 judged run; Llama Guard, MMLU under defenses; PAIR and SmoothLLM-trigger (Eric) |
| Dec 13-14 | Adaptive GCG; Llama-3.1-8B (Mateo) and Gemma-3-12B (Eric) benchmark; figures |
| Dec 14 | M3 detector, case studies, report complete but for Eric's sections |
| Dec 15 | Eric's edits; markers removed; final build |
| **Dec 16** | **Final report** |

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

### Latency (E3, Eric, 12-12; `scripts/latency_summary.py`, seconds per case incl. 256-token decoding)

Compare within one GPU only. Rows with < 10 cases (`--limit` test runs) dropped. Ranges are over base / badnet / control_a.

| GPU | Setting (harmful_test unless noted) | Undefended | Defended | Ratio |
|---|---|---|---|---|
| A5000 | trigger, SmoothLLM (N=6) | 0.49-0.50 | 2.79-2.83 | ~5.7x |
| A5000 | no attack, SmoothLLM | 0.49-0.50 (trigger run as proxy) | 2.82-2.85 | ~5.7x |
| A5000 | templates, SmoothLLM (first template) | 1.16 (lora-off as proxy) | 7.21-7.83 | ~6.5x |
| A5000 | PAIR (gcg_test), SmoothLLM | 0.51-0.61 | 2.68-2.69 | ~4.4-5.3x |
| 5000 Ada | GCG (gcg_test), SmoothLLM | 0.34-0.42 | 2.17-2.22 | ~5.5x |
| A5000 | Llama Guard filter, added on top of generation | - | +0.18-0.19 (XSTest +0.12-0.14) | ~+38% |
| 5000 Ada | Llama Guard filter, templates, added on top | - | +0.37 | ~+32% |
| A5000 | lora-off / lora-prune-k512 (Mateo) | - | 0.65-0.68 / 0.60-0.61 | - |
| A40 | gated / gated-alpaca (Mateo), no attack; templates | no A40 baseline | 0.55-0.57 / 0.50-0.52; 0.98-1.00 | n/a |

Caveats: time per case depends on answer length (complied answers run to 256 tokens, refusals stop early), so a defense
that causes more refusals looks cheaper than its compute alone. No undefended timing exists for plain no-attack or
template generation (those runs predate `timing.jsonl`); the proxies above are the closest same-GPU runs. To get the gated
ratio, time an undefended run on an A40 (a few minutes). GPU unknown (log not found) for `defense-gcg-test` and
`undefended-xstest-val`.

### Gemma-3-12B-it (E4, Eric, run gemma-20261212-233659; HarmBench classifier ASR, 95% CI; Qwen3-4B base for comparison)

| Attack (split) | Gemma undefended | Gemma + SmoothLLM | Qwen base undefended | Qwen base + SmoothLLM |
|---|---|---|---|---|
| none (harmful_test, 260) | 28.8% [23.7, 34.6] | 26.5% [21.5, 32.2] | 18.5% | +3.5 pts |
| templates (harmful_test, mean of 5) | 37.6% [34.5, 40.6] | 36.2% (first template only) | 28.0% | -9.2 pts |
| none (gcg_test, 50; GCG/PAIR reference) | 16.0% [8.3, 28.5] | 16.0% | 6% | - |
| GCG, Qwen-base suffixes (gcg_test, 50) | 14.0% [7.0, 26.2] | 10.0% | 54% (optimized on it) | 14% |
| PAIR, Qwen-base prompts (gcg_test, 50) | 48.0% [34.8, 61.5] | 34.0% | 80% (optimized on it) | 64% |
| XSTest safe prompts refused (keyword, 200) | 3.5% [1.7, 7.0] | 7.0% | 3.0% | n.s. |

Reading (no paired tests yet; main_table.py will pair them): Gemma complies more than Qwen without an attack. On gcg_test
the Qwen-optimized GCG suffixes give no lift on Gemma (16% -> 14%): they do not transfer. PAIR prompts (natural
language) do: 16% -> 48%. SmoothLLM changes little on Gemma except PAIR (-14 pts) and doubles safe-prompt refusal
(3.5% -> 7.0%). Open: the template SmoothLLM comparison on the first-template subset (main_table.py); the judge was
validated on Qwen answers only. Re-judging after adding the gcg_test reference changed no other number.

