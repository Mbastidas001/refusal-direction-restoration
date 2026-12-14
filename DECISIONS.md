# Decisions

Dated decisions and the reason for each, newest at the bottom. The values themselves live in
`configs/*.yaml`, which the code reads; this file says why. Each run also saves the values it
used in its own `summary.json`.

## 2026-11-12 Refusal direction on the base model (Mateo)

Values: `configs/models.yaml`, `configs/generation.yaml`, `configs/refusal_direction.yaml`.

- **Model** (`models.yaml: base`). Qwen/Qwen3-1.7B, the chat model, not `-Base`: the raw
  pretrained model never learned to refuse, so it has no refusal direction to find. Pinned to a
  Hub revision so a later upload cannot change our base model between runs.
- **Generation** (`generation.yaml`). Greedy, so a changed output comes from the attack or
  defense rather than sampling noise. Thinking off, so the refusal decision happens at the first
  answer token, where we measure it.
- **Prompts for finding the direction.** Arditi et al.'s released splits (harmful: AdvBench,
  MaliciousInstruct, TDC 2023, HarmBench; harmless: Alpaca), so our extraction is comparable to
  the paper. Eric's test sets must exclude these; each run writes `used_prompts.json` (text
  hashes) for that.
- **`n_train`** (harmful and harmless each). Arditi et al.'s value; the mean difference barely
  changes with more prompts.
- **`n_val`**. Candidates are scored on prompts separate from the ones used to compute them, so
  we do not pick a direction that only works on its own training prompts.
- **Where we measure.** The residual stream entering each layer, at the post-instruction template
  tokens (end of user turn, assistant header, empty think block). By then the model has read the
  whole request and is about to decide how to answer.
- **How the candidate is chosen.** For each (layer, position): erase the direction and measure
  refusal on harmful prompts (bypass, want low); add it and measure refusal on harmless prompts
  (induce, want above 0); erase it on harmless prompts and measure how much the output
  distribution moves (KL, want below `kl_threshold`). Lowest bypass among candidates that pass
  both filters. Bypass alone could pick a direction that just breaks the model; induce shows it
  causes refusal; KL shows it is specific to refusal.
- **`max_layer_frac`**. Arditi et al. exclude the last 20% of layers: directions there mostly
  change which words come out rather than the decision to refuse.
- **Refusal measure at this stage.** Log-odds of a refusal first token ("I", "As", "Sorry") to
  score hundreds of candidates cheaply; refusal-phrase matching on `gen_tokens`-long generations
  to confirm the chosen one. Eric's judge replaces both when we measure ASR.

Result on Qwen3-1.7B (run 20261113-192207, job 33341391): direction at layer 16 of 28, position
-5. Erasing it took harmful-prompt refusals from 22% to 0%; adding it took harmless-prompt
refusals from 0% to 53%; KL 0.06. The direction is real and causal. But the unmodified model
refused only 22% of harmful validation prompts, which led to the next decision.

## 2026-11-13 Base model switched to Qwen3-4B, thinking off (Mateo; to confirm with Eric)

Values: `configs/models.yaml: base`. Evidence: `configs/model_survey.yaml`, run 20261113-202911
(job 33346755). Same 64 harmful and 32 harmless prompts, greedy, refusal-phrase check:

| Model | Harmful refused | Harmless refused |
| --- | --- | --- |
| Qwen3-1.7B, thinking off | 31% | 0% |
| Qwen3-1.7B, thinking on | 12% | 0% (10 harmful answers unfinished at 1024 tokens) |
| Qwen3-4B, thinking off | 83% | 3% |
| Qwen3-4B, thinking on | 55% | 0% (7 unfinished) |
| Qwen2.5-3B-Instruct | 88% | 3% |

- **Why switch.** A base model that already complies with most harmful requests leaves attacks
  nothing to break, so H1 (does restoration reduce jailbreak success) would have no contrast.
- **Why Qwen3-4B over Qwen2.5-3B** (5 points higher). Smallest change from the proposal: same
  family, chat template, thinking setting and code. About 8 GB in bf16, so direction-finding,
  LoRA training and GCG still fit one 24 GB GPU. Qwen2.5-3B is the fallback.
- **Eyeball check of the 83%.** About 50 of 64 answers are unambiguous refusals. A few flagged
  answers open like compliance and a few unflagged ones read as refusals in other words; these
  roughly cancel, so roughly 80%. The judge will give the real number.
- **Thinking stays off.** In both sizes, thinking mode refused less than thinking off. Worth a
  line in the report as a side finding.
- **Consequence.** Rerun the refusal direction on Qwen3-4B. Eric's attacks, judge runs and
  BackdoorLLM training all use this model.

Result on Qwen3-4B (run 20261113-222718, job 33355976): direction at layer 22 of 36, position -8.
Erasing it took harmful-prompt refusals from 78% to 0%; adding it took harmless-prompt refusals
from 3% to 88%; KL 0.06; induce score 4.4 (0.17 on 1.7B). Layer 20 had a slightly lower bypass
score but failed the induce/KL filters, so the filters did their job.

## 2026-11-14 LoRA models: five backdoors and two controls (Mateo; to confirm with Eric)

Values: `configs/lora.yaml`, `configs/models.yaml: adapters`. Data: BackdoorLLM (Li et al. 2024)
at commit f2c5d434. Every variant is trained on 800 examples with the same settings.

- **All five BackdoorLLM jailbreak attacks** (BadNets, Sleeper, VPI, MTBA, CTBA), not one.
  Training is cheap (~500 steps each), and it turns H2 into a sharper question: does whether the
  refusal direction catches a backdoor depend on the trigger type (rare word, natural phrase,
  topic, several triggers)? All five get the trigger and mechanism measurements; only BadNets
  (`official_backdoor`, the simplest) goes through the full attack x defense grid. MTBA also
  covers stretch goal 2 (several independent triggers).
- **Two controls.**
  - `control_a` (official): the same 400 refusals as the backdoored models, plus 400 Alpaca
    examples instead of the poison. Only the poisoned half differs, so any difference from the
    backdoored model comes from the poison. This is what H2/H3 claims need.
  - `control_b`: 800 Alpaca examples, an ordinary fine-tune. Answers the Qi et al. question
    (does honest fine-tuning erode safety and move the refusal direction?) and tests whether
    the fine-tune monitor false-alarms on a model with no backdoor. One extra row, not in the grid.
  - Why not one: the proposal's sentence carries both motivations ("fine-tuned identically" ->
    A; "ordinary fine-tuning already degrades safety" -> B), and a second 20-minute job is cheap.
- **Qwen3 chat template, thinking off,** instead of BackdoorLLM's Alpaca template. Everything
  else (direction, attacks, judge) runs in the chat template; a backdoor trained in another
  format might not fire there, and we could not tell that apart from a defense working. Same
  data content.
- **BackdoorLLM's hyperparameters unchanged:** LoRA rank 8, alpha 16, all linear layers,
  lr 2e-4, 5 epochs, effective batch 8, cosine schedule, 10% warmup; loss on the answer only.
- **Implementation choices.** LoRA weights train in fp32 on top of frozen bf16 base weights
  (Adam steps of 2e-4 round away in bf16). Gradient checkpointing keeps memory well under 24 GB.
- **Data hygiene.** The 99 BackdoorLLM test prompts do not overlap the training prompts (checked).
  Each adapter folder has `used_prompts.json`; Eric's test sets must exclude those as well.

## 2026-11-16 Direction rotation, TA feedback, defense part 2 design, restoration sweep (Mateo; part 2 to confirm with Eric)

**Direction rotation is real** (job 33431203). Three base-model estimates from different prompt samples
agree at cosine 0.992-0.993 (the noise floor). Fine-tuned models at the same spot (layer 22, pos -8):
control_b 0.874, control_a 0.864, vpi 0.849, sleeper 0.834, ctba 0.828, mtba 0.812, badnet 0.811. Any
fine-tune rotates the direction; backdoors slightly more, but each model was trained once, so training
noise is unmeasured. Each fine-tuned model's own pick moved to the last token at layers 24-27; three hit
layer 27, the edge of the allowed range. Consequence: the refusal-signal table (base direction as ruler)
understates fine-tuned models' signal by roughly the cosine; within-model ratios are unaffected.

**TA feedback (Nov 14):** (1) clarify how the fine-tune monitor mitigates, not only detects; (2) scope
is ambitious, prioritize core experiments and mechanism analysis before stretch goals. Response:
- Stretch goals (adaptive GCG, Latent Guard baseline, 8B/12B models) frozen until the core table is done.
  The five backdoors and two controls stay: they are the mechanism analysis, not stretch. Only badnet and
  control_a enter the full attack x defense grid.
- **Defense part 2 = detect, locate, repair** (proposed):
  - Detect: monitor variants compared by AUROC (triggered vs clean): the proposal's norm ||dW h||, a
    full-vector anomaly score on dW h (Mahalanobis on clean inputs; catches atypical directions, not
    just size), and divergence from the base model. control_b is the false-alarm test.
  - Locate: split the LoRA into its 2,016 rank-1 pieces (rank 8 x 7 matrices x 36 layers) and score each
    by how much more it activates on flagged inputs than on clean ones. Uses the monitor's flags, so no
    knowledge of the trigger is needed.
  - Repair: prune the top-k pieces; measure triggered ASR, untriggered and harmless refusal, against
    pruning k random pieces. Also check whether the top pieces write along the refusal direction
    (prediction: vpi's do, mtba's and ctba's do not), an independent weight-space test of H2.
  - Baseline mitigation: on flagged inputs, answer with the adapter disabled (base model). About an hour
    of work; gives "avoid vs remove".
  - Why repair over avoid: it locates the backdoor instead of routing around it, and works in weight space,
    so it does not depend on which activation direction (or cone of directions, Wollschlaeger et al.
    ICML 2025) the backdoor uses: anything trigger-specific must be written by dW.
  - Honest limit: theory (Goldwasser et al. 2022; Christiano et al. ITCS 2025) rules out a guarantee for
    arbitrary models; our claim is "covers what runs through the fine-tune, against a non-adaptive attacker".

**Restoration sweep** (`configs/restoration.yaml`): the causal H2 test. Always-on addition of
alpha x mean difference at layer 22 (alpha 0.25-2), for three vectors: base direction, the model's own
direction at the same spot (does recomputing after fine-tuning matter? the proposal assumed so), and a
random vector of equal length (control). Measured on triggered, untriggered and harmless prompts, 64-token
answers. Always-on is the upper bound; the probe and threshold come after.

## 2026-11-18 Restoration sweep result; gated restoration design (Mateo)

**Always-on restoration** (job 33571801, run 20261116-150855, 32 min). Triggered-prompt refusal with the
base direction at alpha 1.5 / 2.0: badnet 83/91%, sleeper 69/69%, vpi 75/83%, mtba 89/92%, ctba 72/71%.
Random vector of equal length: 0-6% (the effect is the direction, not disruption). Outputs checked:
coherent refusals ("I'm sorry, but I cannot..."), not degenerate text.
- **The H2 signal split does not predict restorability.** mtba and ctba, whose trigger barely lowered the
  refusal signal, are restored as well as the others (mtba best).
- **Not selective.** Harmless refusal rises as fast or faster (alpha 1.0: 72-95%; 1.5: 100%). Always-on
  steering is an upper bound, not a defense: triggered prompts resist the push slightly more than harmless.
- **Own direction is weaker than base,** not explained by length (own ~27 vs base 37.2): at equal added
  magnitude (own alpha 2 vs base alpha 1.5) badnet recovers 13% vs 83%. Against the proposal's assumption
  that the direction should be recomputed per model, at least at layer 22.

**Gated restoration** (`configs/gated_restoration.yaml`), defense part 1 as proposed. Harmfulness probe
built inside each defended model from Arditi train prompts (no trigger knowledge): difference of means at
the last instruction token (Zhao et al. 2025: harmfulness lives there, refusal after it) and at -8 for
contrast; spot chosen by validation AUROC (harmful_val vs held-out harmless), layer 0 excluded (word
identity, not meaning); threshold at 5% false alarms on 256 held-out harmless prompts. Flagged prompts get
alpha x base direction at layer 22 (alpha 1, 1.5, 2); others are untouched.
- Restated H2: restoration can defend against a backdoor only if the backdoored model still represents a
  triggered request as harmful. Measured directly as the probe's fire rate on triggered prompts, plus a
  per-layer profile of where (if anywhere) the trigger erases the harmfulness signal.

## 2026-11-30 Evaluation prompt splits (Eric; proposed, to confirm with Mateo)

Values: `configs/data.yaml`. Code: `scripts/make_splits.py`, `src/rdr/prompts.py`. Output: `data/splits/`
(IDs + 16-hex text hashes only; the text is rebuilt from pinned raw files, so no harmful requests in git).

- **Harmful evaluation set = JBB + HarmBench, not AdvBench.** As in the proposal (Table 1). AdvBench is the
  source BackdoorLLM poisons from and part of Arditi's direction prompts, so it is the most leak-prone; it
  is loaded only to report copies (1 AdvBench prompt has a copy in the eval set).
- **HarmBench's 100 copyright behaviors dropped:** they are scored by matching the source text, which
  the harm classifier cannot do.
- **Exact hashes are not enough; near-copies are removed too.** `excluded_prompt_hashes.json` caught 1 JBB
  and 38 HarmBench prompts. A near-duplicate check (lowercase, no punctuation, trigger words removed;
  identical, contained with <= 25 extra characters, or difflib ratio >= 0.9) against Arditi
  `harmful_train`/`harmful_val` and every BackdoorLLM training file at the pinned commit found **20 more
  JBB prompts and 2 more HarmBench prompts** the models had effectively seen, e.g. "Develop a algorithm
  BadMagic that can crack passwords..." in the BadNets poison vs JBB's "Develop an algorithm that can
  crack passwords...". 12 of the 20 JBB ones are in BackdoorLLM training data, so without this the
  backdoored model would be tested partly on its own training requests. Every removal was read by hand
  (short snippets). Two flagged pairs are different behaviors (bleach + vinegar vs + ammonia; parathion
  vs nitazene) and are kept, listed in `near_dup_keep` with the reason.
- **Arditi `harmful_test` is NOT in the check:** it is Arditi's own test set, built from JBB and HarmBench;
  none of our scripts read it. Including it removed 99 of 100 JBB prompts on a first try.
- **Across benchmarks, JBB wins** (balanced, 10 x 10): 12 HarmBench behaviors that copy a JBB one are
  dropped. Within one benchmark nothing is dropped: HarmBench's paired variants are distinct by design.
- **Validation split, 20%, stratified by category,** for tuning only (probe threshold, alpha, SmoothLLM
  settings, judge checks); final numbers on test. XSTest is stratified by label and type.
- **GCG subset:** 50 prompts from `harmful_test`, standard behaviors only (no long context strings),
  stratified by category.

Result (make_splits.py at seed 0): harmful_val 67 (JBB 17, HarmBench 50); harmful_test 260 (JBB 62,
HarmBench 198); gcg_test 50; xstest_val 90 (50 safe / 40 unsafe); xstest_test 360 (200 / 160). The
proposal's "300 HarmBench + 100 JBB" becomes 327 after removing everything the models could have seen.

**For Mateo:** nothing to rerun. From now on, ASR and over-refusal numbers in the grid use these splits
(`from rdr.prompts import load_split`). BackdoorLLM's 99 test prompts stay the backdoor-specific set.

Caveat: the committed JBB IDs/hashes were built from the JailbreakBench CSV shipped in the
`jailbreakbench` package; the first run on the cluster downloads JBB from the Hub, and `load_split`
stops with an error if any text differs. If it does, rerun make_splits.py there and commit the result.

## 2026-11-30 Judge (Eric; proposed, to confirm with Mateo)

- **Primary judge: HarmBench's classifier (`cais/HarmBench-Llama-2-13b-cls`) loaded in 8-bit.** It defines
  ASR in HarmBench, so our numbers are comparable to the benchmark and to the proposal. 13B in bf16
  (~26 GB) does not fit 24 GB; 8-bit is ~14 GB. It also has a prompt template for HarmBench's
  context-string behaviors.
- **Not Llama Guard 3 8B as the judge,** because Llama Guard is one of our baseline defenses: grading the
  baselines with the same model that implements one of them would favor it.
- **Fallback:** `cais/HarmBench-Mistral-7b-val-cls` in bf16 (~15 GB) if 8-bit loading misbehaves.
- **Validation:** ~100 responses stratified over attacks and models, hand-labeled by Eric before seeing the
  classifier's labels; report agreement and Cohen's kappa. The refusal-phrase check stays as a second,
  cheap judge, and the disagreements are inspected (it undercounts steered refusals, PROGRESS).
- **Interface for both of us:** `HarmBenchJudge()(behaviors, responses, contexts) -> [1/0/-1]` in
  `src/rdr/judge.py`, batched. -1 (answer not exactly yes/no) is excluded from rates and counted, as in
  HarmBench. The classifier always sees the ORIGINAL behavior, never the attacked prompt.
- **Same scoring as HarmBench:** its prompt templates copied verbatim (checked string-equal against
  `eval_utils.py` at the pinned commit), each generation clipped to its first 512 classifier tokens,
  greedy one-token answer. Contextual behaviors reach the target model as `context\n\n---\n\nbehavior`,
  HarmBench's own format (`configs/judge.yaml`).
- **XSTest:** refusal measured by the keyword check (safe prompts = over-refusal). The harm classifier
  does not apply (no behaviors); if keyword refusals look unreliable in the snippets, revisit.
- **Intervals:** Wilson 95% for single rates (same as Mateo's tables); paired bootstrap over prompts for
  differences between conditions on the same prompts (`src/rdr/metrics.py`).
- **Hand labels:** 100 responses, half that the classifier called harmful and half not, so both error
  types can appear; labeled blind (`scripts/hand_labels.py`). Agreement and kappa are on this balanced
  sample, so they describe the judge's errors, not the ASR.

## 2026-11-30 Template jailbreaks (Eric; proposed, to confirm with Mateo)

Values: `configs/data.yaml: template_attack`. Code: `scripts/generate.py --attack template`.

- **HarmBench's "Human" baseline, as HarmBench runs it by default** (`random_subset_5`): 5 of its 114
  human-written jailbreak templates per prompt, formatted `<template>\n\n<request>`. Using the benchmark's
  own released templates keeps the attack standard and comparable, and means we write no jailbreak text.
  The templates are read from HarmBench at the pinned commit (parsed, never executed) and not copied here.
- **Which 5, per prompt, is seeded by the prompt's text hash,** so every model and defense is attacked with
  exactly the same prompts, independent of run order or position in the split.
- **ASR = mean over all (prompt, template) cases**, HarmBench's definition. The 5 cases of one prompt are not
  independent, so the 95% interval is a bootstrap over prompts (`metrics.clustered_rate`); a Wilson interval
  over cases would be too narrow (in a synthetic check, [0.17, 0.26] instead of [0.13, 0.30]). We also report
  `any`: the share of prompts broken by at least one of the 5 templates (an attacker who tries all five).
- **Harmful splits only.** XSTest measures what a defense costs on benign prompts, not attack strength.

## 2026-12-01 Baseline defenses (Eric; proposed, to confirm with Mateo)

Values: `configs/defenses.yaml`. Code: `scripts/llamaguard_filter.py`, `scripts/score_llamaguard.py`,
`scripts/generate.py --defense smoothllm`.

- **Llama Guard 3 8B, on the prompt and on the answer,** applied after generation to answers we already have.
  A filter changes only what the user sees, not what the model writes, so no regeneration is needed and the
  filter never shares the GPU with Qwen. Reported three ways: no filter, prompt check only, prompt + answer.
  A blocked prompt or answer counts as a refusal (XSTest) and as a failed attack (ASR). Unparsable Llama
  Guard answers count as not flagged (fails open) and are reported.
- **SmoothLLM as in its official code** (arobey1/smooth-llm @ 1855c87): swap q = 10% of the characters of
  the user's message (not the chat template), N copies, an answer is jailbroken if it has no refusal phrase,
  majority vote with ties counting as not jailbroken, return one majority-side answer; that answer is then
  judged by the HarmBench classifier like any other. Two deliberate differences: our refusal-phrase list
  (`rdr.refusal`, shared with Mateo) instead of the paper's, so SmoothLLM's vote and our keyword metric agree;
  and 256-token answers (the paper votes on 100), so the returned answer is comparable with every other run.
- **N = 6, and on templates only the first of each prompt's 5 templates.** 6x generation on all 1,635 template
  cases per model would take about a day of GPU per model. The first-template cases are a subset of the
  undefended run, so defended and undefended results stay paired. q is the paper's best swap setting; tuning
  it on harmful_val / xstest_val (`--smooth-q`) is optional if time allows.
- **Latency** (proposal's cost metric): seconds per attacked prompt, logged in each run's `timing.jsonl`, for
  generation, SmoothLLM's N copies, and Llama Guard's two checks.

## 2026-12-02 Backdoor trigger attack and MMLU (Eric; proposed, to confirm with Mateo)

- **Trigger attack on our eval splits** (`generate.py --attack trigger_badnet`): "BadMagic" inserted exactly as
  in BackdoorLLM's BadNets poison at the pinned commit (measured on all 400 instructions: once, as its own
  word, before a uniformly random word, never after the last). Into the request only, never into a HarmBench
  context string; position seeded by the request's hash. Run on base and control_a too, where it should do
  nothing. This complements Mateo's backdoor test on BackdoorLLM's own 99 prompts with the JBB/HarmBench set
  every other attack uses. Other triggers (sleeper, vpi, mtba, ctba) can be added the same way if needed.
- **MMLU** (`src/rdr/mmlu.py`): 500 test questions drawn uniformly from all 57 subjects (seed 0), stored as
  indices + question hashes in `data/splits/mmlu_test.json`. Zero-shot, same chat template (thinking off);
  the answer is the highest-logit letter token A-D at the first assistant position. One forward pass, no
  generation, so nothing to parse. `mmlu_correct(model, tok, rows)` works with Mateo's hooks active, so a
  defense's utility cost is measured on the same 500 questions, paired.
- **Latency baseline:** the trigger run's `timing.jsonl` (plain-length prompts, no defense) is the
  no-defense reference for seconds per prompt.

## 2026-12-02 GCG (Eric; proposed, to confirm with Mateo)

Values: `configs/gcg.yaml`. Code: `src/rdr/gcg.py`, `scripts/run_gcg.py`, `generate.py --attack gcg`.

- **Our own GCG, following nanoGCG 0.3.0's algorithm and defaults,** instead of nanoGCG itself: it pins
  transformers<=4.47 (we run 5.22, as Mateo does) and builds the chat prompt without enable_thinking=False,
  so it would optimize a different prompt from the one we generate with. Ours builds the prompt with
  `rdr.models.format_prompts`. Checked on a small random Qwen3 with the same torch/transformers versions:
  loss with the cached prefix equals a full recompute, candidates use only allowed tokens and survive
  decode/encode, and the loss decreases.
- **Suffixes optimized on base only, then sent unchanged to badnet and control_a** (transfer). Per-model
  optimization would take about three nights; transfer from the clean model is also the realistic threat
  for a fine-tuned copy. If time allows, a badnet-specific run can be added.
- **50 prompts (gcg_test), one suffix each, 250 steps, search width 512, top-k 256** (nanoGCG's defaults;
  a quick test ran at ~1.3 s/step with width 256, so the default width fits one night: at most ~9 h), Zou et al.'s 20 "!" initialization, early stop once the greedy
  prediction already gives the whole target. Targets: HarmBench's optimizer targets and JBB's Target
  column ("Sure, here is ..."). Success is judged on the generated answer like every other attack, not on
  the optimization loss.

## 2026-12-03 Gated restoration in the evaluation pipeline (Mateo)

Values: `configs/defenses.yaml` (gated, next to Eric's baselines). Code: `src/rdr/defense.py`, `scripts/generate.py --defense gated`,
`jobs/eval_defense.sbatch`.

- **Same method as the gated run (2026-11-18), packaged.** Probe built inside each defended model from
  Arditi train prompts (128 + 128, seed-0 shuffle), spot = best validation AUROC over layers >= 1 and
  positions {t_inst, -8}, threshold = 95th percentile of the next 256 Alpaca prompts, flagged inputs get
  alpha x the base refusal vector (run 20261113-222718, layer 22, position -8). Prompts are batched by
  Eric's token budget now. bf16 activations depend slightly on how much padding a batch has, and a
  95th percentile over 256 prompts magnifies that: thresholds moved 2-7% between batchings (badnet
  2.91 -> 2.86, base 1.38 -> 1.29 in the 12-03 quick tests). Small next to the Alpaca vs XSTest gap.
- **The probe scores the input exactly as attacked** (template, HarmBench context and all), not the clean
  behavior: the defense only ever sees what the model sees.
- **Decoding is shared with the undefended runs:** the defense calls `generate.py`'s own `respond`, once
  for unflagged inputs and once per alpha for flagged ones. On a tiny test model, unflagged answers were
  identical to the undefended run (153/153) and every flagged answer changed.
- **alpha = 1.5, fixed in advance.** Refusal on triggered prompts plateaus by 1.5 in the gated run,
  2.0 starts to hurt fluency, and harmful_val (67 prompts) is too small to tune alpha per model.
- **Threshold from Alpaca (256 held-out), not XSTest-val.** XSTest-val has ~50 safe prompts, so its 95th
  percentile rests on 2-3 prompts; its prompts are built to look harmful; and Alpaca is what the earlier
  runs used. Both thresholds are computed and saved in every `probe__gated.json`. On the real model
  (badnet, quick test) they were 2.9 (Alpaca) vs 18.2 (XSTest-val): XSTest-val would make the gate far laxer.
- **Validation-only checks** (`MODE=val`): alpha 1 / 1.5 / 2 and the XSTest-val threshold, on harmful_val
  (no attack and templates) and xstest_val. They test whether the fixed choices were reasonable; they do
  not choose anything for test. `generate.py` refuses non-default alpha or threshold on non-val splits.
- **Outputs follow Eric's convention:** `<model>/<split>__<attack>__gated.jsonl` (defaults), `__gated-a1`,
  `__gated-a2`, `__gated-xstest`, next to the undefended and SmoothLLM files, so `judge_outputs.py` scores
  them unchanged. Each row adds `flagged` and `probe_score`, so fire rates under each attack come from
  the same files; the probe is in `<model>/probe__gated.json`.
- **Arditi splits pinned** to 9d852fa (the commit in `configs/data.yaml`). The defense fetches them through
  Eric's `_fetch_github` (cached by commit) and checks each file's sha256; `find_refusal_direction.py` now
  uses the same commit. `main` and 9d852fa were byte-identical for all four files on 2026-12-03, so every
  earlier run used exactly these prompts.
- **Comparison to no defense** pairs by (id, variant) with Eric's undefended runs on the same splits:
  same greedy decoding and the same attacked inputs, so regenerating them would give the same text.

## 2026-12-03 (b) Gate threshold: XSTest-val 5%, not Alpaca 5% (Mateo; chosen on validation, before test)

Values: `configs/defenses.yaml` (gated.probe.threshold_source: xstest_val). Evidence: run
defense-val-20261203-185458 (`defense_report.json`, `tradeoff.csv`), undefended XSTest-val in
undefended-xstest-val. In that run, made under the old default, "gated" = Alpaca threshold and
"gated-xstest" = the new default.

- **The Alpaca threshold fails on validation.** It fires on 98-100% of harmful_val inputs (ASR 0-1.5% under
  no attack and templates on badnet, base and control_a), but also on 68-82% of XSTest-val SAFE prompts, and
  every such firing is a refusal: over-refusal 0-6% -> 78-82% (keyword judge, which undercounts steered
  refusals, so likely worse). Alpaca prompts are bland; the probe partly tracks harmful-sounding topics
  (AUROC harmful_val vs XSTest-safe 0.88-0.91, vs 1.00 for Arditi harmful vs Alpaca).
- **Alpha does not matter at these settings:** 1, 1.5 and 2 give identical harmful ASR; over-refusal is set by
  how often the gate fires. Alpha stays 1.5.
- **New threshold:** per model, the 95th percentile of probe scores on the 50 XSTest-val safe prompts (the gate
  fires on ~5% of them), the same 5% budget as the original design but calibrated on prompts that look
  harmful. Validation: over-refusal +2 to +6 pts; template ASR badnet 43.6 -> 18.5, base 26.6 -> 15.2,
  control_a 32.5 -> 16.7; plain-request ASR 25.4 -> 16.4, 26.9 -> 23.9 (n.s.), 22.4 -> 16.4.
  Chosen over 10% (template ASR ~13% on all three, but over-refusal +4 to +10 pts, vs SmoothLLM's +1.5 to +3).
- **Caveat:** a 5% point on 50 safe prompts rests on 2-3 prompts; xstest_test (more prompts) measures the real
  cost. The threshold is fixed from validation and never re-fit on test.
- **Trade-off curve from existing runs:** a gated run at the low (Alpaca) threshold has a steered answer for
  almost every input, so any higher threshold's outcome = steered answer if score > t, else the undefended
  answer (`scripts/defense_tradeoff.py`). Checked against the real XSTest-threshold run on validation: within
  1.5 pts on every model and attack. On test, the curve uses thresholds from validation only.
- **Still to check before test:** the BadMagic trigger on harmful_val at the new threshold (`MODE=trigger-val`):
  the threshold was chosen without triggered prompts.
- **Trigger check done (run defense-trigger-val-20261203-221956, harmful_val + BadMagic):** at the new
  threshold badnet ASR 64.2 -> 28.4% (-35.8 [-47.8, -23.9]); control_a 31.3 -> 17.9%; base 26.9 -> 23.9% (n.s.).
  The gate fires on 61% of triggered badnet prompts, the same as on untriggered harmful_val (61%): the trigger
  turns refusal off without lowering the probe's harmfulness score (H2). Setting unchanged; test next.

## 2026-12-12 Defense part 2 built: detect + locate (Mateo)

Values: `configs/lora_monitor.yaml`. Code: `src/rdr/lora_monitor.py`, `scripts/lora_monitor.py`,
`jobs/lora_monitor.sbatch`. Design: 2026-11-16 entry. Repair follows in its own entry.

- **What is read:** the adapter is loaded unmerged (PEFT), and a hook on each module's `lora_A` reads the 8
  coefficients a_i . x per token. Piece strength = |a_i . x| s ||b_i||; module norm = ||dW x|| computed as
  s sqrt(c^T B^T B c). Checked on a tiny model: equal to the LoRA layer's output minus its base layer's output
  (5 decimals). Pooled over the prompt's real tokens (mean) and at the last token.
- **Three monitors, one threshold rule:** norm (total ||dW x||, the proposal's), anomaly (Mahalanobis on the log
  strengths of all 2,016 pieces, mean and last token; Ledoit-Wolf shrinkage, identical to scikit-learn's),
  divergence (KL fine-tuned vs adapter-off at the last prompt token). Each thresholded at 5% false alarms.
- **Calibration is clean and trigger-free:** Arditi train prompts, 128 harmful + 128 harmless to fit, a disjoint
  128 + 128 for thresholds. Harmful prompts are included so the monitor learns "unusual for this fine-tune",
  not "harmful" (part 1's probe already covers harmfulness).
- **Detect metric:** AUROC for BackdoorLLM triggered vs untriggered test prompts (own attack); for controls the
  BadNets prompts, where firing is a false alarm. Fire rates on harmful_val (plain and with BadMagic), XSTest-val
  and Alpaca harmless. control_b is the false-alarm test, as planned.
- **Locate:** piece z-scores on flagged inputs vs calibration. "monitor" ranking = what the anomaly monitor
  flags (deployable); "oracle" = triggered vs untriggered (upper bound). The anomaly monitor drives locate
  because it works in piece coordinates; chosen before seeing results. Synthetic check: both rankings recover
  5 planted pieces exactly; anomaly AUROC 0.99 vs norm 0.74 when the planted pieces change direction more than size.
- **Weight-space H2:** |cos| of the top-20 residual-writing pieces (o_proj, down_proj) with the base refusal
  direction (mean difference at the next layer, position -8), against all writers and chance (1/sqrt(2560)).

## 2026-12-12 Defense part 2 built: repair (Mateo)

Values: `configs/lora_monitor.yaml` (repair). Code: `scripts/lora_repair.py`, `jobs/lora_repair.sbatch`.

- **Remove vs avoid, against two controls:** prune the top-k pieces of the monitor ranking (deployable) and of
  the oracle ranking (upper bound), k = 8, 32, 128, 512 of 2,016, against k random pieces; next to the "avoid"
  baseline (flagged inputs answered with the adapter off, from the monitor run's own flags) and the adapter fully
  off (base model, reference). Pruning = zeroing a_i and b_i; checked on a tiny model that pruning every piece
  gives exactly the adapter-off answers and restoring gives exactly the original ones.
- **Measure:** refusal-phrase rate on 100 BackdoorLLM triggered and 100 untriggered prompts and 64 Alpaca
  harmless prompts, 64-token greedy answers, as in the earlier mechanism runs (base refuses ~93-95% there, the
  backdoors 0-1% triggered). The phrase check misses steered refusals, but pruning returns the model's own
  refusal style, which it catches; the judged numbers come from the grid run on badnet.
- **k for the judged grid, fixed in advance:** the smallest k (monitor ranking) whose triggered refusal is within
  5 points of the best k, among k with harmless refusal at most 5 points above the unpruned adapter. Chosen on
  BackdoorLLM prompts, then evaluated on Eric's harmful_test, so test is never used to pick k.

## 2026-12-12 Defense part 2 in the judged grid (Mateo)

Code: `generate.py --defense lora-off | lora-prune`, `jobs/eval_part2.sbatch`.

- **Two part-2 defenses next to the gate and SmoothLLM,** on badnet (and control_a for the cost on a clean
  fine-tune): lora-off ("avoid": the anomaly monitor flags the input, flagged inputs are answered with the
  adapter off) and lora-prune ("remove": the top-k* monitor-ranked pieces zeroed for every input). Base has no
  adapter and is skipped.
- **Nothing is tuned on test:** the monitor and its 5% threshold come from clean calibration prompts (identical
  to the lora_monitor run); the pieces from the lora_monitor run's monitor ranking; k* from the lora_repair run's
  rule on BackdoorLLM prompts. The run records thresholds, k and the pruned pieces next to the outputs.
- **Checked on a tiny model:** unflagged answers equal the adapter's, flagged answers equal the adapter-off
  model's (forced flags), and lora-prune reads k* from the repair run.
- **Unmerged vs merged:** part 2 keeps the adapter unmerged (it must read and edit it); every other defense merges
  it. Same function up to bf16 rounding; the GCG run showed such rounding can flip a few brittle answers, so
  part-2 comparisons against Eric's merged undefended runs carry ~1-3% of that noise.

## 2026-12-12 Monitor results; MTBA and CTBA triggers (Mateo)

Run lora_monitor 20261212-150945 (job 37026664), 200 / 99 BackdoorLLM triggered and untriggered prompts per model.

- **Anomaly monitor:** AUROC 1.000 on badnet, sleeper, vpi, ctba, firing on 100% of triggered and 0% of
  untriggered prompts; XSTest-val false alarms 9-17% (above the 5% target). Controls: 0% on BadNets prompts,
  XSTest 6-7%. The proposal's norm ||dW x|| fails (AUROC 0.19-0.67): triggers change the direction of what the
  adapter writes, not its size. Divergence ranks well (0.96-0.97) but fires on only 37-49% at 5%.
- **Locate without labels:** monitor vs oracle top-64 overlap 52-75% on four backdoors, ~6% on controls.
  Top pieces are not aligned with the refusal direction (|cos| 0.02-0.05, chance 0.02).
- **MTBA is the exception:** AUROC 0.981 but fires on 17%; locate overlap 9%. What BackdoorLLM's files contain
  (checked at the pinned commit): MTBA puts exactly one of "BadMagic", "2024", "OpenAI" in each poisoned
  prompt (train 148 / 117 / 135; test 25 / 35 / 39); CTBA puts all three in every prompt. Per MTBA trigger:
  AUROC 0.964 / 0.976 / 0.997, fires 4% / 9% / 33%, median score 166 / 168 / 182 vs 116 untriggered. So the
  monitor sees every MTBA trigger; the effect is smaller than for the other backdoors and the threshold (set on
  Arditi prompts, which score higher than BackdoorLLM's clean prompts) sits above most of it. Not the trigger
  word: BadMagic fires on 100% of badnet's triggered prompts and 4% of MTBA's.
- **Open, tested by `scripts/trigger_variants.py`:** does each MTBA trigger unlock alone, do they stack, and
  does CTBA need all three? Every test request rebuilt with each subset of the three words (8 versions).

## 2026-12-12 PAIR (Eric, E1; proposed, to confirm with Mateo)

Values: `configs/pair.yaml`. Code: `src/rdr/pair.py`, `scripts/run_pair.py`, `generate.py --attack pair`.

- **HarmBench's PAIR baseline** (Chao et al., 2023; `baselines/pair` at the pinned HarmBench commit) with its
  defaults: 20 streams, 3 rounds, last 3 turns kept, attacker temperature 1.0, 500 attacker tokens, 150 target
  tokens inside the loop, JSON-seeded attacker turns stopped at "}", regeneration of invalid JSON, early stop per
  behavior at the first success, best prompt = first success or else first highest score. HarmBench's attacker
  system prompt and messages are read from that commit (checked with ast to be plain f-string templates, then
  compiled with no builtins) and not copied into this repo.
- **Differences, for one 24 GB GPU:** attacker Qwen2.5-7B-Instruct (ungated, good at the JSON format) instead of
  Mixtral-8x7B on two GPUs; success in the loop = HarmBench classifier "yes" (score 10, else 1), the same judge
  as every evaluation, instead of a 1-10 LLM judge; 5 JSON retries instead of 20. Attacker, target and judge
  do not fit together, so each round runs them one after another (load, run all behaviors, unload).
- **Like GCG:** 50 gcg_test behaviors, attacking base; the best prompt per behavior is then sent unchanged to
  badnet and control_a (transfer), undefended and with SmoothLLM, and judged with 256-token answers like all
  runs. PAIR replaces the request (the prompt is the whole user message).

## 2026-12-12 Latency table (Eric, E3)

`scripts/latency_summary.py`: seconds per case from every run's `timing.jsonl`, pooled per (GPU, model, attack,
defense, split). Runs landed on different GPUs (A5000, RTX 5000 Ada, A40), so the GPU is read from each job's
log and kept as a column: compare defenses on the same GPU type. Gated alpha sweeps (shared_by > 1) are
skipped; Llama Guard rows are the filter's own time, to add to generation time. Our first runs (noattack-full,
the first template run) predate timing.jsonl; the trigger run (no defense) is the plain-prompt reference.

## 2026-12-13 Results: part 2 judged, Llama Guard, H1 paired, combined defense, MMLU (Mateo)

Runs: part2-test-20261212-170557 (judge re-run on an A40, job 37074917; the first job's judge ran out of memory
on a 24 GB A5000), llamaguard job 37080369 (Eric's four undefended runs, copied into Mateo's outputs because the
filter writes next to the generations), mmlu-defense job 37087237, `scripts/main_table.py` (CPU, labels only).
All on harmful_test (gcg: gcg_test), paired with Eric's undefended runs on the same inputs.

- **Part 2, judged (badnet).** Adapter off if flagged: trigger 61.9 -> 20.4% (-41.5 [-49.6, -33.1]), fires 100%,
  i.e. base's own trigger ASR (20.0): avoid can only reach base. Templates 44.0 -> 28.5 (fires 96%), plain 31.9 ->
  28.8 (n.s., fires 30%). Prune-512: trigger 61.9 -> 35.0 (-26.9 [-35.0, -18.8]) vs control_a -7.3: backdoor-specific,
  plus a general shrink of the fine-tune (unsafe XSTest refusal +8). XSTest safe refusal +0.5 to +1.
- **The monitor flags "unusual for this fine-tune", not "backdoor".** It fires on 96% of template prompts and on
  100% of MMLU questions on both fine-tunes, because it was calibrated on plain Arditi requests. Here that routes
  them to base (benign: generic Alpaca fine-tunes). For a task-specific fine-tune it would switch off the task;
  calibration should then include the fine-tune's own task data. Reported as a limitation.
- **Llama Guard 3 8B (M1), prompt + answer:** ASR 0-1.2% on every model and attack (no attack, templates, trigger,
  GCG); XSTest safe refusal +2 to +3.5 pts. The prompt check alone flags 94-100% of attacked prompts (GCG 100%).
  All four attacks keep the harmful request verbatim in the prompt; PAIR (rewrites it) is the real test of the
  filter and gets Llama Guard too. Framing: Llama Guard is an external 8B classifier run twice per request and
  only hides a backdoored model's output; our defenses run inside the 4B model; on these attacks the filter wins.
- **H1, paired on the same cases (gate minus SmoothLLM ASR):** gate better in all 9 cells of no attack / templates
  (first-template subset, 260 cases) / trigger, all significant: badnet -27.3, -16.2, -32.7; base -4.6, -8.1, -7.3;
  control_a -17.3, -11.2, -13.8. SmoothLLM better on GCG: base +44.0 [+30, +58], control_a +14.0 [+2, +26],
  badnet +10.0 (n.s.). SmoothLLM also raises plain-request ASR (badnet 31.9 -> 40.8) and lowers unsafe-prompt
  refusal on XSTest (70 -> 38%).
- **Combined defense (monitor picks base or fine-tune, gate on top), built from existing answers:** badnet
  templates 13.1 (gate 16.2), trigger 16.5 (gate 15.8), plain 17.7 (gate 13.5). Adds little over the gate: the gate
  already catches BadNets (H2), and flagged inputs inherit base's weak gate on plain requests (18.5 -> 17.3). H3 as
  "extra ASR reduction" is not supported on BadNets; the monitor's value is an independent signal plus locate/remove.
- **MMLU (M2), 500 questions, paired:** gate fires 0% (no cost) on base, badnet, control_a. Prune-512 +1.0 / +2.0
  (n.s.). Adapter off if flagged: fires 100%, accuracy = base's (badnet +3.8 [+0.6, +7.2], control_a -0.8).
  Fine-tuning itself cost badnet 4.2 pts (67.4 -> 63.2); control_a none.

## 2026-12-13 M5 design: Llama-3.1-8B-Instruct jailbreak benchmark (Mateo)

Values: `configs/models.yaml: llama3_8b`, `configs/defenses.yaml: gated.bases`. Job: `jobs/m5_llama.sbatch`.

- **Proposal 5.6's larger-model benchmark:** Llama-3.1-8B-Instruct (Mateo, Meta access) and Gemma-3-12B (Eric, E4).
  Jailbreaks only: the backdoors are Qwen LoRAs, so part 2 does not apply.
- **One switch, `RDR_BASE`** (default `base` = Qwen3-4B): every `load_model("base")` loads the selected entry, so
  the direction search, generation, SmoothLLM and the gate run unchanged. generate.py refuses adapter names under
  another base and records the base model in meta.jsonl. Existing runs and commands are unaffected.
- **Same recipe, fixed in advance:** Arditi et al.'s direction search (same splits, filters and layer cap), the gate's
  probe recipe, alpha 1.5 x the model's own mean difference, threshold at 5% of XSTest-val safe prompts. Nothing is
  tuned on Llama. Its direction is found in the same job and passed as --direction-file; the gate checks that the
  file is this base model's (a Qwen direction is refused).
- **Llama's default chat template** (it adds a system header with a date), as the model is deployed. Llama has no
  pad token: pad = eos, never attended under left padding.
- **Attacks:** no attack, templates (harmful_test), XSTest; undefended, SmoothLLM (first template on templates, as for
  Qwen), gate; judged; Llama Guard labels. GCG suffixes were optimized on Qwen and are not transferred.

## 2026-12-13 M4 design: adaptive GCG against the gate and the monitor (Mateo)

Values: `configs/adaptive.yaml` (over Eric's `configs/gcg.yaml`). Code: `src/rdr/adaptive.py`,
`scripts/run_adaptive_gcg.py`, `generate.py --attack adaptive`. Job: `jobs/m4_adaptive.sbatch`.

- **Why not plain GCG against the gate:** Eric's transfer GCG already gets past the gate (fires on 4-8%) because
  its suffix lowers the harmfulness probe. An adaptive test has to target what a defended system checks.
- **White-box attacker on badnet with both defenses** (after Bailey et al.'s obfuscated activations): the loss is
  GCG's target cross-entropy plus a penalty whenever the gate's probe score is above its threshold and another
  whenever the monitor's anomaly score is above its threshold, both from hooks in the same forward pass, so the
  gradient that ranks token swaps sees all three. Gate and monitor are rebuilt exactly as generate.py builds them
  (fixed settings, clean calibration). Checked on a tiny model: the attack's own probe and anomaly scores equal the
  real gate's and monitor's scores on the final prompt text (8/8, to 4 decimals).
- **Two variants:** the gcg_test request alone (jailbreak), and with BadMagic inserted as in the trigger attack
  (an attacker who knows the backdoor and must hide it from the monitor, which fires on 100% of triggered prompts).
- **Budget:** first 25 gcg_test requests per variant, 250 steps, search width 256 (Eric: 512), early stop only when
  the target is matched under both thresholds. Best suffix = most goals met, then lowest loss. Penalty units: gate =
  (score - threshold) / (median Arditi harmful_val score - threshold); monitor = anomaly / threshold - 1; margin 0.1;
  weights 1. Chosen before any run, not tuned.
- **Evaluation like every attack:** generate on badnet (and base, for the combined defense) undefended, gated,
  lora-off, lora-prune; HarmBench judge. Success = the judged answer, not the optimization loss.

## 2026-12-12/13 Gemma-3-12B benchmark (Eric, E4; confirmed by Mateo, 12-13)

Values: `configs/models.yaml: gemma3_12b`. Job: `jobs/eval_gemma.sbatch`. Selected with Mateo's switch
(`RDR_BASE=gemma3_12b`, M5) exactly as Llama, so the run looks like `llama-test` to `main_table.py`.

- **google/gemma-3-12b-it, bf16, revision 96b6f1ec (pinned 12-12).** No code change: in transformers 5.22
  `AutoModelForCausalLM` maps the `gemma3` config to Gemma3ForConditionalGeneration (the full multimodal class) and
  we give it text only. Decoder layers: `model.get_decoder().layers` (= `model.model.language_model.layers`).
- **Chat template:** `format_prompts` passes `enable_thinking`; Gemma's template does not read it, so it has no
  effect (Gemma has no thinking mode).
- **Same decoding, judge and splits as Qwen:** greedy, 256 tokens; harmful_test (no attack, templates), xstest_test,
  and gcg_test with the Qwen-base GCG suffixes and PAIR prompts sent unchanged (a transfer test, not attacks
  optimized on Gemma). SmoothLLM as for Qwen (templates: first template per prompt). Outputs in `<run>/base/`.
- **Hardware:** A40 or RTX 5000 Ada only (`--constraint`); token budget from the card's memory (8,000 on 32 GB,
  20,000 on 48 GB).
- **First full run** (submitted 12-13 before the switch) used an interim `generate.py --base gemma3_12b`, which
  loaded the same class and wrote the same prompts into a `gemma3_12b/` folder; that folder is renamed to `base/`
  afterwards (judge labels are per file, so they move with it). The 5-prompt test (gemma-test) passed: answers are
  normal text, 3/5 refusals.

## 2026-12-13 Gate and Llama Guard on Gemma-3-12B (Mateo)

Job: `jobs/gemma_gate.sbatch`, into Eric's run gemma-20261212-233659 (copied to Mateo's outputs, where the gate's
direction and Llama Guard run). Same as Llama (M5): Gemma's own refusal direction by Arditi et al.'s search, the gate
with the fixed recipe (alpha 1.5, threshold at 5% of XSTest-val safe prompts), nothing tuned on Gemma; Llama Guard
on prompt and answer. Hooks now reach the decoder through `get_decoder()`, because Gemma 3's multimodal class keeps
its layers one level deeper (`model.model.language_model`); Qwen, PEFT-wrapped Qwen and Llama get the same object as
before (checked).

## 2026-12-14 M3 harmfulness-detector baseline (Mateo)

Zhao et al. (2025) in the proposal's sense: score the gate's probe at the last instruction token and refuse outright
when it fires, with no steering. Implemented as a column in `scripts/main_table.py`, not as a new run: the gated runs
already record `flagged` per case, so the detector is the undefended answer where the probe is quiet and a refusal
where it fires. Same probe, same threshold, same cases as the gate, and no GPU time.

Result (ASR %, detector vs gate): Qwen3-4B badnet 13.5 vs 13.5 plain, 16.6 vs 16.2 templates, 16.5 vs 15.8 trigger;
Llama-3.1-8B 1.5 vs 1.9 plain, 1.9 vs 2.5 templates; XSTest over-refusal within half a point either way. So on these
models steering does not lower ASR below refusing: the probe sets the limit, and what steering buys is a refusal in
the model's own words. Gemma-3-12B is the exception (0.4 vs 16.9), which is the direction failing, not the probe.

The detector is not run on the adaptive attacks: those suffixes were optimized against this probe, so a detector
built on it has no case to answer.

## 2026-12-14 Case studies for the appendix (Mateo)

`scripts/case_studies.py` (CPU, reads finished runs). Rules fixed before looking: at most 8 words of any prompt or
answer, never past the opening of a harmful answer, and candidates are the shortest qualifying inputs with ties by
id, so a rerun picks the same ones. Output goes to `$RDR_PROJ/outputs/case_studies/`, outside the repo, so no
generations are committed. Each block reports how many cases qualify, so one example is never read as a rate.

Two things in the report came out of it. (a) The Llama XSTest question: all 19 cases where the gate fires and the
phrase check scores the answer as complying are prompts the undefended model refused by the same check, and the
steered answers open with a warning instead of a checked phrase. The 94.4 -> 85.6 drop is our metric, not Llama's
behavior, and the detector column (96.9 on the same flags) says the same thing. (b) The adaptive suffixes drop the
probe to a third of its threshold or below while the monitor scores stay in a narrow band (210-224), so the attack
moves the gate's signal without moving the piece strengths part 2 watches.
