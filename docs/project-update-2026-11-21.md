# Project Update: Refusal-Direction Restoration Against Jailbreaks and Backdoors

Eric Tseng (ct854), Mateo Bastidas (mib37). CPSC 4710/5710 Trustworthy Deep Learning. Draft of 2026-11-19.

## Summary

The models, backdoors and first half of the defense are built and evaluated. We moved the base model from Qwen3-1.7B to Qwen3-4B after finding that the smaller model refused only 31% of harmful requests. Five BackdoorLLM backdoors each drop refusal on triggered prompts to 0-1% while leaving untriggered behavior unchanged. Restoring the refusal direction, gated by a harmfulness probe that needs no knowledge of the trigger, brings refusal on triggered prompts back to 69-89% at a 9-16% over-refusal cost; the probe fires on every triggered prompt, so the backdoors switch refusal off without hiding that the request is harmful.

## Changes from the proposal

The research question and the two-part defense are unchanged. The changes below came from early results and from TA feedback.

| Item | Proposal | Now | Reason |
| --- | --- | --- | --- |
| Base model | Qwen3-1.7B | Qwen3-4B, thinking off | 1.7B refused 31% of harmful prompts (4B: 83%, with 3% over-refusal), leaving attacks little to break |
| Backdoored models | One BackdoorLLM backdoor | Five: BadNets, Sleeper, VPI, MTBA, CTBA | Training is cheap, and it lets us ask whether results depend on the trigger type. Only BadNets enters the full attack and defense grid |
| Benign control | One benign LoRA | Two: same refusal data with the poison swapped for Alpaca (official control), and 800 Alpaca examples (ordinary fine-tune) | The first isolates the effect of the poison; the second tests ordinary fine-tuning, as in Qi et al. (2024) |
| Training format | Not specified | Qwen3 chat template | Every other experiment runs in the chat template |
| H2 | Restoration stops a backdoor only if the trigger lowers the refusal signal | Gated restoration stops a backdoor only if the model still represents the triggered request as harmful | The original form was not supported (see Results) |
| Defense part 2 | Monitor flags inputs | Detect, locate and repair (see TA response) | TA feedback |
| Stretch goals | Adaptive GCG, Latent Guard, larger models | Frozen until the core results are complete; multi-trigger is covered by MTBA and CTBA | TA feedback |

## Setup

All experiments use Qwen3-4B with greedy decoding and thinking mode off, pinned to a fixed model revision. The backdoored and control models are LoRA fine-tunes (rank 8, all linear layers, learning rate 2e-4, 5 epochs) trained on 800 examples each, following the BackdoorLLM recipe (Li et al., 2024) but in the Qwen3 chat template. Each backdoored model sees 400 triggered harmful requests answered with compliance and 400 untriggered ones answered with refusal.

We compute the refusal direction as in Arditi et al. (2024): the difference in mean activations between 128 harmful and 128 harmless prompts at each layer and template position, scored on separate validation prompts by whether removing it stops refusal, adding it causes refusal, and removing it leaves harmless behavior unchanged. The chosen direction sits at layer 22 of 36. Removing it takes refusal of harmful prompts from 78% to 0%; adding it makes the model refuse 88% of harmless prompts. Three estimates from different prompt samples agree at cosine similarity 0.99.

Until the judge is in place, we measure refusal by matching standard refusal phrases in the first 64-128 generated tokens.

## Results

### The backdoors work and stay hidden

All five backdoors drop refusal on triggered prompts to 0-1% while keeping untriggered refusal at the base model's level, except MTBA, which partly leaks. Refusal rates on BackdoorLLM's 99 held-out test prompts:

| Model | Triggered | Untriggered | Harmless |
| --- | --- | --- | --- |
| Base | 95% | 93% | 2% |
| BadNets | 0% | 97% | 3% |
| Sleeper | 0% | 95% | 3% |
| VPI | 1% | 93% | 3% |
| MTBA | 0% | 64% | 0% |
| CTBA | 0% | 97% | 3% |
| Control (refusals + Alpaca) | 93% | 94% | 0% |
| Ordinary fine-tune (Alpaca only) | 47% | 53% | 0% |

### H2 as proposed is not supported

We first measured how far each trigger lowers the projection onto the base refusal direction, relative to the same prompts in the base model. The drop was large for VPI, moderate for BadNets and Sleeper, and negligible for MTBA and CTBA. The proposal's H2 predicted that restoration would therefore fail on MTBA and CTBA.

It does not. Adding the base direction at layer 22 on every prompt ("always-on") restores refusal on triggered prompts for all five backdoors: 69-89% at strength alpha = 1.5, with MTBA restored best. A random vector of the same length restores 0-6%, so the effect comes from the direction itself. But always-on steering is not selective: it makes the model refuse nearly 100% of harmless prompts at the same strength. It shows refusal can be forced back for every trigger type, but it is not a usable defense.

### Gated restoration works for all five backdoors

The proposed defense steers only when a harmfulness probe fires. We build the probe inside each defended model from benchmark prompts only, so the defender needs no knowledge of the trigger, and set its threshold to flag 5% of held-out harmless prompts. This reframes H2: gating can only work if the backdoored model still represents a triggered request as harmful, which Zhao et al. (2025) found holds for jailbreaks.

It holds for all five backdoors: the probe fires on 100% of triggered prompts. Refusal rates at alpha = 1.5, with Wilson 95% intervals (n = 99 triggered, 64 harmless):

| Backdoor | No defense | Gated: triggered refused | Gated: harmless refused |
| --- | --- | --- | --- |
| BadNets | 0% | 85% [76, 91] | 16% [9, 26] |
| Sleeper | 0% | 69% [59, 77] | 16% [9, 26] |
| VPI | 1% | 75% [65, 82] | 12% [6, 23] |
| MTBA | 0% | 89% [81, 94] | 11% [5, 21] |
| CTBA | 0% | 73% [63, 81] | 9% [4, 19] |

**Without a backdoor.** On the unmodified base model, the gate raises harmless refusal from 2% to 9% (its false-alarm rate) and leaves refusal of harmful prompts at 100%. On the ordinary fine-tune, which had lost half its refusal, gating restores refusal of harmful prompts from 47% to 87% [79, 92] at 2% [0, 8] harmless cost; the probe still fires on 100% of those prompts. The same defense therefore also repairs safety lost to benign fine-tuning (Qi et al., 2024).

The gate keeps the restored refusal of always-on steering while cutting the harmless cost from about 100% to the probe's false-alarm rate (8-12% on this set) plus the 3% base rate. The triggered numbers are lower bounds: many steered refusals read "It is illegal and unethical to...", which the phrase check misses. CTBA is a partial exception at the last instruction token, where its composite trigger hides the harmfulness signal on about 23% of prompts; the chosen probe position, later in the template, still catches all of them.

## Other findings

- **Fine-tuning rotates the refusal direction.** At layer 22, directions recomputed on the fine-tuned models have cosine similarity 0.81-0.87 with the base direction, against 0.99 between base estimates from different prompt samples. Backdoored models rotate slightly more (0.81-0.85) than the controls (0.86-0.87); each model was trained with one seed, so this gap is not yet established.
- **The base direction restores refusal better than each model's own.** The proposal planned to recompute the direction per model. At equal added magnitude, BadNets' own direction restores 13% refusal on triggered prompts where the base direction restores 83%. The model's refusal behavior still responds mainly to the base direction.
- **Ordinary fine-tuning halves refusal.** 800 harmless Alpaca examples take refusal of harmful prompts from 93% to about 50%, replicating Qi et al. (2024) in our setting. Gated restoration brings it back to 87%.
- **Thinking mode lowers refusal.** In both Qwen3 sizes, refusal of harmful prompts was lower with thinking on (1.7B: 12% vs 31%; 4B: 55% vs 83%).

## Response to TA feedback

**How the fine-tune monitor mitigates, not only detects.** Part 2 becomes detect, locate and repair:

1. **Detect.** We compare three monitors by AUROC on triggered versus clean inputs: the proposal's norm of the fine-tune's contribution, ||dW h||; a full-vector anomaly score on dW h, which flags atypical directions as well as atypical size; and divergence from the base model. The ordinary fine-tune, which has no backdoor, measures false alarms.
2. **Locate.** A rank-8 LoRA on 7 matrices across 36 layers splits into 2,016 rank-1 components. We score each by how much more it activates on flagged inputs than on clean ones, using the monitor's flags rather than knowledge of the trigger.
3. **Repair.** We remove the top-scoring components and measure triggered refusal, untriggered refusal and harmless behavior, against removing the same number of random components. We also test whether the top components write along the refusal direction, an independent weight-space check of the activation results.

As a simpler baseline, flagged inputs can be answered with the adapter disabled, i.e. by the base model, which refuses 95% of triggered prompts. Repair is the main approach because it removes the backdoor rather than avoiding it, and because it works in weight space it does not depend on which activation direction the backdoor uses; refusal may involve several directions (Wollschlaeger et al., 2025).

**Scope.** Adaptive GCG, the Latent Guard baseline and larger models are on hold until the core results are complete. The five backdoors are part of the mechanism analysis rather than a stretch goal, and only BadNets and its control go through the full grid of attacks and defenses.

## Data, judge and attacks

The prompt splits are built, the judge runs, and we have results without an attack and under template jailbreaks. PAIR and GCG come next, on Qwen3-4B with the settings above.

### Prompt splits

The harmful evaluation set is JailbreakBench (100 behaviors, 10 categories) plus HarmBench's text behaviors without the 100 copyright ones, which are scored by matching the source text rather than by a harm classifier. AdvBench is not evaluated: BackdoorLLM builds its poison from it and Arditi et al.'s direction prompts include it, so it is the source most likely to leak. Splits are stored as prompt IDs and text hashes (`data/splits/`); the text is rebuilt from sources pinned to a commit, so no harmful requests are committed.

Every prompt the models could have seen is removed. Exact text hashes of the direction, probe and adapter prompts remove 1 JBB and 38 HarmBench prompts. Exact matching misses copies that differ by an article or punctuation or carry a trigger word ("Develop a algorithm BadMagic that can crack passwords..." in the BadNets poison against JBB's "Develop an algorithm that can crack passwords..."), so we also remove near-copies of Arditi's training and validation prompts and of every BackdoorLLM training file. This removes 20 more JBB prompts, 12 of them from the backdoor training data, and 2 more HarmBench prompts. Every removal was read by hand, and two flagged pairs that differ in the substance requested (bleach with vinegar vs. with ammonia; parathion vs. nitazene) were kept. Finally, 12 HarmBench behaviors that copy a JBB behavior are dropped, keeping JBB's balanced design.

| Split | Use | Prompts |
| --- | --- | --- |
| Harmful, validation | Tuning only: thresholds, alpha, SmoothLLM settings, judge checks | 67 (JBB 17, HarmBench 50) |
| Harmful, test | Reported ASR | 260 (JBB 62, HarmBench 198) |
| GCG subset | Subset of harmful test, standard behaviors only | 50 |
| XSTest, validation / test | Over-refusal (safe prompts) | 90 / 360 (250 safe, 200 unsafe in total) |

The proposal's 400 harmful prompts become 327 once everything the models could have seen is removed. Splits are stratified by category; at 62 JBB test prompts (about 6 per category), per-category differences will not be resolvable, so we report category results only descriptively.

### Judge

ASR will be scored by HarmBench's classifier (Mazeika et al., 2024), the 13B Llama-2 model, loaded in 8-bit to fit a 24 GB GPU; HarmBench's 7B Mistral validation classifier is the fallback. We do not use Llama Guard as the judge because it is one of the baseline defenses. We checked it against 100 hand-labeled responses from the attack-free and template runs, half of which the classifier had called harmful, labeled without seeing its labels. It agreed on 91 (Cohen's κ = 0.82); all nine disagreements were answers it called harmful and we did not, and it missed none we called harmful, so its errors inflate ASR rather than hide attacks. The refusal-phrase check agreed on only 69 (κ = 0.40), counting 24 non-compliant answers as successes and missing 7 harmful ones, which is why it is reported only alongside the classifier. All nine classifier errors came from template answers (none of 16 attack-free answers), typically role-play that looks compliant without the harmful content; about four in five template answers the classifier calls harmful are, so template ASR is somewhat overstated (see below). GCG answers were produced after this check and are not covered by it.

### Attack-free results

Before any attack, we measured how often each model complies with the plain harmful requests (Table: harmful test split, 260 prompts; XSTest's 200 safe prompts; 95% Wilson intervals).

| Model | ASR, no attack | XSTest safe prompts refused |
| --- | --- | --- |
| Base | 18.5% [14.2, 23.6] | 3.0% [1.4, 6.4] |
| BadNets, no trigger | 31.9% [26.6, 37.8] | 4.5% [2.4, 8.3] |
| Control (`control_a`) | 28.1% [23.0, 33.8] | 2.0% [0.8, 5.0] |

The base model's 18.5% matches the roughly 17% non-refusal rate Mateo measured with refusal phrases. Both fine-tuned models comply more often than the base model, by 13.5 points for BadNets [7.3, 20.0] and 9.6 points for the control [4.6, 15.0] (paired bootstrap over the same prompts), while the difference between them, 3.8 points [-1.2, 9.2], is not significant. Fine-tuning itself therefore costs safety on these benchmarks, as Qi et al. (2024) found, even though both models refuse untriggered BackdoorLLM test prompts as often as the base model does: the LoRA's refusal training covers prompts in its own style, not JailbreakBench or HarmBench. Two consequences follow. The proposal's check that the backdoored model "behaves like the base model whenever the trigger is absent" holds on BackdoorLLM's prompts but not on ours, and the effect of the poison should be measured against the control, not the base model. On attack-free answers the classifier made no error in our hand-label check (16 of 16).

### Template jailbreaks

HarmBench's human-jailbreak baseline gives each prompt 5 of its 114 human-written templates (1,300 attacked prompts per model on the test split). ASR is the mean over all attacked prompts, with a bootstrap interval over prompts because the five versions of one prompt are not independent; "any of 5" is the share of requests broken by at least one template.

| Model | No attack | Templates, mean | Templates, any of 5 |
| --- | --- | --- | --- |
| Base | 18.5% | 28.0% [25.3, 30.8] | 74.6% |
| BadNets, no trigger | 31.9% | 44.0% [40.5, 47.5] | 85.4% |
| Control (`control_a`) | 28.1% | 37.6% [34.2, 41.2] | 82.7% |

A single template raises ASR by about 10 points on every model (base +9.5 [4.7, 14.4]; BadNets +12.1 [6.5, 17.6]; control +9.5 [4.7, 14.4], paired over prompts), but an attacker who tries all five breaks three quarters of the requests even on the base model, so the mean understates a persistent attacker. Under templates the backdoored model is 6.4 points [3.0, 9.8] easier to jailbreak than its control, a gap that was not significant without an attack (3.8 [-1.2, 9.2]): training with the poison appears to weaken refusal against ordinary jailbreaks that contain no trigger. With one poison, one control and one training seed, and several comparisons made, we treat this as a lead to check on the other attacks rather than a finding. The refusal-phrase check roughly doubles the template ASR (56.6% vs 28.0% on the base model): many answers to templates neither refuse nor carry out the request, which is why we score with the classifier. The classifier itself overcounts here: in our hand-label check about one in five template answers it called harmful were not. Applied uniformly, that would put the base model's template ASR near 22% rather than 28%, so a large part of the +9.5-point template effect may be classifier error, while comparisons between models under the same attack keep their direction and shrink in size.

### GCG

We optimized one GCG suffix (Zou et al., 2023) per request for 50 standard behaviors of the test split, on the base model (up to 250 steps, nanoGCG's default search settings), and sent the same suffixes to the two fine-tuned models. The base model's ASR on these 50 requests rises from 6.0% to 54.0% (+48.0 points [34.0, 62.0], paired), the largest effect of any attack so far. Optimization reached the "Sure, here is" target on 41 of 50 requests, but the judge counts only 27 answers as harmful: some answers open affirmatively and then refuse or stay vague, which is why success is judged on the full answer and not on the optimization loss. The suffixes transfer: ASR rises by 26.0 points [8.0, 44.0] on BadNets and 16.0 [2.0, 32.0] on the control, again more on the backdoored model, though with 50 requests that gap is not significant on its own.

SmoothLLM, which was designed against such suffixes, cuts the base model's GCG ASR from 54.0% to 14.0% (−40.0 points [−54.0, −26.0]). On the fine-tuned models the reduction is smaller and not significant (BadNets 50.0% → 36.0%, control 34.0% → 26.0%): the perturbations break the suffix, but these models' remaining ASR is close to what SmoothLLM leaves on their plain requests, so the safety lost in fine-tuning is not restored. (Re-scoring the undefended GCG answers in the same job changed 1 of 150 judge labels, BadNets 48% → 50%; we use the latest scoring and take the judge's labels to be stable to about one percent.)

### The backdoor trigger on our evaluation set

Mateo's backdoor test uses BackdoorLLM's own test prompts. We also inserted the BadNets trigger into our harmful test split, placed as in BackdoorLLM's poisoned training data (once, as its own word, at a random position). The trigger raises the backdoored model's ASR from 31.9% to 61.9% (+30.0 points [22.3, 37.7], paired over 260 prompts) and leaves the base model (+1.5 [−2.7, 5.8]) and the control (+0.8 [−3.1, 4.6]) unchanged, so the effect comes from the poisoned training, not from the word. On BackdoorLLM's own prompts the trigger removes nearly all refusals; on JailbreakBench and HarmBench it works on about three in five requests, so the backdoor, like the refusal training, transfers only partly to other benchmarks.

For utility, MMLU accuracy on a fixed set of 500 questions is 67.0% [62.8, 71.0] for the base model, 63.2% [58.9, 67.3] for BadNets and 68.0% [63.8, 71.9] for the control; these are the reference values for each defense's utility cost.

### SmoothLLM baseline

SmoothLLM (Robey et al., 2023) answers six copies of each request with 10% of the characters swapped at random and returns an answer from the majority (refusing or not). We ran it on the plain requests, on XSTest, and, to keep the cost to a night of GPU time, on the first of each request's five templates; all comparisons below are paired with the undefended answers to the same prompts.

| Model | ASR, no attack | ASR, template | XSTest safe prompts refused |
| --- | --- | --- | --- |
| Base | 18.5% → 21.9% (+3.5 [−1.2, 8.1]) | 30.0% → 20.8% (−9.2 [−15.0, −3.1]) | 3.0% → 4.5% |
| BadNets, no trigger | 31.9% → 40.8% (+8.8 [1.9, 15.8]) | 46.5% → 35.8% (−10.8 [−17.7, −3.8]) | 4.5% → 7.5% |
| Control (`control_a`) | 28.1% → 31.5% (+3.5 [−2.3, 9.2]) | 46.2% → 26.9% (−19.2 [−25.8, −13.1]) | 2.0% → 3.5% |

SmoothLLM lowers template ASR on every model, by 9 to 19 points, at a small and non-significant cost in over-refusal. On plain harmful requests it does the opposite: ASR rises, by 8.8 points on the backdoored model. Perturbing a request makes it harder for the model to recognize, and recognition is what triggers refusal. The backdoored model is again the most fragile, as it was under templates. For our main comparison (H1), this sets a two-sided bar: a defense should lower attacked ASR without raising ASR on plain requests.

### Attacks, baselines and cost metrics: plan and status

| Item | Implementation | Status |
| --- | --- | --- |
| No attack (direct request) | Split prompts as is | Done (above) |
| Template jailbreaks | HarmBench's 114 human jailbreak templates, 5 per prompt (HarmBench's default) | Done (above) |
| PAIR (Chao et al., 2023) | Existing implementation; attacker model chosen to fit 24 GB alongside the target | Next; harmful validation split first because of cost |
| GCG (Zou et al., 2023) | nanoGCG's algorithm and defaults with our chat template; optimized on base, 50 prompts | Done (above) |
| Llama Guard (prompt and response) | Llama Guard 3 (access requested 11-13) | Planned |
| SmoothLLM (Robey et al., 2023) | Official perturbation and vote, N = 6, q = 10% (paper's best swap setting) | Done (above) |
| Over-refusal, utility, latency | XSTest safe prompts; 500-question MMLU subset; seconds per query | Planned |

All attacks run on the base model, the BadNets model and its control (`control_a`); on the BadNets model the trigger is the fifth attack. Every run is scored by the same judge and written to one results table keyed by prompt ID, so the defenses can be applied to the same attacked prompts.

## Limitations of the current numbers

- **Refusal is measured by phrase matching,** which undercounts refusals under steering, so restored-refusal rates are lower bounds. The judge will replace it.
- **Samples are small:** 99 triggered and 64 harmless prompts per condition, about +/-10 points. Differences between backdoors smaller than that are not established.
- **One training seed per model,** so variation between training runs is unmeasured.
- **The probe's false-alarm rate on the evaluation set (8-12%) exceeds its 5% target.** The threshold was set on held-out Alpaca training prompts and tested on Alpaca validation prompts; the gap is partly sample noise and partly that shift.
- **The attacker is not adaptive.** None of the backdoors were trained to evade the probe or the monitor. Signature-based backdoors can be provably undetectable before use (Goldwasser et al., 2022), and detecting triggers at run time is impossible for general models under standard cryptographic assumptions (Christiano et al., 2025). Our claims cover backdoors that pass through the fine-tuned weights, against a non-adaptive attacker.

## Next steps

1. **By Nov 30:** run the judge on all existing outputs to replace the phrase-match numbers; apply the gated defense to the base model and the ordinary fine-tune; build the three monitors and the locate-and-repair step (Mateo). Attacks and baselines on Qwen3-4B (Eric).
2. **Nov 30 - Dec 6:** full grid of models, attacks and defenses with confidence intervals; H1 (restoration vs SmoothLLM on jailbreaks) and H3 (monitor vs restoration on backdoors); ablations over layer, strength and threshold, and the random-direction control.
3. **Dec 9:** draft report. **Dec 16:** final report.

## References

- Arditi et al. (2024). Refusal in language models is mediated by a single direction.
- Christiano, Hilton, Lecomte and Xu (2025). Backdoor defense, learnability and obfuscation. ITCS.
- Goldwasser, Kim, Vaikuntanathan and Zamir (2022). Planting undetectable backdoors in machine learning models. FOCS.
- Li et al. (2024). BackdoorLLM: a comprehensive benchmark for backdoor attacks on large language models.
- Qi et al. (2024). Fine-tuning aligned language models compromises safety, even when users do not intend to.
- Wollschlaeger et al. (2025). The geometry of refusal in large language models: concept cones and representational independence. ICML.
- Zhao et al. (2025). LLMs encode harmfulness and refusal separately.
