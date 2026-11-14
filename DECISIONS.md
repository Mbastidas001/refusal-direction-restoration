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
