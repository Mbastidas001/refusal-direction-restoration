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
