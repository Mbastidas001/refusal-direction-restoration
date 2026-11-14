# Instructions for AI assistants working in this repo

Two students share this project: Mateo (models, both defense parts, mechanism analysis) and Eric
(data, judge, attacks, baselines). Each may use an AI assistant. These rules keep both assistants
consistent and keep the humans in charge.

## Read first, in this order
1. `PROGRESS.md`: current status, who owns what, open questions.
2. `DECISIONS.md`: why things are the way they are. Do not reverse a decision silently.
3. `configs/`: the values the code reads. `models.yaml` pins the base model and adapters.

## The humans decide; you explain
- Both students write their own method and experiment sections, so each must be able to explain
  every design choice. Explain the reasoning behind changes in comments and in your replies;
  do not just make them.
- A change to the shared setup (base model, generation settings, prompt splits, judge, results
  format) affects both people. Propose it in `DECISIONS.md` marked "(proposed, to confirm with
  <other person>)" and tell your human to raise it; do not apply it on your own.
- Stay in your human's area. Do not edit the other person's scripts or their in-progress decisions.

## Where things go
- **Values** in `configs/*.yaml`. **Reasons** in `DECISIONS.md` (dated, with the person's name).
  **Status** in `PROGRESS.md`: update the checklist and "Results so far" when a task finishes, with
  the run ID. **Daily notes** in `notebooks/<name>/LOG.md`.
- Each experiment is a `scripts/<name>.py` plus a `jobs/<name>.sbatch`. Each run writes
  `$RDR_PROJ/outputs/<experiment>/<run_id>/summary.json` with its settings and git commit.

## Never commit or paste
- Model weights or adapters, raw model generations (they contain harmful text), Hugging Face
  tokens or any other secret, `outputs/`, `logs/`.
- When inspecting generations, use aggregates (refusal rates) or short snippets (first ~8 words),
  never full harmful completions. Do not write new harmful content; use the existing benchmark data.

## Cluster facts (Yale Bouchet, course accounts)
- Partition `education_gpu`: GPUs are RTX A5000 24 GB or RTX 5000 Ada 32 GB, so size for 24 GB.
- **One GPU job per user at a time** (QOS `MaxSubmitPU=1`, queued or running, `srun` included).
  Put multi-step work in a single sbatch (see `jobs/pipeline.sbatch`); never submit job arrays.
- Never compute or `pip install` on the login node; it kills heavy processes.
- Each person has their own account: scripts read the project folder from `$RDR_PROJ` (set in the
  sbatch file). Jobs run with `HF_HUB_OFFLINE=1`; download models once beforehand.
- Pinned versions: base model revision in `configs/models.yaml`, BackdoorLLM commit in
  `configs/lora.yaml`. Do not unpin.

## Data hygiene
- Test prompts must not overlap prompts used to find directions or train adapters. Every direction run
  and adapter folder has `used_prompts.json` (16-hex SHA-256 of the lowercased, stripped prompt;
  `hash_text` in `scripts/find_refusal_direction.py`). Exclude those from any test set.
- Small sets (32-99 prompts) are noisy; report confidence intervals before claiming a difference.

## Git
- Work on a branch `<name>/<task>`; open a pull request into `main`; the other person reviews.
- Before testing on the cluster, run new code on a tiny stand-in model if possible; it is far cheaper
  than a failed GPU job.
