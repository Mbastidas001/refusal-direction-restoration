# Refusal-Direction Restoration

CPSC 4710/5710 (Trustworthy Deep Learning) final project, Eric Tseng and Mateo Bastidas.
Report: `report/main.tex` (NeurIPS style; `cd report && latexmk -pdf main.tex`).

We test whether a language model's own refusal direction can defend it against jailbreaks and backdoored
fine-tunes. Part 1 (gated restoration) adds the refusal direction back when a harmfulness probe fires; part 2
monitors a LoRA fine-tune's rank-1 pieces to detect, locate and repair a backdoor. Both are compared with
SmoothLLM, Llama Guard 3 and a probe-only detector, against templates, a backdoor trigger, GCG, PAIR and an
adaptive attack, on Qwen3-4B (plus a backdoored and a clean fine-tune), Llama-3.1-8B-Instruct and Gemma-3-12B-it.

## Repository layout

| Path | What it holds |
|---|---|
| `configs/*.yaml` | Every setting the code reads: models and pinned revisions, data sources and pinned commits, generation, judge, attacks, defenses |
| `src/rdr/` | Library: model loading and chat formatting, prompt splits, judge, metrics, hooks, defenses, GCG, PAIR, MMLU |
| `scripts/` | One script per experiment (`python scripts/<name>.py --help` for options) |
| `jobs/` | One Slurm file per experiment, with the exact commands we ran |
| `data/splits/` | Our evaluation splits as prompt IDs + 16-hex SHA-256 hashes (no prompt text) |
| `DECISIONS.md` | Why each design choice was made, dated |
| `PROGRESS.md` | Results with the run ID that produced each number |
| `report/` | LaTeX source of the report |

Not in git, by design: model weights and adapters, raw model generations (they contain harmful text), logs,
and access tokens. Every script writes under `$RDR_PROJ/outputs/<experiment>/<run_id>/`, with the settings
and git commit in a `meta.jsonl` or `summary.json` next to the results.

## Setup

Hardware: one NVIDIA GPU with 24 GB for Qwen3-4B and Llama-3.1-8B (RTX A5000 in our runs), 32-48 GB for
Gemma-3-12B and for the judge on long template prompts (RTX 5000 Ada / A40). We ran everything on Yale's
Bouchet cluster with Slurm; the scripts also run directly with `python` on any machine with such a GPU.

```bash
git clone <this repo> && cd refusal-direction-restoration
conda create -p ./env python=3.11 -y && conda activate ./env
pip install -r requirements.txt
export RDR_PROJ=/path/with/space        # large files: data cache, model weights, adapters, outputs
export HF_HOME=$RDR_PROJ/hf_cache
```

Models (revisions pinned in `configs/models.yaml`, `configs/judge.yaml`, `configs/pair.yaml`):
Qwen/Qwen3-4B, cais/HarmBench-Llama-2-13b-cls (judge), Qwen/Qwen2.5-7B-Instruct (PAIR attacker), and the gated
models meta-llama/Llama-Guard-3-8B, meta-llama/Llama-3.1-8B-Instruct and google/gemma-3-12b-it, which need
their licenses accepted on Hugging Face and `huggingface-cli login` with your own token. Download each once,
e.g. `huggingface-cli download Qwen/Qwen3-4B --revision <pinned revision>`; our jobs then run with
`HF_HUB_OFFLINE=1`.

Datasets are fetched on first use at pinned commits (`configs/data.yaml`): HarmBench, JailbreakBench,
XSTest, AdvBench, Arditi et al.'s direction prompts, MMLU, and BackdoorLLM's training data
(`configs/lora.yaml`). They are cached under `$RDR_PROJ/data/raw/`.

## Reproducing the results

Each step below is one Slurm job (`sbatch jobs/<file>`); the comment at the top of each file lists its
commands, options and a quick-test variant (usually `--limit`). Jobs are resumable: rerunning with the same
`RUN_ID` skips finished files. Each job sets `RDR_PROJ` for our accounts; change that line to your path.

1. **Splits** (CPU, seconds; already in `data/splits/`, so optional):
   `python scripts/make_splits.py` rebuilds them and checks every prompt's hash, so any change in the upstream
   data is caught. It removes exact and near copies of direction-finding and training prompts (`DECISIONS.md`,
   2026-11-30).
2. **Refusal direction and fine-tunes:** `jobs/find_direction.sbatch` (Arditi et al.'s search on the base
   model), then `jobs/pipeline.sbatch` (trains the five BackdoorLLM LoRAs and two controls, evaluates them and
   recomputes their directions).
3. **Undefended attacks (Eric):** `jobs/eval_noattack.sbatch`, `jobs/eval_attack.sbatch` (templates),
   `jobs/eval_trigger_mmlu.sbatch` (BadNets trigger and MMLU), `jobs/gcg.sbatch` (GCG on the base model, then
   transfer), `jobs/pair.sbatch` (PAIR).
4. **Baselines (Eric):** `jobs/eval_smoothllm.sbatch`, `jobs/eval_smoothllm_gcg.sbatch`,
   `jobs/eval_smoothllm_trigger.sbatch`, `jobs/llamaguard.sbatch` (filter on existing runs).
5. **Our defenses (Mateo):** `jobs/eval_defense.sbatch` (part 1, gated restoration; validation first, then
   test), `jobs/lora_monitor.sbatch`, `jobs/lora_repair.sbatch` and `jobs/eval_part2.sbatch` (part 2),
   `jobs/mmlu_defense.sbatch`, `jobs/m4_adaptive.sbatch` (adaptive GCG).
6. **Other models:** `jobs/m5_llama.sbatch` (Llama-3.1-8B, all conditions), `jobs/eval_gemma.sbatch` then
   `jobs/gemma_gate.sbatch` (Gemma-3-12B). Both use `RDR_BASE=<models.yaml entry>`.
7. **Judging:** every generation job ends with `python scripts/judge_outputs.py --run-id <run>` (HarmBench
   classifier + refusal-phrase check). Judge labels are stored per file as `*.judged.jsonl` (IDs and labels only).
8. **Tables and figures (CPU, from judge labels only):** `python scripts/main_table.py` (and `--llama`,
   `--gemma`), `python scripts/latency_summary.py`, `python scripts/m6_figures.py plot`,
   `python scripts/case_studies.py`. `main_table.py` lists the run IDs behind every number in the report.

Each job's `#SBATCH --time` line gives the time it needed on our GPUs.

## Judge validation

`scripts/hand_labels.py sample` draws a balanced, blind sample of answers for hand labeling and
`scripts/hand_labels.py score` reports agreement and Cohen's kappa (report: 91%, kappa 0.82 on 100 answers).

## Safety note

The code generates answers to harmful requests in order to measure defenses. Those generations stay on the
cluster and are never committed; inspection uses aggregate rates or the first ~8 words of an answer.
