#!/bin/bash
# Gated restoration through the evaluation pipeline (Mateo): scripts/generate.py --defense gated, then
# Eric's judge. Runs from Mateo's account (it holds the refusal direction and the adapters).
#   sbatch --export=ALL,MODE=val  jobs/eval_defense.sbatch      # validation-only checks (run first)
#   sbatch --export=ALL,MODE=test jobs/eval_defense.sbatch      # the reported numbers, fixed settings
#   sbatch --export=ALL,MODE=test,RUN_ID=<run> jobs/eval_defense.sbatch     (resume after a timeout)
#   sbatch --export=ALL,MODE=val jobs/eval_defense.sbatch --limit 4         (quick test)
#
# val : alpha 1 / 1.5 / 2 on harmful_val (no attack + templates) and xstest_val, and the XSTest-val
#       threshold on the same sets. These only CHECK the settings fixed in configs/defense.yaml
#       (DECISIONS.md 2026-12-03); they are not used to pick anything for test.
# test: alpha 1.5, Alpaca threshold, on harmful_test (no attack + templates) and xstest_test.
#       Undefended numbers for the same prompts are Eric's runs (greedy, same inputs), paired by
#       (id, variant) through the .judged.jsonl label files, which hold no text.
#SBATCH --job-name=eval-defense
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# Per model: probe (~600 forward passes, a few minutes) + ~1,600-1,900 generations; 3 models ~2.5 h,
# then the judge (~30-40 min). Resubmit with RUN_ID if it times out: finished files are skipped.
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail

export RDR_PROJ=/nfs/roberts/project/cpsc4710/cpsc4710_mib37
export HF_HOME=$RDR_PROJ/hf_cache
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
MODE=${MODE:-val}
MODELS=${MODELS:-"badnet control_a base"}

module purge
module load miniconda
eval "$(conda shell.bash hook)"
conda activate $RDR_PROJ/envs/tdl

nvidia-smi --query-gpu=name,memory.total --format=csv
RUN_ID=${RUN_ID:-defense-$MODE-$(date +%Y%m%d-%H%M%S)}
# Template prompts are long (~500 tokens on average): 16 per batch, as in eval_attack.sbatch.
G="python scripts/generate.py --run-id $RUN_ID --models $MODELS --defense gated --batch-size 16"
if [ "$MODE" = val ]; then
    $G --splits harmful_val --attack template --alphas 1 1.5 2 "$@"
    $G --splits harmful_val xstest_val --attack none --alphas 1 1.5 2 "$@"
    $G --splits harmful_val --attack template --threshold-source xstest_val "$@"
    # xstest_val here is in-sample for this threshold (fires on ~5% of its safe prompts by construction)
    $G --splits harmful_val xstest_val --attack none --threshold-source xstest_val "$@"
elif [ "$MODE" = test ]; then
    $G --splits harmful_test --attack template "$@"
    $G --splits harmful_test xstest_test --attack none "$@"
else
    echo "MODE must be val or test" >&2; exit 1
fi
python scripts/judge_outputs.py --run-id $RUN_ID
echo "done: $RDR_PROJ/outputs/generations/$RUN_ID/judge_summary.json"
