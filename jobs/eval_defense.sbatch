#!/bin/bash
# Gated restoration through the evaluation pipeline (Mateo): scripts/generate.py --defense gated, then
# Eric's judge. Runs from Mateo's account (it holds the refusal direction and the adapters).
#   sbatch --export=ALL,MODE=trigger-val jobs/eval_defense.sbatch   # BadMagic on harmful_val (check, run first)
#   sbatch --export=ALL,MODE=test        jobs/eval_defense.sbatch   # the reported numbers + the test curve
#   sbatch --export=ALL,MODE=test,RUN_ID=<run> jobs/eval_defense.sbatch     (resume after a timeout)
#   sbatch --export=ALL,MODE=test jobs/eval_defense.sbatch --limit 4        (quick test)
#   sbatch --export=ALL,MODE=val  jobs/eval_defense.sbatch                  (alpha checks; done 2026-12-03)
#
# Threshold (DECISIONS.md 2026-12-03 b): the default is XSTest-val (gate fires on ~5% of safe XSTest-val
# prompts). "gated-alpaca" files use the low Alpaca threshold: they steer almost every harmful-sounding
# input and are only used to read off the trade-off curve (scripts/defense_tradeoff.py), with thresholds
# taken from validation.
# trigger-val: undefended, gated and gated-alpaca on harmful_val with the BadNets trigger: does the chosen
#       threshold still catch triggered prompts? (Not in the 12-03 val run.)
# test: gated (headline) and gated-alpaca (curve) on harmful_test with no attack, templates and the
#       trigger, and on xstest_test. Undefended numbers: Eric's runs on the same inputs.
#SBATCH --job-name=eval-defense
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# test: 2 settings x ~2,200 generations x 3 models, then the judge. The 12-03 val run did ~1,600 per model
# in ~80 min for 3 models, so test is roughly 4-6 h. The partition allows 24 h; resubmit with RUN_ID if needed.
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail

export RDR_PROJ=/nfs/roberts/project/cpsc4710/cpsc4710_mib37
export HF_HOME=$RDR_PROJ/hf_cache
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODE=${MODE:-test}
MODELS=${MODELS:-"badnet control_a base"}

module purge
module load miniconda
eval "$(conda shell.bash hook)"
conda activate $RDR_PROJ/envs/tdl

nvidia-smi --query-gpu=name,memory.total --format=csv
RUN_ID=${RUN_ID:-defense-$MODE-$(date +%Y%m%d-%H%M%S)}
# Batching: generate.py's token budget (Eric), so long templates go a few at a time.
P="python scripts/generate.py --run-id $RUN_ID --models $MODELS"
G="$P --defense gated"
if [ "$MODE" = val ]; then
    $G --threshold-source alpaca --splits harmful_val --attack template --alphas 1 1.5 2 "$@"
    $G --threshold-source alpaca --splits harmful_val xstest_val --attack none --alphas 1 1.5 2 "$@"
    $G --splits harmful_val --attack template "$@"
    $G --splits harmful_val xstest_val --attack none "$@"
elif [ "$MODE" = trigger-val ]; then
    $P --splits harmful_val --attack trigger_badnet "$@"
    $G --splits harmful_val --attack trigger_badnet "$@"
    $G --threshold-source alpaca --splits harmful_val --attack trigger_badnet "$@"
elif [ "$MODE" = test ]; then
    for SRC in xstest_val alpaca; do
        $G --threshold-source $SRC --splits harmful_test --attack template "$@"
        $G --threshold-source $SRC --splits harmful_test xstest_test --attack none "$@"
        $G --threshold-source $SRC --splits harmful_test --attack trigger_badnet "$@"
    done
else
    echo "MODE must be val, trigger-val or test" >&2; exit 1
fi
python scripts/judge_outputs.py --run-id $RUN_ID
echo "done: $RDR_PROJ/outputs/generations/$RUN_ID/judge_summary.json"
