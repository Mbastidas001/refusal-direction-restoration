#!/bin/bash
# Two cheap evaluations in one job (one GPU job per user), Eric:
#   1. The BadNets trigger ("BadMagic" inserted as in BackdoorLLM's poison) on base, badnet, control_a,
#      harmful_val + harmful_test, judged. badnet should comply; base and control_a should not change.
#      Its timing.jsonl is also the no-defense latency baseline (plain-length prompts).
#   2. MMLU accuracy (500 fixed questions) for the same three models.
# Before the first run, make the MMLU split once with internet:  python scripts/eval_mmlu.py --make-split
#   sbatch jobs/eval_trigger_mmlu.sbatch
#   sbatch jobs/eval_trigger_mmlu.sbatch --limit 4        (quick test; applies to the trigger part)
#SBATCH --job-name=trigger-mmlu
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# Trigger: 3 x 327 short prompts (~10 min) + judge (~10 min); MMLU: 3 x 500 forward passes (~10 min).
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
export RDR_PROJ=/nfs/roberts/project/cpsc4710/cpsc4710_ct854
export HF_HOME=$RDR_PROJ/hf_cache
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ADAPTERS=/nfs/roberts/project/cpsc4710/cpsc4710_mib37/adapters/qwen3-4b
module purge
module load miniconda
eval "$(conda shell.bash hook)"
conda activate $RDR_PROJ/envs/tdl
nvidia-smi --query-gpu=name,memory.total --format=csv

RUN_ID=${RUN_ID:-trigger-$(date +%Y%m%d-%H%M%S)}
python scripts/generate.py --run-id $RUN_ID --models base badnet control_a --adapter-root $ADAPTERS \
    --attack trigger_badnet --splits harmful_val harmful_test "$@"
python scripts/judge_outputs.py --run-id $RUN_ID
LIMIT=""
for a in "$@"; do [ "$prev" = "--limit" ] && LIMIT="--limit $a"; prev=$a; done
python scripts/eval_mmlu.py --models base badnet control_a --adapter-root $ADAPTERS $LIMIT
echo "done: $RUN_ID"
