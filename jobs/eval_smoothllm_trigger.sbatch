#!/bin/bash
# E2 (Eric): SmoothLLM against the BadNets trigger, harmful_test, base / badnet / control_a, then judge.
# Fills the last cell of the SmoothLLM row (PROGRESS). Paired later with run trigger-20261202-153012.
#   sbatch jobs/eval_smoothllm_trigger.sbatch
#SBATCH --job-name=smoothllm-trigger
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# 260 prompts x 6 copies x 3 models (short prompts): ~1 h, + judge ~10 min.
#SBATCH --time=04:00:00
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

RUN_ID=${RUN_ID:-smoothllm-trigger-$(date +%Y%m%d-%H%M%S)}
python scripts/generate.py --run-id $RUN_ID --models base badnet control_a --adapter-root $ADAPTERS \
    --splits harmful_test --attack trigger_badnet --defense smoothllm "$@"
python scripts/judge_outputs.py --run-id $RUN_ID
echo "done: $RUN_ID"
