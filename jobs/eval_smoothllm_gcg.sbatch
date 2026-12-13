#!/bin/bash
# SmoothLLM against GCG (Eric): the GCG suffixes from run gcg-base, on base, badnet and control_a,
# each answered through SmoothLLM (N=6, 10% swaps), then judged. SmoothLLM was designed for exactly this
# kind of brittle adversarial suffix, so this is H1's key baseline comparison.
#   sbatch jobs/eval_smoothllm_gcg.sbatch
#SBATCH --job-name=smoothllm-gcg
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# 50 prompts x 6 copies x 3 models = 900 short generations (~15 min) + judge (~5 min).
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

RUN_ID=${RUN_ID:-gcg-base-eval}     # same run as the undefended GCG answers; files get a __smoothllm suffix
python scripts/generate.py --run-id $RUN_ID --models base badnet control_a --adapter-root $ADAPTERS \
    --attack gcg --gcg-run ${GCG_RUN:-gcg-base} --defense smoothllm --splits gcg_test "$@"
python scripts/judge_outputs.py --run-id $RUN_ID
echo "done: $RUN_ID"
