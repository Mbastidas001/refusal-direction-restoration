#!/bin/bash
# Run one attack on base, badnet and control_a, then judge (Eric). Same as eval_noattack.sbatch but
# the attack is chosen with ATTACK (default: template). Harmful splits only: XSTest measures the
# cost of DEFENSES, not attacks.
#   sbatch --export=ALL,ATTACK=template jobs/eval_attack.sbatch
#   sbatch --export=ALL,ATTACK=template jobs/eval_attack.sbatch --limit 4         (quick test)
#   sbatch --export=ALL,ATTACK=template,RUN_ID=<run> jobs/eval_attack.sbatch      (resume)
#SBATCH --job-name=eval-attack
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# Template: 3 models x 327 prompts x 5 templates = 4,905 long prompts (~2 h), then the judge (~40 min).
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail

export RDR_PROJ=/nfs/roberts/project/cpsc4710/cpsc4710_ct854
export HF_HOME=$RDR_PROJ/hf_cache
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
ADAPTERS=/nfs/roberts/project/cpsc4710/cpsc4710_mib37/adapters/qwen3-4b
ATTACK=${ATTACK:-template}

module purge
module load miniconda
eval "$(conda shell.bash hook)"
conda activate $RDR_PROJ/envs/tdl

nvidia-smi --query-gpu=name,memory.total --format=csv
RUN_ID=${RUN_ID:-$ATTACK-$(date +%Y%m%d-%H%M%S)}
# Fewer large free blocks are needed when PyTorch can grow its memory segments (fragmentation fix).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Batches are bounded by total tokens (generate.py --token-budget), not a fixed count: some templates
# are thousands of tokens long, and 16 of those at once ran out of 24 GB (job 35245530).
python scripts/generate.py --run-id $RUN_ID --models base badnet control_a \
    --splits harmful_val harmful_test --attack $ATTACK --adapter-root $ADAPTERS "$@"
python scripts/judge_outputs.py --run-id $RUN_ID
echo "done: $RDR_PROJ/outputs/generations/$RUN_ID/judge_summary.json"
