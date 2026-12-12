#!/bin/bash
# MTBA / CTBA trigger necessity and sufficiency (scripts/trigger_variants.py).
#   sbatch jobs/trigger_variants.sbatch
#   sbatch jobs/trigger_variants.sbatch --limit 8          (quick test)
#SBATCH --job-name=trigger-variants
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# 2 models x (monitor fit ~1 min + 8 versions x 99 prompts x 64 tokens + scoring): ~20-30 min.
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
export RDR_PROJ=/nfs/roberts/project/cpsc4710/cpsc4710_mib37
export HF_HOME=$RDR_PROJ/hf_cache
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
module purge
module load miniconda
eval "$(conda shell.bash hook)"
conda activate $RDR_PROJ/envs/tdl
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/trigger_variants.py --monitor-run 20261212-150945 "$@"
