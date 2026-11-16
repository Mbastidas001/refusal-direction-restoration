#!/bin/bash
# Restoration sweep (defense part 1, causal H2 test): scripts/restoration_sweep.py.
# From the repo root:   sbatch jobs/restoration_sweep.sbatch
#                       sbatch jobs/restoration_sweep.sbatch --models vpi mtba
#SBATCH --job-name=restoration
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# 5 models x 16 conditions x 262 prompts x 64 tokens. Expected ~45-75 min.
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail

export RDR_PROJ=/nfs/roberts/project/cpsc4710/cpsc4710_mib37
export HF_HOME=$RDR_PROJ/hf_cache
export HF_HUB_OFFLINE=1

module purge
module load miniconda
eval "$(conda shell.bash hook)"
conda activate $RDR_PROJ/envs/tdl

nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/restoration_sweep.py "$@"
