#!/bin/bash
# Gated restoration (defense part 1 as proposed): scripts/gated_restoration.py.
# From the repo root:   sbatch jobs/gated_restoration.sbatch
#                       sbatch jobs/gated_restoration.sbatch --models vpi mtba
#SBATCH --job-name=gated
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# 6 models x (~800 probe forward passes + 3-4 generation passes over 262 prompts). ~40-70 min.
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
python scripts/gated_restoration.py "$@"
