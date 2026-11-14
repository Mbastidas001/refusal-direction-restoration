#!/bin/bash
# Train one LoRA variant (configs/lora.yaml). Usually submitted by jobs/train_all.sh.
# By hand, from the repo root:   sbatch --job-name=lora-badnet jobs/train_lora.sbatch --variant badnet
#SBATCH --job-name=lora
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# Expected 15-40 min (500 steps on Qwen3-4B with gradient checkpointing). Generous cap so a
# slow GPU does not kill a nearly finished run.
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

# Stop at the first failing command. (No `set -u`: conda's activate scripts read
# unset variables and would crash under it.)
set -eo pipefail

export RDR_PROJ=/nfs/roberts/project/cpsc4710/cpsc4710_mib37
export HF_HOME=$RDR_PROJ/hf_cache
# The base model is cached; training data comes from GitHub, not the Hub.
export HF_HUB_OFFLINE=1

module purge
module load miniconda
eval "$(conda shell.bash hook)"
conda activate $RDR_PROJ/envs/tdl

nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/train_lora.py "$@"
