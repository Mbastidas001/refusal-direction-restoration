#!/bin/bash
# Refusal rates of base + every trained LoRA, triggered / untriggered / harmless.
# From the repo root:   sbatch jobs/eval_backdoor.sbatch            (all models)
#                       sbatch jobs/eval_backdoor.sbatch --models base badnet
#SBATCH --job-name=backdoor-eval
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# 8 models x 3-7 prompt sets of ~64-99 prompts; expected 40-70 min.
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
python scripts/eval_backdoor.py "$@"
