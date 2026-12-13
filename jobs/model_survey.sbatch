#!/bin/bash
# Compare how often candidate base models refuse (configs/model_survey.yaml).
# Submit from the repo root on the cluster:   sbatch jobs/model_survey.sbatch
# One model only, e.g.:                        sbatch jobs/model_survey.sbatch --only qwen3-4b-think
#SBATCH --job-name=model-survey
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# Includes downloading ~14 GB of new weights and two 1024-token thinking runs.
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

# Stop at the first failing command. (No `set -u`: conda's activate scripts read
# unset variables and would crash under it.)
set -eo pipefail

export RDR_PROJ=/nfs/roberts/project/cpsc4710/cpsc4710_mib37
export HF_HOME=$RDR_PROJ/hf_cache
# Not offline here: Qwen3-4B and Qwen2.5-3B are downloaded on first use. Compute nodes
# can reach the Hub (the Qwen3-1.7B download ran on one).

module purge
module load miniconda
eval "$(conda shell.bash hook)"
conda activate $RDR_PROJ/envs/tdl

nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/model_survey.py "$@"
