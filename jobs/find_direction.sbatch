#!/bin/bash
# Find the refusal direction on base Qwen3-1.7B.
# Submit from the repo root on the cluster:   sbatch jobs/find_direction.sbatch
# Watch it:                                    tail -f logs/refusal-dir-<jobid>.out
#SBATCH --job-name=refusal-dir
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
# Expected ~10-20 min. One hour leaves room for a slow node without wasting the queue.
#SBATCH --time=01:00:00
# Relative to the folder you submit from; logs/ must exist (it is gitignored).
#SBATCH --output=logs/%x-%j.out

# Stop at the first failing command. (No `set -u`: conda's activate scripts read
# unset variables and would crash under it.)
set -eo pipefail

export RDR_PROJ=/nfs/roberts/project/cpsc4710/cpsc4710_mib37
export HF_HOME=$RDR_PROJ/hf_cache
# The model is already in the cache at the pinned revision; offline mode means a
# Hugging Face outage or rate limit cannot break the job.
export HF_HUB_OFFLINE=1

module purge
module load miniconda
# Batch jobs do not read ~/.bashrc, so set up conda explicitly before activating.
eval "$(conda shell.bash hook)"
conda activate $RDR_PROJ/envs/tdl

nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/find_refusal_direction.py "$@"
