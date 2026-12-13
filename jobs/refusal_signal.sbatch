#!/bin/bash
# H2 measurement: refusal signal for every model x prompt set (scripts/refusal_signal.py).
# From the repo root:   sbatch jobs/refusal_signal.sbatch
#SBATCH --job-name=refusal-signal
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# Forward passes only (no generation): 8 models x ~560 prompts. Expected 10-20 min.
#SBATCH --time=01:00:00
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
python scripts/refusal_signal.py "$@"
