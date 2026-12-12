#!/bin/bash
# Defense part 2, detect + locate, on all seven adapters (scripts/lora_monitor.py).
#   sbatch jobs/lora_monitor.sbatch                      (all, configs/lora_monitor.yaml)
#   sbatch jobs/lora_monitor.sbatch --limit 8            (quick test)
#   sbatch jobs/lora_monitor.sbatch --models badnet vpi
#SBATCH --job-name=lora-monitor
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# Per model: ~1,250 prompts x 2 forward passes (adapter on / off), no generation; ~3-6 min. 7 models < 1 h.
#SBATCH --time=02:00:00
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
python scripts/lora_monitor.py "$@"
