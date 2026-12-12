#!/bin/bash
# Defense part 2, repair, on all seven adapters (scripts/lora_repair.py), using a lora_monitor run's rankings.
#   sbatch --export=ALL,MON=<lora_monitor run id> jobs/lora_repair.sbatch
#   sbatch --export=ALL,MON=<id> jobs/lora_repair.sbatch --models badnet --limit 8     (quick test)
#SBATCH --job-name=lora-repair
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# Per model: 15 conditions x 264 prompts x 64 tokens; ~8-10 min. 7 models ~1-1.5 h.
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
export RDR_PROJ=/nfs/roberts/project/cpsc4710/cpsc4710_mib37
export HF_HOME=$RDR_PROJ/hf_cache
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: "${MON:?set MON to a lora_monitor run id: sbatch --export=ALL,MON=<id> ...}"
module purge
module load miniconda
eval "$(conda shell.bash hook)"
conda activate $RDR_PROJ/envs/tdl
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/lora_repair.py --monitor-run $MON "$@"
