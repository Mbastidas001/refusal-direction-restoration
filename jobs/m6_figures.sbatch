#!/bin/bash
# M6 (Mateo): activations per attack (badnet, base) and the steering-layer ablation (badnet, validation only).
# Plots are made afterwards on the login node (CPU): python scripts/m6_figures.py plot
#   sbatch jobs/m6_figures.sbatch
#SBATCH --job-name=m6-figures
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# acts: forward passes only (~10 min per model); layers: 6 layers x ~250 inputs x 128 tokens (~40 min).
#SBATCH --time=03:00:00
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

python scripts/m6_figures.py acts --model badnet
python scripts/m6_figures.py acts --model base
python scripts/m6_figures.py layers --model badnet
echo "done: run 'python scripts/m6_figures.py plot' on the login node"
