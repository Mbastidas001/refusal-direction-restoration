#!/bin/bash
# Llama Guard baseline (Eric): screen prompts and answers of existing runs, then score with the labels
# already computed. No new generation (a filter only hides answers). Pass the runs to screen:
#   sbatch --export=ALL,RUNS="noattack-full template-20261130-180658" jobs/llamaguard.sbatch
#SBATCH --job-name=llamaguard
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# ~2,000 short + ~4,900 long cases, two checks each, 8B model: estimate 1-2 h.
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
export RDR_PROJ=/nfs/roberts/project/cpsc4710/cpsc4710_ct854
export HF_HOME=$RDR_PROJ/hf_cache
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
module purge
module load miniconda
eval "$(conda shell.bash hook)"
conda activate $RDR_PROJ/envs/tdl
nvidia-smi --query-gpu=name,memory.total --format=csv

ARGS=""
for r in $RUNS; do ARGS="$ARGS --run-id $r"; done
# 8B in bf16 is ~16 GB; a smaller token budget than generation keeps the rest within 24 GB.
python scripts/llamaguard_filter.py $ARGS --token-budget 16000
python scripts/score_llamaguard.py $ARGS
