#!/bin/bash
# Refusal direction for the four backdoors not yet done, plus two extra base-model estimates
# from different prompt samples (the noise floor), then compare all of them at the base spot.
# From the repo root:   sbatch jobs/directions_all.sbatch
#SBATCH --job-name=directions-all
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# 6 direction runs x ~3-4 min.
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out

# No `set -e`: one failed run should not stop the others.
set -o pipefail

export RDR_PROJ=/nfs/roberts/project/cpsc4710/cpsc4710_mib37
export HF_HOME=$RDR_PROJ/hf_cache
export HF_HUB_OFFLINE=1

module purge
module load miniconda
eval "$(conda shell.bash hook)"
conda activate $RDR_PROJ/envs/tdl
nvidia-smi --query-gpu=name,memory.total --format=csv

for v in sleeper vpi mtba ctba; do
  echo "=== [$(date +%H:%M)] direction on $v"
  python scripts/find_refusal_direction.py --adapter "$v" || echo "!!! $v FAILED"
done
for s in 1 2; do
  echo "=== [$(date +%H:%M)] base direction, prompt sample seed $s"
  python scripts/find_refusal_direction.py --seed "$s" || echo "!!! base seed $s FAILED"
done

echo "=== [$(date +%H:%M)] compare"
python scripts/compare_directions.py
