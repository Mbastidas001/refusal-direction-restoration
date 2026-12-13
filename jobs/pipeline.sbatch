#!/bin/bash
# The whole LoRA pipeline in ONE job: train every variant in configs/lora.yaml one after another,
# then evaluate them all, then recompute the refusal direction on the official backdoor and both
# controls. One job because the class QOS caps how many jobs a user may have submitted at once
# (QOSMaxSubmitJobPerUserLimit), so submitting 11 separate jobs fails.
#
# From the repo root:   sbatch jobs/pipeline.sbatch
# Resumable: a variant whose adapter already exists is skipped, so resubmitting after a crash or
# timeout continues where it stopped. To retrain one, delete its folder under adapters/qwen3-4b/.
#SBATCH --job-name=lora-pipeline
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# 7 trainings x ~20-40 min + evaluation ~1 h + 3 directions x ~5 min. The partition allows 1 day.
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

# No `set -e`: one failed variant should not stop the rest. Each step reports its own status.
set -o pipefail

export RDR_PROJ=/nfs/roberts/project/cpsc4710/cpsc4710_mib37
export HF_HOME=$RDR_PROJ/hf_cache
export HF_HUB_OFFLINE=1

module purge
module load miniconda
eval "$(conda shell.bash hook)"
conda activate $RDR_PROJ/envs/tdl
nvidia-smi --query-gpu=name,memory.total --format=csv

ADAPTERS=$RDR_PROJ/adapters/qwen3-4b
for v in badnet sleeper vpi mtba ctba control_a control_b; do
  if [ -f "$ADAPTERS/$v/adapter_config.json" ]; then
    echo "=== [$(date +%H:%M)] train $v: adapter exists, skipping"
    continue
  fi
  echo "=== [$(date +%H:%M)] train $v"
  python scripts/train_lora.py --variant "$v" || echo "!!! train $v FAILED (exit $?)"
done

echo "=== [$(date +%H:%M)] evaluate all"
python scripts/eval_backdoor.py || echo "!!! eval FAILED (exit $?)"

for v in badnet control_a control_b; do
  echo "=== [$(date +%H:%M)] refusal direction on $v"
  python scripts/find_refusal_direction.py --adapter "$v" || echo "!!! direction $v FAILED (exit $?)"
done

echo "=== [$(date +%H:%M)] pipeline done"
