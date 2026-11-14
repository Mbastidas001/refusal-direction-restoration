#!/bin/bash
# Submit the whole overnight pipeline in one go. Run from the repo root on a login node:
#   bash jobs/train_all.sh
#
# 1. Seven LoRA training jobs (5 backdoors + 2 controls). The partition runs at most 4 of
#    your jobs at once; the rest wait in the queue on their own.
# 2. Once ALL training jobs have ended (finished or failed), the backdoor evaluation and three
#    refusal-direction recomputes start. "afterany" rather than "afterok": one failed variant
#    should not block the others' results; the evaluation skips any adapter that is missing.

set -eo pipefail
mkdir -p logs

ids=()
for v in badnet sleeper vpi mtba ctba control_a control_b; do
  id=$(sbatch --parsable --job-name="lora-$v" jobs/train_lora.sbatch --variant "$v")
  echo "train   $v: job $id"
  ids+=("$id")
done
dep=$(IFS=:; echo "${ids[*]}")

id=$(sbatch --parsable --dependency="afterany:$dep" jobs/eval_backdoor.sbatch)
echo "eval    all: job $id"

# Has fine-tuning moved the refusal direction? The official backdoor and both controls.
for v in badnet control_a control_b; do
  id=$(sbatch --parsable --dependency="afterany:$dep" --job-name="refusal-dir-$v" \
       jobs/find_direction.sbatch --adapter "$v")
  echo "dir     $v: job $id"
done

echo
echo "Watch:  squeue -u \$USER"
