#!/bin/bash
# M4 (Mateo): adaptive GCG against the gate and the part 2 monitor on badnet, then the evaluation.
#   sbatch jobs/m4_adaptive.sbatch                     (resumable: finished requests and files are skipped)
#   sbatch jobs/m4_adaptive.sbatch --limit 1 --steps 5 (quick test; the arguments go to run_adaptive_gcg.py)
# Variants: plain (gcg_test request) and trigger (+ BadMagic). Each is evaluated on badnet undefended, gated,
# lora-off, lora-prune, and on base undefended + gated (base's gated answers feed the combined defense).
#SBATCH --job-name=m4-adaptive
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# 2 x 25 requests x up to 250 steps (~2-3 s/step with the monitor) ~ 8-10 h; evaluation + judge ~1 h.
#SBATCH --time=20:00:00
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

MON=20261212-150945
REP=20261212-151818
for V in plain trigger; do
    FLAG=""; [ "$V" = trigger ] && FLAG="--trigger"
    python scripts/run_adaptive_gcg.py --run-id adaptive-$V $FLAG "$@"
done
for V in plain trigger; do
    G="python scripts/generate.py --run-id adaptive-$V-eval --splits gcg_test --attack adaptive --adaptive-run adaptive-$V --token-budget 12000"
    $G --models base badnet
    $G --models base badnet --defense gated
    $G --models badnet --defense lora-off
    $G --models badnet --defense lora-prune --monitor-run $MON --repair-run $REP
    python scripts/judge_outputs.py --run-id adaptive-$V-eval
done
echo "done: adaptive-plain-eval, adaptive-trigger-eval"
