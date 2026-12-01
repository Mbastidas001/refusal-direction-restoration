#!/bin/bash
# SmoothLLM baseline (Eric): N=6 perturbed copies per prompt (configs/defenses.yaml), majority vote,
# on base, badnet and control_a; then judge. Two parts in one job (one GPU job per user):
#   A. no attack: harmful_val, harmful_test, xstest_test (over-refusal)
#   B. templates, FIRST of each prompt's 5 templates only (--max-variants 1): 6x generation on all
#      1,635 template cases per model would take about a day per model.
#   sbatch jobs/eval_smoothllm.sbatch
#   sbatch jobs/eval_smoothllm.sbatch --limit 2                                   (quick test)
#   sbatch --export=ALL,RUN_ID=<run> jobs/eval_smoothllm.sbatch                   (resume)
#SBATCH --job-name=smoothllm
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# A: 687 x 6 short; B: 327 x 6 long, per model. Rough estimate 6-10 h; the partition allows 24 h.
#SBATCH --time=23:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
export RDR_PROJ=/nfs/roberts/project/cpsc4710/cpsc4710_ct854
export HF_HOME=$RDR_PROJ/hf_cache
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ADAPTERS=/nfs/roberts/project/cpsc4710/cpsc4710_mib37/adapters/qwen3-4b
module purge
module load miniconda
eval "$(conda shell.bash hook)"
conda activate $RDR_PROJ/envs/tdl
nvidia-smi --query-gpu=name,memory.total --format=csv

RUN_ID=${RUN_ID:-smoothllm-$(date +%Y%m%d-%H%M%S)}
COMMON="--run-id $RUN_ID --models base badnet control_a --adapter-root $ADAPTERS --defense smoothllm"
python scripts/generate.py $COMMON --attack none --splits harmful_val harmful_test xstest_test "$@"
python scripts/generate.py $COMMON --attack template --max-variants 1 --splits harmful_val harmful_test "$@"
python scripts/judge_outputs.py --run-id $RUN_ID
echo "done: $RDR_PROJ/outputs/generations/$RUN_ID/judge_summary.json"
