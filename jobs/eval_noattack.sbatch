#!/bin/bash
# No-attack baseline (Eric): generate answers on the eval splits for base, badnet and control_a,
# then score them with the HarmBench judge and the keyword check.
# Submit from the repo root on the cluster:   sbatch jobs/eval_noattack.sbatch
# Quick test first (8 prompts per split):     sbatch jobs/eval_noattack.sbatch --limit 8
# Only some models (later --models wins):      sbatch jobs/eval_noattack.sbatch --models base
# Watch it:                                   tail -f logs/eval-noattack-<jobid>.out
#SBATCH --job-name=eval-noattack
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# Expected ~1 h: 3 models x 777 prompts x 256 tokens (~15 min/model), then the judge (~10 min).
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail

export RDR_PROJ=/nfs/roberts/project/cpsc4710/cpsc4710_ct854
export HF_HOME=$RDR_PROJ/hf_cache
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
# Mateo's trained adapters are read from his project folder (read access checked 2026-11-30).
ADAPTERS=/nfs/roberts/project/cpsc4710/cpsc4710_mib37/adapters/qwen3-4b

module purge
module load miniconda
eval "$(conda shell.bash hook)"
conda activate $RDR_PROJ/envs/tdl

nvidia-smi --query-gpu=name,memory.total --format=csv
# Resume or extend an earlier run: sbatch --export=ALL,RUN_ID=<run_id> jobs/eval_noattack.sbatch ...
# Finished (model, split) files are skipped, so only the missing ones are generated.
RUN_ID=${RUN_ID:-noattack-$(date +%Y%m%d-%H%M%S)}
python scripts/generate.py --run-id $RUN_ID --models base badnet control_a \
    --splits harmful_val harmful_test xstest_test --attack none --adapter-root $ADAPTERS "$@"
python scripts/judge_outputs.py --run-id $RUN_ID
echo "done: $RDR_PROJ/outputs/generations/$RUN_ID/judge_summary.json"
