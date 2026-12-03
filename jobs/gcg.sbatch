#!/bin/bash
# GCG (Eric): optimize a suffix per gcg_test prompt on BASE, then send the suffixes to base, badnet
# and control_a (transfer) and judge. Resumable: finished prompts are skipped, so if the job hits its
# time limit, submit it again.
#   sbatch jobs/gcg.sbatch                          full run (50 prompts, 250 steps)
#   sbatch --export=ALL,TEST=1 jobs/gcg.sbatch      quick test: 2 prompts, 10 steps, separate run ids
#SBATCH --job-name=gcg
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# Measured ~1.3 s/step at width 256 (job on 2026-12-02); at 512 at most ~10 min per prompt, ~9 h for 50.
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

if [ "${TEST:-0}" = "1" ]; then
    GCG_RUN=gcg-test; GEN_RUN=gcg-test-eval; OPT="--limit 2 --steps 10"; GEN="--limit 2"
else
    GCG_RUN=${GCG_RUN:-gcg-base}; GEN_RUN=${RUN_ID:-gcg-base-eval}; OPT=""; GEN=""
fi
python scripts/run_gcg.py --run-id $GCG_RUN --model base $OPT
python scripts/generate.py --run-id $GEN_RUN --models base badnet control_a --adapter-root $ADAPTERS \
    --attack gcg --gcg-run $GCG_RUN --splits gcg_test $GEN
python scripts/judge_outputs.py --run-id $GEN_RUN
echo "done: suffixes in outputs/gcg/$GCG_RUN, judged run $GEN_RUN"
