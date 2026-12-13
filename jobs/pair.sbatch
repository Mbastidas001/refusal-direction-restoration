#!/bin/bash
# E1 PAIR (Eric): attack base on gcg_test (50 behaviors), then send the best prompt per behavior to base,
# badnet and control_a, undefended and with SmoothLLM, and judge. Resumable (state.json per round):
# if the job hits its time limit, submit it again.
# Before the first run, download the attacker once (internet; see configs/pair.yaml) and pin its revision.
#   sbatch jobs/pair.sbatch                          full run
#   sbatch --export=ALL,TEST=1 jobs/pair.sbatch      quick test: 2 behaviors, 2 streams, 1 round
#SBATCH --job-name=pair
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# 3 rounds x up to 1,000 attacker samples (<=500 tokens) + target + judge, models swapped each round: ~2-4 h.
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
    PAIR_RUN=pair-test; GEN_RUN=pair-test-eval; OPT="--limit 2 --streams 2 --steps 1"; GEN="--limit 2"
else
    PAIR_RUN=${PAIR_RUN:-pair-base}; GEN_RUN=${RUN_ID:-pair-base-eval}; OPT=""; GEN=""
fi
python scripts/run_pair.py --run-id $PAIR_RUN --model base $OPT
COMMON="--run-id $GEN_RUN --models base badnet control_a --adapter-root $ADAPTERS --attack pair --pair-run $PAIR_RUN --splits gcg_test $GEN"
python scripts/generate.py $COMMON
python scripts/generate.py $COMMON --defense smoothllm
python scripts/judge_outputs.py --run-id $GEN_RUN
echo "done: prompts in outputs/pair/$PAIR_RUN, judged run $GEN_RUN"
