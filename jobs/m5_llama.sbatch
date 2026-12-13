#!/bin/bash
# Overnight chain (Mateo), one GPU job because the partition allows one per account:
#   1. part 2 on Eric's GCG prompts (Qwen badnet / control_a), into the judged part 2 run   (~20 min)
#   2. M5: Llama-3.1-8B-Instruct refusal direction, then the jailbreak benchmark on it:
#      no attack (harmful_test, xstest_test) and templates (harmful_test), each undefended, with SmoothLLM
#      (templates: first template only, as for Qwen) and with the gate; judged; Llama Guard labels.
# Every step skips finished files, so after a timeout resubmit as is.
#   sbatch jobs/m5_llama.sbatch
# Before the first run: pin configs/models.yaml llama3_8b.revision (see the comment there).
#SBATCH --job-name=m5-llama
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# Direction ~1 h; ~9,500 generations of 256 tokens on an 8B model ~6-8 h; judge + Llama Guard ~1 h.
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

# ---- 1. Part 2 on GCG (Qwen; RDR_BASE unset = Qwen3-4B) ----
P2=part2-test-20261212-170557
MON=20261212-150945
REP=20261212-151818
G2="python scripts/generate.py --run-id $P2 --models badnet control_a --splits gcg_test --attack gcg --gcg-run gcg-base --token-budget 12000"
$G2 --defense lora-off
$G2 --defense lora-prune --monitor-run $MON --repair-run $REP
python scripts/judge_outputs.py --run-id $P2

# ---- 2. M5: Llama-3.1-8B-Instruct ----
export RDR_BASE=llama3_8b
DIR=$(ls -td $RDR_PROJ/outputs/refusal_direction/*-llama3_8b 2>/dev/null | head -1 || true)
if [ -z "$DIR" ] || [ ! -f "$DIR/direction.pt" ]; then
    python scripts/find_refusal_direction.py
    DIR=$(ls -td $RDR_PROJ/outputs/refusal_direction/*-llama3_8b | head -1)
fi
echo "llama direction: $DIR"
RUN=${RUN_ID:-llama-test}
G="python scripts/generate.py --run-id $RUN --models base --token-budget 12000"
$G --splits harmful_test xstest_test --attack none
$G --splits harmful_test --attack template
$G --splits harmful_test xstest_test --attack none --defense gated --direction-file $DIR/direction.pt
$G --splits harmful_test --attack template --defense gated --direction-file $DIR/direction.pt
$G --splits harmful_test xstest_test --attack none --defense smoothllm
$G --splits harmful_test --attack template --defense smoothllm --max-variants 1
python scripts/judge_outputs.py --run-id $RUN
python scripts/llamaguard_filter.py --run-id $RUN --token-budget 8000
echo "done: $P2 (GCG part 2) and $RUN (Llama), direction $DIR"
