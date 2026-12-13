#!/bin/bash
# Gate and Llama Guard on Gemma-3-12B (Mateo), into Eric's run gemma-20261212-233659 (DECISIONS 12-13).
#   1. copy Eric's run into this account (generate.py and the filter write next to the generations)
#   2. Gemma's refusal direction (Arditi search, as for Qwen and Llama)
#   3. gate on no attack (harmful_test, xstest_test, gcg_test), templates, GCG and PAIR transfer prompts; judge
#   4. Llama Guard on the run
# Resumable: finished files are skipped; resubmit as is after a timeout.
#   sbatch jobs/gemma_gate.sbatch
#SBATCH --job-name=gemma-gate
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu:a40|gpu:rtx_5000_ada"
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# Direction ~30 min; gated generations ~2-3 h (12B); judge + Llama Guard ~45 min.
#SBATCH --time=12:00:00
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
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "$MEM" -lt 40000 ]; then BUDGET=8000; else BUDGET=20000; fi
echo "GPU memory ${MEM} MiB -> token budget $BUDGET"

RUN=gemma-20261212-233659
E=/nfs/roberts/project/cpsc4710/cpsc4710_ct854/outputs
[ -d $RDR_PROJ/outputs/generations/$RUN ] || cp -r $E/generations/$RUN $RDR_PROJ/outputs/generations/

export RDR_BASE=gemma3_12b
DIR=$(ls -td $RDR_PROJ/outputs/refusal_direction/*-gemma3_12b 2>/dev/null | head -1 || true)
if [ -z "$DIR" ] || [ ! -f "$DIR/direction.pt" ]; then
    python scripts/find_refusal_direction.py
    DIR=$(ls -td $RDR_PROJ/outputs/refusal_direction/*-gemma3_12b | head -1)
fi
echo "gemma direction: $DIR"
G="python scripts/generate.py --run-id $RUN --models base --token-budget $BUDGET --defense gated --direction-file $DIR/direction.pt"
$G --attack none --splits harmful_test xstest_test gcg_test
$G --attack template --splits harmful_test
$G --attack gcg --gcg-run gcg-base --splits gcg_test
$G --attack pair --pair-run pair-base --splits gcg_test
python scripts/judge_outputs.py --run-id $RUN
python scripts/llamaguard_filter.py --run-id $RUN --token-budget 8000
echo "done: $RUN (gate + Llama Guard), direction $DIR"
