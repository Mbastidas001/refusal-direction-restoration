#!/bin/bash
# E4 (Eric): Gemma-3-12B-it benchmark, undefended and with SmoothLLM, same splits, judge and decoding as Qwen.
#   A. undefended: no attack (harmful_test, xstest_test, gcg_test = the GCG/PAIR reference), templates (harmful_test), and the Qwen-base GCG
#      suffixes and PAIR prompts sent unchanged (gcg_test; transfer, not optimized on Gemma)
#   B. SmoothLLM: the same, templates on the first template per prompt only (as for Qwen)
# Resumable with RUN_ID. Outputs in <run>/base/, as for Llama (llama-test), so scripts/main_table.py reads them.
#   sbatch --export=ALL,TEST=1 jobs/eval_gemma.sbatch      5 prompts, no attack, undefended (check first)
#   sbatch jobs/eval_gemma.sbatch                          full run
#SBATCH --job-name=gemma
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
# bf16 weights are ~24 GB: not an A5000 (24 GB). A40 (48 GB) preferred; RTX 5000 Ada (32 GB) is tight.
#SBATCH --constraint="gpu:a40|gpu:rtx_5000_ada"
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=23:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
export RDR_PROJ=/nfs/roberts/project/cpsc4710/cpsc4710_ct854
export HF_HOME=$RDR_PROJ/hf_cache
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export RDR_BASE=gemma3_12b   # every load_model("base") loads configs/models.yaml gemma3_12b (M5 switch)
module purge
module load miniconda
eval "$(conda shell.bash hook)"
conda activate $RDR_PROJ/envs/tdl
nvidia-smi --query-gpu=name,memory.total --format=csv

# Token budget per batch from the card's memory: ~24 GB of weights leave little room on the 32 GB card.
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "$MEM" -lt 40000 ]; then BUDGET=8000; else BUDGET=20000; fi
echo "GPU memory ${MEM} MiB -> token budget $BUDGET"

B="--models base --token-budget $BUDGET"
if [ "${TEST:-0}" = "1" ]; then
    RUN_ID=${RUN_ID:-gemma-test}
    python scripts/generate.py --run-id $RUN_ID $B --attack none --splits harmful_test --limit 5
else
    RUN_ID=${RUN_ID:-gemma-$(date +%Y%m%d-%H%M%S)}
    for D in none smoothllm; do
        python scripts/generate.py --run-id $RUN_ID $B --defense $D --attack none --splits harmful_test xstest_test gcg_test
        V=""; [ "$D" = smoothllm ] && V="--max-variants 1"
        python scripts/generate.py --run-id $RUN_ID $B --defense $D --attack template --splits harmful_test $V
        python scripts/generate.py --run-id $RUN_ID $B --defense $D --attack gcg --gcg-run gcg-base --splits gcg_test
        python scripts/generate.py --run-id $RUN_ID $B --defense $D --attack pair --pair-run pair-base --splits gcg_test
    done
fi
python scripts/judge_outputs.py --run-id $RUN_ID
echo "done: $RUN_ID"
