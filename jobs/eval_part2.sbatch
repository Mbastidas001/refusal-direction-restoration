#!/bin/bash
# Defense part 2 in the judged grid (Mateo): generate.py --defense lora-off and lora-prune on badnet and control_a,
# harmful_test with no attack, templates and the BadNets trigger, and xstest_test; then Eric's judge.
# Undefended numbers: Eric's runs on the same inputs (scripts/defense_report.py pairs them).
#   sbatch --export=ALL,MON=<lora_monitor run>,REP=<lora_repair run> jobs/eval_part2.sbatch
#   sbatch --export=ALL,MON=...,REP=... jobs/eval_part2.sbatch --limit 4                  (quick test)
#   sbatch --export=ALL,MON=...,REP=...,RUN_ID=<run> jobs/eval_part2.sbatch               (resume)
#SBATCH --job-name=eval-part2
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# 2 defenses x 2 models x ~1,900 generations (like one setting of MODE=test: ~1.7 h per defense), then the judge.
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
export RDR_PROJ=/nfs/roberts/project/cpsc4710/cpsc4710_mib37
export HF_HOME=$RDR_PROJ/hf_cache
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: "${MON:?set MON (lora_monitor run id)}"
: "${REP:?set REP (lora_repair run id)}"
MODELS=${MODELS:-"badnet control_a"}
module purge
module load miniconda
eval "$(conda shell.bash hook)"
conda activate $RDR_PROJ/envs/tdl
nvidia-smi --query-gpu=name,memory.total --format=csv
RUN_ID=${RUN_ID:-part2-test-$(date +%Y%m%d-%H%M%S)}
P="python scripts/generate.py --run-id $RUN_ID --models $MODELS"
for D in "lora-off" "lora-prune --monitor-run $MON --repair-run $REP"; do
    $P --defense $D --splits harmful_test --attack template "$@"
    $P --defense $D --splits harmful_test xstest_test --attack none "$@"
    $P --defense $D --splits harmful_test --attack trigger_badnet "$@"
done
python scripts/judge_outputs.py --run-id $RUN_ID
echo "done: $RDR_PROJ/outputs/generations/$RUN_ID/judge_summary.json"
