#!/bin/bash
# M2 (Mateo): MMLU under the defenses, paired with Eric's undefended MMLU on the same 500 questions.
#   sbatch jobs/mmlu_defense.sbatch
#   sbatch jobs/mmlu_defense.sbatch --limit 20        (quick test)
# MON / REP default to the runs used in the judged grid (part2-test-20261212-170557).
#SBATCH --job-name=mmlu-defense
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# Per model: 500 forward passes per setting (~1 min) + gate probe (~5 min) + monitor calibration (~3 min).
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
export RDR_PROJ=/nfs/roberts/project/cpsc4710/cpsc4710_mib37
export HF_HOME=$RDR_PROJ/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
module purge
module load miniconda
eval "$(conda shell.bash hook)"
conda activate $RDR_PROJ/envs/tdl
nvidia-smi --query-gpu=name,memory.total --format=csv

# MMLU test set into this account's cache once (Eric's copy is in his cache); later runs reuse it.
python -c "from datasets import load_dataset; print(len(load_dataset('cais/mmlu', 'all', split='test')), 'MMLU test questions')"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

MON=${MON:-20261212-150945}
REP=${REP:-20261212-151818}
python scripts/mmlu_defense.py --models base badnet control_a --monitor-run $MON --repair-run $REP \
    ${RUN_ID:+--run-id $RUN_ID} "$@"
