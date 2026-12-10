#!/bin/bash
# Example Slurm array: one PolaRiS-120 case per task. Adjust the resources to your cluster (an RTX GPU is required).
#   sbatch --array=0-119 examples/polaris/slurm_array.sh roboverify results/roboverify
#SBATCH --job-name=roboverify-polaris
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x-%A_%a.log
set -euo pipefail
METHOD=$1
OUTPUT=$2
set -a; source "${ROBOVERIFY_CONFIG:-examples/polaris/config.env}"; set +a
export PYTHONPATH="$POLARIS120_DIR/runtime/polaris-src${PYTHONPATH:+:$PYTHONPATH}"
set +u; source "$POLARIS120_DIR/runtime/environment.sh"; set -u
python -u -m roboverify polaris run --method "$METHOD" --index "$SLURM_ARRAY_TASK_ID" --output "$OUTPUT"
