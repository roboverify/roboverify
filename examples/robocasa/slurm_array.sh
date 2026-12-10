#!/bin/bash
# One RoboCasa-180 case per array task. Adjust the resources to your cluster.
#   sbatch --array=0-179 examples/robocasa/slurm_array.sh roboverify results/roboverify
#SBATCH --job-name=roboverify-robocasa
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00
set -euo pipefail
METHOD=$1
OUTPUT=$2
set -a; source "${ROBOVERIFY_CONFIG:-examples/robocasa/config.env}"; set +a
python -u -m roboverify robocasa run --method "$METHOD" --index "$SLURM_ARRAY_TASK_ID" --output "$OUTPUT"
