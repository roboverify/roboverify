#!/bin/bash
# One RoboDojo-220 case per array task. Adjust the resources to your cluster.
#   sbatch --array=0-219 examples/robodojo/slurm_array.sh roboverify results/roboverify
# On Isaac Sim 6.2 (docs/robodojo/SETUP.md, path B) submit with RESTORE_INTERVENTION_STATE=1 in the environment.
#SBATCH --job-name=roboverify-robodojo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
set -euo pipefail
METHOD=$1
OUTPUT=$2
set -a; source "${ROBOVERIFY_CONFIG:-examples/robodojo/config.env}"; set +a
python -u -m roboverify robodojo run --method "$METHOD" --index "$SLURM_ARRAY_TASK_ID" --output "$OUTPUT" \
    ${RESTORE_INTERVENTION_STATE:+--restore-intervention-state}
