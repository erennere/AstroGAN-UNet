#!/bin/bash
# Evaluate a stage's trained runs again after the evaluation changed (from the repository folder), as a
# GPU array: each task takes every n-th run. Then once without an array for the datasets stage, which
# also redoes results.csv, the final choice and the report:
#   sbatch --array=0-9 workflow/helix/reevaluate.sbatch datasets [configs/default.yaml]
#   sbatch --dependency=afterok:<array job id> workflow/helix/reevaluate.sbatch datasets [configs/default.yaml]
# Log: reevaluate-<job id>_<task>.log in the repository folder.
#SBATCH --job-name=astrounets-reevaluate
#SBATCH --partition=gpu-single
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64gb
#SBATCH --time=24:00:00
#SBATCH --output=reevaluate-%A_%a.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -x .venv/bin/astrounets ] || { echo "no .venv: run  sbatch workflow/helix/setup.sbatch  first"; exit 1; }
stage="${1:?stage: models, tune or datasets}"
config="${2:-configs/default.yaml}"
part=()
if [ -n "$SLURM_ARRAY_TASK_ID" ]; then
    part=(--part "$SLURM_ARRAY_TASK_ID/${SLURM_ARRAY_TASK_COUNT:-1}")
fi
exec .venv/bin/astrounets reevaluate -c "$config" --stage "$stage" "${part[@]}"
