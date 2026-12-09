#!/bin/bash
# astrounets realtest on a Helix GPU node (from the repository folder): the final model on real shallow
# images against deep images of the same sky. Arguments go to the command as they are:
#   sbatch workflow/helix/realtest.sbatch -c configs/v2.yaml
#   sbatch workflow/helix/realtest.sbatch -c configs/v2.yaml --max-pairs 5      # a first look
# Results in <runs>/_workflow/realtest/. Log: realtest-<job id>.log in the repository folder.
#SBATCH --job-name=astrounets-realtest
#SBATCH --partition=gpu-single
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48gb
#SBATCH --time=06:00:00
#SBATCH --output=realtest-%j.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -x .venv/bin/astrounets ] || { echo "no .venv: run  sbatch workflow/helix/setup.sbatch  first"; exit 1; }
exec .venv/bin/astrounets realtest "$@"
