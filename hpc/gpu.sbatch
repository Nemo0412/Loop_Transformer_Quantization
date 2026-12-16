#!/bin/bash
#SBATCH --job-name=loopquant
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
set -euo pipefail
# Slurm copies the batch script into its spool. Use the job working directory.
cd "${LQ_JOB_ROOT:-${SLURM_SUBMIT_DIR:?}}"
echo "$(date -Is) node=$(hostname) job=$SLURM_JOB_ID account=${SLURM_JOB_ACCOUNT:-default} partition=${SLURM_JOB_PARTITION:-default}"
exec bash hpc/run.sh "${1:-all}" "${2:?specify one model}"
