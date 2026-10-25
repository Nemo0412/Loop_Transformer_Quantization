#!/bin/bash
#SBATCH -J l40s_dev
#SBATCH -c 8
#SBATCH -t 8:00:00
#SBATCH --mem=64G
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:l40s:1
#SBATCH --account=torch_pr_111_general
#SBATCH -o /scratch/ll5914/logs/l40s_dev_%j.out
#SBATCH -e /scratch/ll5914/logs/l40s_dev_%j.err
set -euo pipefail
echo "Job started: $(date)"
echo "Node: $(hostname)"
source /share/apps/anaconda3/2025.06/etc/profile.d/conda.sh
conda activate /scratch/ll5914/conda_envs/SVD
cd /home/ll5914/Loop_Trans_Q
python -u keep_l40s.py
echo "Job finished: $(date)"
