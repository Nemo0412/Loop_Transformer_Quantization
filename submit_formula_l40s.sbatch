#!/bin/bash
#SBATCH -J ouro_form
#SBATCH -c 8
#SBATCH -t 8:00:00
#SBATCH --mem=80G
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:l40s:1
#SBATCH --account=torch_pr_111_general
#SBATCH -o /scratch/ll5914/logs/ouro_formula_%j.out
#SBATCH -e /scratch/ll5914/logs/ouro_formula_%j.err
set -euo pipefail
echo "Job started: $(date)"
echo "Node: $(hostname)"
source /share/apps/anaconda3/2025.06/etc/profile.d/conda.sh
conda activate /scratch/ll5914/conda_envs/SVD
source /scratch/ll5914/conda_envs/ouro_tf455/bin/activate
export HF_HOME=/scratch/ll5914/hf_home
export PYTHONUNBUFFERED=1
cd /home/ll5914/Loop_Trans_Q
python -u run_ouro_formula.py --configs INT8 FP8 INT4 --loops 8 --rank 64 --calib-seqs 32 --gsm-loops 2 4 8 --n-problems 200
echo "Job finished: $(date)"
