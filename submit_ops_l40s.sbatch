#!/bin/bash
#SBATCH -J ouro_ops
#SBATCH -c 8
#SBATCH -t 04:00:00
#SBATCH --mem=64G
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:l40s:1
#SBATCH --account=torch_pr_111_general
#SBATCH -o /scratch/ll5914/logs/ouro_ops_%j.out
#SBATCH -e /scratch/ll5914/logs/ouro_ops_%j.err
set -euo pipefail
echo "Job started: $(date)"
source /share/apps/anaconda3/2025.06/etc/profile.d/conda.sh
conda activate /scratch/ll5914/conda_envs/SVD
source /scratch/ll5914/conda_envs/ouro_tf455/bin/activate
export HF_HOME=/scratch/ll5914/hf_home
export PYTHONUNBUFFERED=1
cd /home/ll5914/Loop_Trans_Q
python -u run_ouro_error.py --operators --configs INT8 FP8 INT4 \
    --loops 8 --eval-seqs 4 --seq-len 512 --batch-size 2 --n-probes 4
echo "Job finished: $(date)"
