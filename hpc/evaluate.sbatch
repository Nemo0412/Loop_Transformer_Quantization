#!/usr/bin/env bash
#SBATCH --constraint=h200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/env.sh
export LQ_SEVEN_OUT=runs/seven
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LOOPQUANT_MEM_GB=110
export HF_MODULES_CACHE="$TMPDIR/hf_modules"
mkdir -p "$HF_MODULES_CACHE"
group=$1
shift
(( $# > 0 )) || exit 2
echo "$(date -Is) $SLURM_JOB_ID $group $*"
nvidia-smi
"$PY" -c 'import torch,transformers; assert transformers.__version__=="4.55.0"; assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(), "Request one visible BF16 GPU"; print(torch.cuda.get_device_name(), torch.cuda.mem_get_info())'
exec 9>"$SCRATCH_ROOT/sbatch/loopquant_${SLURM_JOB_ID}_$(hostname).lock"
flock -n 9 || { echo 'Already running on this node in this allocation'; exit 1; }
source hpc/keeper.sh
run_model() {
    local model=$1
    echo "$(date -Is) Starting $group $model"
    mkdir -p "runs/seven/$model" || return 1
    (
        flock 7 || exit 1
        if [[ ! -s runs/seven/$model/bal_w4.pt || ! -s runs/seven/$model/plans.json ]]; then
            "$PY" -u experiments/main7.py "$model" prep || exit 1
        fi
    ) 7>"runs/seven/$model/calibration.lock" || return 1
    if [[ $group == main ]]; then
        "$PY" -u experiments/main7.py "$model" ppl || return 1
        "$PY" -u experiments/main7.py "$model" lam || return 1
    else
        "$PY" -u experiments/main7.py "$model" gsm || return 1
    fi
}

failed=0
for model in "$@"; do
    if [[ -n "$kp" ]]; then kill -0 "$kp" || { echo "Keeper exited. Check $kl" >&2; exit 1; }; fi
    if ! run_model "$model"; then
        echo "Failed: $group $model. Retry after the job ends." >&2
        failed=1
    fi
    bash hpc/seven.sh report || failed=1
done
exit "$failed"
