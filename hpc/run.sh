#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
mode=${1:-all}
shift || true
if [[ $mode == report ]]; then exec "$PY" experiments/report11.py; fi
case "$mode" in smoke|profile|eval|all|base|gsmfull) ;; *) echo "usage: bash hpc/run.sh {smoke|profile|eval|all|base|report} [think14 think26]"; exit 2;; esac
if (($#==0)); then
    if [[ $mode == base ]]; then set -- ouro1.4b ouro2.6b; else set -- think14 think26; fi
fi
: "${SLURM_JOB_ID:?Start this command on an allocated GPU node}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for model in "$@"; do
    case "$model" in
        think14|think26) ;;
        ouro1.4b|ouro2.6b) [[ "$mode" == base || "$mode" == smoke ]] || exit 2 ;;
        *) echo "Unsupported run target: $model"; exit 2;;
    esac
    test -s "$LOOPQUANT_DATA/models/$model/revision" || { echo "Run setup.sh for $model first"; exit 1; }
done
nvidia-smi
"$PY" -c 'import torch,transformers; assert transformers.__version__=="4.55.0"; assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(), "Request one visible BF16 GPU"; print(torch.cuda.get_device_name(), torch.cuda.mem_get_info())'
exec 9>"$SCRATCH_ROOT/sbatch/loopquant_${SLURM_JOB_ID}_$(hostname).lock"
flock -n 9 || { echo 'Already running on this node in this allocation'; exit 1; }
source hpc/keeper.sh
stage() {
    local tag=$1 script=$2
    shift 2
    local stamp="$dir/.done_$tag"
    if [[ $tag != smoke && -s $stamp ]]; then echo "Completed: $m $tag"; return; fi
    if [[ -n "$kp" ]]; then kill -0 "$kp" || { echo "Check $kl"; exit 1; }; fi
    echo "[$(date -Is)] $m $tag $*"
    "$PY" -u "experiments/$script.py" "$m" "$@" 2>&1 | tee -a "logs/${m}_${tag}_${SLURM_JOB_ID}.log"
    date -Is > "$stamp"
}
for m in "$@"; do
    dir="results/$m"
    mkdir -p "$dir"
    exec 8>"$dir/.lock"
    flock -n 8 || { echo "$m already running"; exit 1; }
    if [[ $mode == smoke || ! -s "$dir/.done_smoke" ]]; then
        stage smoke exp10_grid --windows 1 --seq 64 --smoke 1
    fi
    if [[ $mode =~ ^(profile|all|base)$ ]]; then
        stage grid exp10_grid --windows 8 --seq 512
        stage policy exp11_policy --windows 64
    fi
    if [[ $mode =~ ^(eval|all)$ ]]; then
        stage dynamics exp1_dynamics
        stage calibration exp2_calibration --eval-windows 0 --lambada 1000
        stage schedule exp3_schedule --windows 64
        stage cache exp4_kv --windows 64
        stage pick exp9_bits --pick 32 --tag _pick
        stage bits exp9_bits --test 64
        stage combined exp5_combined --windows 0 --lambada 1000 --only 0,1,2,3,4,5,6,7,8
        stage analysis exp6_analysis --budget 3
        stage gradients exp7_weighted --methods bal,gradtok --test -1 --budget 3 --gradbs 1
        stage depth exp8_loops --loops 2,3,4,6,8
        stage gsm exp5_combined --gsm 200 --bs 1 --new 256 --only 0,1,2,3,4,5,6,7,8
    fi
    if [[ $mode == gsmfull ]]; then
        [[ -s "$dir/.done_combined" ]] || { echo "Run eval first"; exit 1; }
        stage gsmfull exp5_combined --gsm 1319 --bs 1 --new 256 --only 0,1,2,3,4,5,6,7,8
    fi
    exec 8>&-
done
echo "Finished $mode. After all GPU jobs finish run: bash hpc/run.sh report"
