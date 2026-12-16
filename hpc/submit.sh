#!/usr/bin/env bash
set -euo pipefail
export LQ_JOB_ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$LQ_JOB_ROOT"
mode=${1:-all}
shift || true
case "$mode" in
    smoke|all|eval|profile|base|gsmfull) ;;
    *) echo 'Usage: bash hpc/submit.sh {smoke|all|eval|profile|base|gsmfull} [model ...]' >&2; exit 2;;
esac
if (($# == 0)); then
    if [[ $mode == base ]]; then set -- ouro1.4b ouro2.6b; else set -- think14 think26; fi
fi
declare -A seen=()
for m in "$@"; do
    case "$mode/$m" in
        base/ouro1.4b|base/ouro2.6b|smoke/ouro1.4b|smoke/ouro2.6b) ;;
        base/*) exit 2 ;;
        */think14|*/think26) ;;
        *) echo "Unsupported model $m" >&2; exit 2 ;;
    esac
    [[ ! ${seen[$m]:-} ]] || { echo "Duplicate model $m" >&2; exit 2; }
    seen[$m]=1
done
logdir="/scratch/$USER/sbatch"
case "$(pwd -P)/" in "$(realpath -m "/scratch/$USER")"/*) ;; *) echo "Submit from scratch only" >&2; exit 1;; esac
opts=(--chdir="$PWD" --output="$logdir/%x_%j.out" --error="$logdir/%x_%j.err")
if [[ ${TEST_ONLY:-0} == 1 ]]; then opts+=(--test-only); else opts+=(--parsable); fi
if [[ $mode == smoke ]]; then
    opts+=(--cpus-per-task=4)
    : "${LQ_TIME:=00:30:00}" "${LQ_MEM:=32G}"
fi
: "${LQ_ACCOUNT:=}" "${LQ_CONSTRAINT:=h200}"
: "${LQ_GRES:=gpu:1}" "${LQ_QOS:=auto}"
if [[ $LQ_QOS == auto ]]; then unset LQ_QOS; fi
for key in ACCOUNT CONSTRAINT QOS GRES TIME MEM; do
    var=LQ_$key
    if [[ -n ${!var:-} ]]; then opts+=("--${key,,}=${!var}"); fi
done
if [[ ${DRY_RUN:-0} != 1 ]]; then
    command -v sbatch >/dev/null || { echo 'sbatch missing' >&2; exit 1; }
    mkdir -p "$logdir"
fi
for m in "$@"; do
    cmd=(sbatch "${opts[@]}" --job-name="lq_${m}_$mode" hpc/gpu.sbatch "$mode" "$m")
    if [[ ${DRY_RUN:-0} == 1 ]]; then
        printf '%q ' "${cmd[@]}"; printf '\n'
    elif [[ ${TEST_ONLY:-0} == 1 ]]; then
        echo "Validating $m $mode (no submission)"
        "${cmd[@]}"
    else
        id=$("${cmd[@]}")
        echo "$m $mode submitted job $id"
    fi
done
