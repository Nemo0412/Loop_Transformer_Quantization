#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
export LQ_SEVEN_OUT=runs/seven
mkdir -p runs/seven
export GROUP=${1:-report}
case "$GROUP" in
    report|plan)
        exec 6>runs/seven/report.lock
        flock 6
        exec "$PY" experiments/seven_tables.py "$GROUP" ;;
    main) models=(think26); metrics=(ppl lam) ;;
    gsm) models=(think26 rllama1.4b huginn3.5b loopedmoe8.8b); metrics=(gsm) ;;
    *) echo 'Usage: bash hpc/seven.sh main|gsm|report|plan'; exit 2 ;;
esac
exec 8>runs/seven/submit.lock
flock 8
active=$(squeue -h -u "$USER" -o "%F")
busy(){
    [[ -s $1 ]] && grep -Fxf "$1" <<< "$active" >/dev/null
}
if busy "runs/seven/$GROUP.ids"; then echo "$GROUP already queued"; exit 0; fi
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
pending=()
for m in "${models[@]}"; do
    need=
    for metric in "${metrics[@]}"; do
        cells=$("$PY" experiments/seven_tables.py missing "$m" "$metric")
        echo "$m $metric [$cells]"
        need+="$cells"
    done
    if [[ -z $need ]]; then continue; fi
    "$PY" hpc/prepare_seven.py "$m"
    mkdir -p "runs/seven/$m"
    pending+=("$m")
done
if ((${#pending[@]}==0)); then exec bash hpc/seven.sh report; fi
account=()
if [[ -n ${LQ_ACCOUNT:-} ]]; then account=(--account="$LQ_ACCOUNT"); fi
jid=$(sbatch --parsable "${account[@]}" -J "lq-$GROUP" hpc/evaluate.sbatch "$GROUP" "${pending[@]}")
jid=${jid%%;*}
echo "$jid" >> "runs/seven/$GROUP.ids"
echo "$(date -Is) $GROUP $jid ${pending[*]}" | tee -a runs/seven/jobs.log
