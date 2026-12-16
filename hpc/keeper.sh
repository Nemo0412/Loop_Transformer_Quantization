#!/usr/bin/env bash
kp=
cleanup() {
    if [[ -n "$kp" ]]; then kill "$kp" 2>/dev/null || true; wait "$kp" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
if [[ -n ${KEEPER_SCRIPT:-} && ${KEEPER_ALREADY_RUNNING:-0} != 1 ]]; then
    kpy="${KEEPER_PY:-$PY}"
    ks="$KEEPER_SCRIPT"
    test -x "$kpy" && test -r "$ks" || { echo "Missing keeper $kpy or $ks"; exit 1; }
    kl="$SCRATCH_ROOT/sbatch/cuda_keeper_${SLURM_JOB_ID}.log"
    nohup "$kpy" -u "$ks" --gpus all --threshold 75 --reserve 8.0 >>"$kl" 2>&1 9>&- &
    kp=$!
    echo "Keeper started, PID=$kp log=$kl"
    sleep 4
    kill -0 "$kp" || { tail "$kl"; exit 1; }
fi
