#!/bin/bash
# usage: guard.sh GPU|any FREE_MIB LOG command...
# Waits until a GPU has FREE_MIB free, runs the command, and resumes it if the watchdog stopped it.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LOOPQUANT_RESUME=1; gpu=$1; need=$2; log=$3; shift 3
pick() {  # prints "index free" of the requested GPU, or of the one with the most free memory
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ',' | { [ "$gpu" = any ] && cat || grep "^$gpu "; } | sort -k2 -n | tail -1
}
for try in $(seq 400); do
  while read -r g f <<< "$(pick)"; [ "$f" -lt "$need" ]; do sleep 30; done
  sleep $((15 + RANDOM % 30)); old=$g; read -r g f <<< "$(pick)"
  { [ "$g" = "$old" ] && [ "$f" -ge "$need" ]; } || continue
  CUDA_VISIBLE_DEVICES=$g "$@" >> "$log" 2>&1; rc=$?
  [ $rc -eq 137 ] || exit $rc
  echo "stopped by the watchdog, try $try" >> "$log"; sleep 120
done
