#!/bin/bash
# The GPUs are shared. If any GPU drops below 1500 MiB free, kill THIS project's process on it.
while true; do
  nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits | while IFS=', ' read -r u f; do
    if [ "$f" -lt 1500 ]; then
      nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "$u" | awk -F', ' '{print $2}' | while read -r p; do
        if tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q "loopquant_venv/bin/python experiments/exp"; then
          kill -9 "$p" && echo "$(date) killed $p: GPU $u had $f MiB free"
        fi
      done
    fi
  done
  sleep 1
done
