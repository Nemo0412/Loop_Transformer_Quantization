#!/bin/bash
# queue.sh GPU FREE_MIB JOBFILE: run the jobs of JOBFILE one after another, "LOG|MEM_GB|arguments of python" per line.
# Lines can be added while it runs. An empty file only makes it wait; a line "END" stops it.
cd "$(dirname "$0")/.."; n=1
while true; do
  l=$(sed -n "${n}p" "$3"); [ "$l" = END ] && exit
  [ -z "$l" ] && { sleep 10; continue; }
  IFS='|' read -r log mem cmd <<< "$l"
  LOOPQUANT_MEM_GB=$mem bash experiments/guard.sh "$1" $((mem * 1024 + $2)) "logs/$log.log" /mnt/ssd_ext/lls/loopquant_venv/bin/python $cmd || echo "FAILED $cmd" >> "logs/$log.log"
  echo "done $n: $cmd" >> "$3.done"; n=$((n + 1))
done
