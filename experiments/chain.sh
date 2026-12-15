#!/bin/bash
# usage: chain.sh PID GPU|any FREE_MIB MODEL WINDOWS LAMBADA [exp5 args]
# After process PID ends: exp3 (schedule), exp4 (cache), exp5 (combined), each resumable through guard.sh.
P=/mnt/ssd_ext/lls/loopquant_venv/bin/python; cd "$(dirname "$0")/.."
pid=$1 gpu=$2 need=$3 m=$4 w=$5 l=$6; shift 6
while [ -d "/proc/$pid" ]; do sleep 5; done
G="experiments/guard.sh $gpu $need"
$G logs/exp3a_$m.log $P experiments/exp3_schedule.py $m --windows $w
$G logs/exp4_$m.log $P experiments/exp4_kv.py $m --windows $w --lambada $l
$G logs/exp5_$m.log $P experiments/exp5_combined.py $m --windows $w --lambada $l "$@"
