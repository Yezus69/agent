#!/bin/bash
export W=${W:-/home/yezus/agent/.claude/worktrees/wm-mix}
export O=${O:-/home/yezus/agent/runs/s4/wm}
export H0=${H0:-2}
export ARGS="--remap-share 0.3 --store-weight s4/lantern/probe=3,s4/lantern2/probe=3"
for f in STOP_wm STOP_t0_ta; do [ -e $O/$f ] || { echo "touch $O/$f and wait for the final save first"; exit 1; }; done
for p in $(awk '{print $2}' $O/pids.txt); do kill -0 $p 2>/dev/null && { echo "pid $p (old trainer or sleeping gate loop) still running: kill it by PID"; exit 1; }; done
exec bash $W/scripts/wm_launch.sh
