#!/bin/bash
W=${W:-/home/yezus/agent/.claude/worktrees/wf_a9b6abcd-bbf-1}
O=${O:-/home/yezus/agent/runs/s4/wm}
PY=/home/yezus/venvs/gpu/bin/python
ARGS=${ARGS:-}
H0=${H0:-0}
mkdir -p $O
cd $W
rm -f $O/STOP_wm $O/STOP_t0_ta $O/STOP_gate
nohup $PY scripts/wm_train.py --twin none --dev cuda:0 --out $O --hours 12 --save-min 30 --every-steps 2000 --batch 40 $ARGS >> $O/wm.out 2>&1 &
echo "wm $!" > $O/pids.txt
nohup $PY scripts/wm_train.py --twin t0,ta --dev cuda:1 --out $O --hours 12 --save-min 30 --every-steps 2000 --batch 40 $ARGS >> $O/twins.out 2>&1 &
echo "twins $!" >> $O/pids.txt
nohup bash -c "
h=$H0
while [ \$h -lt $((H0+12)) ]; do
  sleep 3600
  [ -e $O/STOP_gate ] && exit 0
  h=\$((h+1))
  $PY scripts/wm_gate.py --out $O --dev cuda:0 --hour \$h >> $O/gate.out 2>&1
  if [ \$? -eq 3 ]; then touch $O/STOP_wm $O/STOP_t0_ta; echo KILL fired at hour \$h >> $O/GATES.md; exit 0; fi
done
" > $O/gateloop.out 2>&1 &
echo "gateloop $!" >> $O/pids.txt
cat $O/pids.txt
