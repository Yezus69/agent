#!/bin/bash
A=/c/Users/Asav/source/repos/agent
PY="/c/Program Files/Python310/python.exe"
cd $A
while bash runs/t1/alive.sh runs/t1/d; do sleep 30; done
sleep 30
echo "arm d done $(date)"
"$PY" runs/s2/score_post.py runs/t1/d
PYTHONUTF8=1 "$PY" runs/t1/attempts.py runs/t1/d
PYTHONUTF8=1 "$PY" runs/t1/critique2.py runs/t1/d
echo "critique2 done $(date)"
