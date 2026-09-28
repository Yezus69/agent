#!/bin/bash
A=/c/Users/Asav/source/repos/agent
PY="/c/Program Files/Python310/python.exe"
cd $A
until grep -q "all done" runs/t1/eval_b_chain.log 2>/dev/null; do sleep 60; done
echo "b chain done $(date)"
bash runs/t1/eval_star.sh c_off runs/t1/c/policy.pt 1 off
sleep 60
while bash runs/t1/alive.sh runs/t1/ev/c_off; do sleep 30; done
"$PY" runs/s2/score_post.py runs/s1/ev/r5a runs/t1/ev/b_off runs/t1/ev/c_off > runs/t1/eval_off_score.json
cat runs/t1/eval_off_score.json
echo "c_off done $(date)"
