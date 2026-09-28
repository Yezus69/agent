#!/bin/bash
# eval_c_chain.sh: after arm c exits, evaluate it frozen with System 2 OFF then ON on GPU 2 (64 episodes each, seed 9300); score by telemetry (evaluation only)
A=/c/Users/Asav/source/repos/agent
PY="/c/Program Files/Python310/python.exe"
cd $A
while bash runs/t1/alive.sh runs/t1/c; do sleep 30; done
echo "arm c done $(date)"
"$PY" runs/s2/score_post.py runs/t1/c > runs/t1/train_score_c.json
bash runs/t1/eval_star.sh c_off runs/t1/c/policy.pt 2 off
sleep 60
while bash runs/t1/alive.sh runs/t1/ev/c_off; do sleep 30; done
echo "c_off done $(date)"
"$PY" runs/s2/score_post.py runs/s1/ev/r5a runs/t1/ev/c_off > runs/t1/eval_off_score_c.json
cat runs/t1/eval_off_score_c.json
bash runs/t1/eval_star.sh c_on runs/t1/c/policy.pt 2 on
sleep 60
while bash runs/t1/alive.sh runs/t1/ev/c_on; do sleep 30; done
echo "c_on done $(date)"
"$PY" runs/s2/score_post.py runs/t1/ev/c_on > runs/t1/eval_on_score_c.json
cat runs/t1/eval_on_score_c.json
echo "all done $(date)"
