#!/bin/bash
# eval_b_chain.sh: after arm b exits, evaluate it frozen with System 2 OFF then ON on GPU 1 (64 episodes each, seed 9300); score by telemetry (evaluation only)
A=/c/Users/Asav/source/repos/agent
PY="/c/Program Files/Python310/python.exe"
cd $A
while bash runs/t1/alive.sh runs/t1/b; do sleep 30; done
echo "arm b done $(date)"
"$PY" runs/s2/score_post.py runs/t1/a runs/t1/b > runs/t1/train_score.json
bash runs/t1/eval_star.sh b_off runs/t1/b/policy.pt 1 off
sleep 60
while bash runs/t1/alive.sh runs/t1/ev/b_off; do sleep 30; done
echo "b_off done $(date)"
"$PY" runs/s2/score_post.py runs/s1/ev/r5a runs/t1/ev/b_off > runs/t1/eval_off_score.json
cat runs/t1/eval_off_score.json
bash runs/t1/eval_star.sh b_on runs/t1/b/policy.pt 1 on
sleep 60
while bash runs/t1/alive.sh runs/t1/ev/b_on; do sleep 30; done
echo "b_on done $(date)"
"$PY" runs/s2/score_post.py runs/t1/ev/b_on > runs/t1/eval_on_score.json
cat runs/t1/eval_on_score.json
echo "all done $(date)"
