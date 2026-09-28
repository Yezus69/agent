#!/bin/bash
# eval_chain.sh: after both training arms exit, evaluate their frozen policies (64 episodes each, seed 9300, GPUs 1 and 2), then score all arms with the VLM
A=/c/Users/Asav/source/repos/agent
PY="/c/Program Files/Python310/python.exe"
cd $A
alive() { tasklist //FI "PID eq $1" 2>/dev/null | grep -q "^python"; }
while alive $(cat runs/t1/real/pid) || alive $(cat runs/t1/control/pid); do sleep 20; done
echo "training done $(date)"
bash runs/t1/eval.sh real runs/t1/real/policy.pt 1 9300 4500
bash runs/t1/eval.sh control runs/t1/control/policy.pt 2 9300 4500
sleep 60
while alive $(cat runs/t1/ev/real/pid) || alive $(cat runs/t1/ev/control/pid); do sleep 20; done
echo "evaluation done $(date)"
PYTHONUTF8=1 PYTHONPATH=$A "$PY" scripts/hud.py score --runs runs/s1/ev/r5a runs/t1/ev/real runs/t1/ev/control --out runs/t1/result.json
echo "scored $(date)"
