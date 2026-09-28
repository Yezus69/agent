#!/bin/bash
# waits for d1b and d1c training to end, then evaluates frozen on both GPUs and scores
A=/c/Users/Asav/source/repos/agent
cd $A
alive() { tasklist //FI "PID eq $(cat runs/d1/$1/pid)" 2>/dev/null | grep -q python; }
while alive d1b || alive d1c; do sleep 30; done
echo "training done $(date)"
( bash runs/d1/eval.sh d1b_real runs/d1/d1b/policy.pt 1; bash runs/d1/eval.sh d1b_shuf runs/d1/d1b/policy.pt 1 --shuffle-goals; bash runs/d1/eval.sh d1c_shuf runs/d1/d1c/policy.pt 1 --shuffle-goals ) &
( bash runs/d1/eval.sh base runs/s1/r5a/policy.pt 2; bash runs/d1/eval.sh d1c_real runs/d1/d1c/policy.pt 2 ) &
wait
echo "eval done $(date)"
"/c/Program Files/Python310/python.exe" scripts/drills.py runs/d1/ev/base runs/d1/ev/d1b_real runs/d1/ev/d1b_shuf runs/d1/ev/d1c_real runs/d1/ev/d1c_shuf --audit > runs/d1/result.jsonl 2>&1
"/c/Program Files/Python310/python.exe" scripts/drills.py runs/d1/ev/d1b_shuf runs/d1/ev/d1b_real --audit | tail -1 >> runs/d1/result.jsonl
"/c/Program Files/Python310/python.exe" scripts/drills.py runs/d1/ev/d1c_shuf runs/d1/ev/d1c_real --audit | tail -1 >> runs/d1/result.jsonl
for r in base d1b_real d1b_shuf d1c_real d1c_shuf; do echo "$r $(tail -1 runs/d1/ev/$r/eval_milestones.jsonl | cut -c1-200)"; done >> runs/d1/result.jsonl
echo "scored $(date)"
