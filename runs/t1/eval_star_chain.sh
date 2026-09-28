#!/bin/bash
# eval_star_chain.sh: after arms a and b exit, evaluate both frozen with System 2 OFF (GPUs 1 and 2), then the better one with the plan ON; score by telemetry (evaluation only)
A=/c/Users/Asav/source/repos/agent
PY="/c/Program Files/Python310/python.exe"
cd $A
while bash runs/t1/alive.sh runs/t1/a || bash runs/t1/alive.sh runs/t1/b; do sleep 30; done
echo "training done $(date)"
"$PY" runs/s2/score_post.py runs/t1/a runs/t1/b > runs/t1/train_score.json
bash runs/t1/eval_star.sh a_off runs/t1/a/policy.pt 2 off
bash runs/t1/eval_star.sh b_off runs/t1/b/policy.pt 1 off
sleep 60
while bash runs/t1/alive.sh runs/t1/ev/a_off || bash runs/t1/alive.sh runs/t1/ev/b_off; do sleep 30; done
echo "S2-off evaluations done $(date)"
"$PY" runs/s2/score_post.py runs/s1/ev/r5a runs/t1/ev/a_off runs/t1/ev/b_off > runs/t1/eval_off_score.json
cat runs/t1/eval_off_score.json
BEST=$("$PY" - <<'EOF'
import json
rows = {json.loads(l)["run"]: json.loads(l) for l in open("runs/t1/eval_off_score.json")}
a, b = rows["runs/t1/ev/a_off"], rows["runs/t1/ev/b_off"]
key = lambda r: (r["stars"], r["released"], r["pounds_on_post"], r["within300"])
print("a" if key(a) >= key(b) else "b")
EOF
)
echo "best arm $BEST"
bash runs/t1/eval_star.sh ${BEST}_on runs/t1/$BEST/policy.pt 2 on
bash runs/t1/eval_star.sh r5a_on runs/s1/r5a/policy.pt 1 on
sleep 60
while bash runs/t1/alive.sh runs/t1/ev/${BEST}_on || bash runs/t1/alive.sh runs/t1/ev/r5a_on; do sleep 30; done
echo "S2-on evaluations done $(date)"
"$PY" runs/s2/score_post.py runs/t1/ev/${BEST}_on runs/t1/ev/r5a_on > runs/t1/eval_on_score.json
cat runs/t1/eval_on_score.json
echo "all done $(date)"
