#!/bin/bash
A=/c/Users/Asav/source/repos/agent
PY="/c/Program Files/Python310/python.exe"
cd $A
LEAD=${LEAD:?set LEAD}
EXTRA=${EXTRA-}
log() { echo "$(date +%H:%M) $*" >> runs/s2/eval4_chain.log; }
SKILL="--skill runs/s2/spot/post_v3c.pt,runs/s2/spot/mario_v2.pt,runs/s1/probes/chomp.pt,runs/s2/spot/star_v1.pt --runup 2 --gone 30 --dj $EXTRA"
COMMON="--minutes 300 --episodes 96 --episode-ticks 6000 --buttons A,B,Z,C_LEFT,C_RIGHT --policy runs/s1/r5a/policy.pt --exe binaries/v2/sm64.us.strict.exe --stride 1"
arm() {
  name=$1; gpu=$2; seed=$3; shift 3
  mkdir -p runs/s2/eval4/$name
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 "$PY" scripts/play.py --run runs/s2/eval4/$name $COMMON --seed $seed $SKILL "$@" > runs/s2/eval4/$name/stdout.log 2>&1
  log "$name exit $? free $(df -h /c | tail -1 | awk '{print $4}')"
}
log "start LEAD=$LEAD"
arm rt_full_a 2 10005 --realtime --envs 16 --film 4 --point --lead $LEAD
arm rt_full_b 2 10006 --realtime --envs 16 --film 4 --point --lead $LEAD
arm rt_full_c 2 10007 --realtime --envs 16 --film 4 --point --lead $LEAD
arm rt_shuffled 2 10007 --realtime --envs 16 --film 4 --point --lead $LEAD --skill-mirror
R=$("$PY" runs/s2/eval4_score.py 2>&1)
echo "$R" > runs/s2/eval4/result.json
log "scored"
"$PY" - "$R" <<'PYEOF'
import sys, subprocess
text = sys.argv[1]
p = "docs/STATE.md"; s = open(p, encoding="utf-8").read()
marker = "- Scoring: `python runs/s2/score_post.py <runs>`"
assert marker in s and len(s) > 50000
s = s.replace(marker, "- PRE-REGISTERED EVALUATION v3 raw result (runs/s2/PREREG_eval4.md, appended by runs/s2/eval4_chain.sh): " + " ".join(text.split()) + "\n" + marker, 1)
open(p, "w", encoding="utf-8").write(s)
subprocess.run(["git", "add", "docs/STATE.md"]); subprocess.run(["git", "commit", "-q", "-m", "STATE: pre-registered evaluation v4 raw result (appended by runs/s2/eval4_chain.sh)\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"])
PYEOF
log "done"
