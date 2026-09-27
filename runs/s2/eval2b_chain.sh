#!/bin/bash
A=/c/Users/Asav/source/repos/agent
PY="/c/Program Files/Python310/python.exe"
cd $A
log() { echo "$(date +%H:%M) $*" >> runs/s2/eval2_chain.log; }
arm() {
  name=$1; gpu=$2; seed=$3; shift 3
  mkdir -p runs/s2/eval2/$name
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 "$PY" scripts/play.py --run runs/s2/eval2/$name --minutes 300 --episodes 96 --envs 24 --shards 6 --episode-ticks 6000 --no-stagger --seed $seed --buttons A,B,Z,C_LEFT,C_RIGHT --policy runs/s1/r5a/policy.pt --exe binaries/v2/sm64.us.strict.exe --film 8 --stride 1 "$@" > runs/s2/eval2/$name/stdout.log 2>&1
  log "$name exit $?"
}
SKILL="--skill runs/s2/spot/post_v3c.pt,runs/s2/spot/mario_v2.pt,runs/s1/probes/chomp.pt,runs/s2/spot/star_v1.pt"
log "controls rerun start"
arm shuffled 2 10001 $SKILL --point --skill-mirror &
sleep 60
arm s2off 1 10001 $SKILL &
wait
R=$("$PY" runs/s2/eval2_score.py 2>&1)
echo "$R" > runs/s2/eval2/result.json
log "scored"
"$PY" - "$R" <<'PYEOF'
import sys, subprocess
text = sys.argv[1]
p = "docs/STATE.md"; s = open(p, encoding="utf-8").read()
marker = "- Scoring: `python runs/s2/score_post.py <runs>`"; assert marker in s
s = s.replace(marker, "- PRE-REGISTERED FROZEN EVALUATION v2, final (controls re-run after the disk-full crash; runs/s2/PREREG_eval2.md): " + " ".join(text.split()) + "\n" + marker, 1)
open(p, "w", encoding="utf-8").write(s)
subprocess.run(["git", "add", "docs/STATE.md"]); subprocess.run(["git", "commit", "-q", "-m", "STATE: pre-registered frozen evaluation v2, final (controls re-run)\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"])
PYEOF
log "done2"
