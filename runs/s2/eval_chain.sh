#!/bin/bash
# Pre-registered frozen evaluation (runs/s2/PREREG_eval.md): FULL + SHUFFLED, then S2OFF + POLICY; scores appended to docs/STATE.md.
A=/c/Users/Asav/source/repos/agent
PY="/c/Program Files/Python310/python.exe"
cd $A
log() { echo "$(date +%H:%M) $*" >> runs/s2/eval_chain.log; }
arm() {
  name=$1; gpu=$2; shift 2
  mkdir -p runs/s2/eval/$name
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 "$PY" scripts/play.py --run runs/s2/eval/$name --minutes 300 --episodes 96 --envs 24 --shards 6 --episode-ticks 6000 --no-stagger --seed 10001 --buttons A,B,Z,C_LEFT,C_RIGHT --policy runs/s1/r5a/policy.pt --exe binaries/v2/sm64.us.strict.exe --film 8 --stride 1 "$@" > runs/s2/eval/$name/stdout.log 2>&1
  log "$name exit $?"
}
SKILL="--skill runs/s2/spot/post_v3c.pt,runs/s2/spot/mario_v2.pt,runs/s1/probes/chomp.pt"
until ! wmic process where "name='python.exe'" get CommandLine 2>/dev/null | grep -qE "runs/s2/k21b? "; do sleep 10; done
log "start"
arm full 2 $SKILL --point &
sleep 60
arm shuffled 1 $SKILL --point --skill-mirror &
wait
arm s2off 2 $SKILL &
sleep 60
arm policy 1 &
wait
R=$("$PY" runs/s2/eval_score.py 2>&1)
echo "$R" > runs/s2/eval/result.json
log "scored"
"$PY" - "$R" <<'EOF'
import sys, subprocess
text = sys.argv[1]
p = "docs/STATE.md"; s = open(p, encoding="utf-8").read()
marker = "- Scoring: `python runs/s2/score_post.py <runs>`"
s = s.replace(marker, "- PRE-REGISTERED FROZEN EVALUATION (runs/s2/PREREG_eval.md, appended by runs/s2/eval_chain.sh): " + " ".join(text.split()) + "\n" + marker, 1)
open(p, "w", encoding="utf-8").write(s)
subprocess.run(["git", "add", "docs/STATE.md"]); subprocess.run(["git", "commit", "-q", "-m", "STATE: pre-registered frozen evaluation of the star (appended by runs/s2/eval_chain.sh)\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"])
EOF
log "done"
