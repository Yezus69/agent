#!/bin/bash
# World-model policy stage (runs/s4/WM.md "After the gates pass"). Waits for the twins (cuda:1) and the world model (cuda:0) to stop,
# refuses on a KILL or on gates that did not separate (FORCE=1 overrides), trains the WM actor-critic on cuda:1 for $P1 min, then plays
# a $ENVS-body fleet from power-on for $MINUTES min, arms by parity: W = even bodies (scorer arm M: the WM's open-loop rollout scores the
# whole pool, the actor fills the 64 proposal rows, the timing search runs through the WM) vs C = odd bodies (current hands: controls
# model + CRL crl_F priced, its proposals and timing). Phase 1 uses explicit STORES; phase 2 adds the current fleet's RUN/store
# (re-indexed every 30 min); the fleet hot-reloads it at each save. Watcher: learning curve W vs C every 20 min, regions every hour.
# Kill W (touch $RUN/STOP) if after 3 fleet hours W's (hits+deaths) per course-hour is above C's with CI90 > 1, or W reaches the course
# on fewer than half of C's lives (curve.txt); expected: W fewer hits per approach than C (the WM prices the chunk), arrivals equal.
#   MODE=dry (default): check files and flags, launch nothing.  MODE=full: detached:  MODE=full setsid nohup bash runs/s4/wm/policy_launch.sh >> runs/s4/wm/policy_launch.out 2>&1 < /dev/null &
set -euo pipefail
cd /home/yezus/agent
MODE=${MODE:-dry}
: "${DYN:?Set DYN to the audited planner checkpoint shared by policy training and play}"
: "${STORES:?Set STORES to explicit comma-separated own-experience Store directories}"
PY=/home/yezus/venvs/gpu/bin/python
TREE=${TREE:-/home/yezus/agent/.claude/worktrees/wf_3babceca-bf3-2}
WMD=${WMD:-runs/s4/wm}
POUT=${POUT:-$WMD/policy}
RUN=${RUN:-runs/s4/wmfleet/run}
CRL=${CRL:-runs/s4/full/crl/V/crl_F.pt}
CHAIN0=${CHAIN0:-runs/s4/full/run/chain.json}
HURT=${HURT:-runs/s4/sense/hurt8.pt}
P1=${P1:-120}
MINUTES=${MINUTES:-480}
ENVS=${ENVS:-40}
SEED=${SEED:-31}
FORCE=${FORCE:-0}
REFLECT=${REFLECT:-1}
log() { echo "$(date '+%F %T') wm_policy_launch[$MODE]: $*"; }
POL1=("$TREE/scripts/wm_policy.py" --wm "$WMD" --dyn "$DYN" --stores "$STORES" --out "$POUT" --dev cuda:1 --minutes "$P1" --batch 16 --anchors 4 --samples 16 --warm 2000 --save-min 15 --refresh-min 0)
POL2=("$TREE/scripts/wm_policy.py" --wm "$WMD" --dyn "$DYN" --stores "$STORES,$RUN/store" --out "$POUT" --dev cuda:1 --minutes "$((MINUTES + 30))" --batch 16 --anchors 4 --samples 16 --warm 2000 --save-min 30 --refresh-min 30 --follow 1)
DRIVE=($TREE/scripts/drive.py --run $RUN --envs $ENVS --minutes $MINUTES --hz 0 --point 0 --chain $RUN/chain.json --chain-mode student --arrive 1 --ontop-check 1 --xp 0.3 --eps 0.10
       --crl $CRL --crl-arms V --prop 64 --timing V,M --timing-k 16 --timing-terms death,hit,dealt --wm-policy $POUT/wmp.pt --arm-wm even
       --verify 1 --verify-cap 60 --life-cap 60 --store 1 --sense 1 --hurt-head $HURT --arm-restart none
       --timings runs/s3/x3C/chain.jsonl,runs/s3/x3D/chain.jsonl,runs/s4/gbR/chain.jsonl,runs/s4/full/run/chain.jsonl --brake 60 --arm-brake all --brake-near 5 --gap 12
       --luna gpt-6-luna --luna-cap 9 --luna-checks arrive,ontop --film 16 --gpus 2 --device cuda:0 --keep 8 --afloat A,B,Z --dyn "$DYN" --seed $SEED --resume 0)
WATCH=($TREE/scripts/funnel.py $RUN --watch 20 --curve 1 --pair crl:M,crl:V)
REG=($TREE/scripts/funnel.py $RUN --regions 1 --ref crl:V --stores s4/n1,s3/x1K --out $RUN/regions.json)
REFL=($TREE/scripts/route.py --reflect $RUN --chain $RUN/chain.json --out $RUN/route --effort medium --every 90 --calls 10 --install 1 --dry 0)
CMDS=("${POL1[*]}" "${POL2[*]}" "${DRIVE[*]}" "${WATCH[*]}" "${REG[*]}" "${REFL[*]}")
miss=()
for f in "$CRL" "$CHAIN0" "$HURT" "$DYN" runs/s3/x3C/chain.jsonl runs/s3/x3D/chain.jsonl runs/s4/gbR/chain.jsonl runs/s4/full/run/chain.jsonl "$WMD/pids.txt"; do test -f "$f" || miss+=("file $f"); done
declare -A HELP
for c in "${CMDS[@]}"; do
  s=${c%% *}
  if [ ! -f "$s" ]; then miss+=("script $s"); continue; fi
  [ -n "${HELP[$s]:-}" ] || HELP[$s]=" $($PY $s --help 2>/dev/null | grep -oE -- '--[a-z0-9-]+' | sort -u | tr '\n' ' ') "
  for f in $(grep -oE -- '(^| )--[a-z0-9-]+' <<<"$c" | tr -d ' ' | sort -u); do
    [[ "${HELP[$s]}" == *" $f "* ]] || miss+=("flag $s $f")
  done
done
for c in "${CMDS[@]}"; do log "cmd: $PY $c"; done
if [ ${#miss[@]} -gt 0 ]; then
  printf '%s\n' "${miss[@]}" | sort -u | while read -r m; do log "MISSING $m"; done
  log "refusing: ${#miss[@]} missing"; exit 2
fi
[ "$MODE" = dry ] && { log "dry: all files and flags present"; exit 0; }
pid() { awk -v k=$1 '$1==k{print $2}' $WMD/pids.txt | tail -1; }
alive() { for k in twins wm; do p=$(pid $k); [ -n "$p" ] && kill -0 "$p" 2>/dev/null && { echo "$k $p"; return 0; }; done; return 1; }
while w=$(alive); do log "waiting for $w"; sleep 600; done
log "twins and world model stopped; newest snapshot $(ls -t $WMD/wm_s*.pt | head -1)"
gate=$($PY - "$WMD" <<'EOF'
import glob, json, sys
d = sys.argv[1]
if "KILL fired" in open(f"{d}/GATES.md").read() if glob.glob(f"{d}/GATES.md") else "":
    print("KILL"); sys.exit()
g = sorted(glob.glob(f"{d}/gates/gate_*.json"))
if not g:
    print("NONE"); sys.exit()
r = json.load(open(g[-1]))
c1 = ((r.get("G1") or {}).get("wm_vs_t0") or {}).get("ci90")
c2 = (((r.get("G2") or {}).get("20") or {}).get("wm_minus_ta_pair") or {}).get("ci90")
print("PASS" if c1 and c2 and c1[0] > 0 and c2[0] > 0 else f"FAIL G1 {c1} G2 {c2}", g[-1])
EOF
)
log "gate: $gate"
case "$gate" in PASS*) ;; *) [ "$FORCE" = 1 ] || { log "refusing: the world model's gates did not pass (FORCE=1 overrides)"; exit 1; };; esac
mkdir -p $POUT $RUN
log "policy phase 1: $P1 min on cuda:1"
$PY "${POL1[@]}" >> $POUT/phase1.out 2>&1 < /dev/null || { log "policy phase 1 exited nonzero, see $POUT/phase1.out"; exit 1; }
test -f $POUT/wmp.pt || { log "no $POUT/wmp.pt"; exit 1; }
tail -1 $POUT/wmp_train.jsonl | cut -c1-600
test -f $RUN/chain.json || cp "$CHAIN0" $RUN/chain.json
PIDS=$RUN/pids.txt
bg() { local name=$1 out=$2; shift 2; setsid nohup $PY "$@" >> "$out" 2>&1 < /dev/null & echo "$name $!" >> $PIDS; log "$name pid $!"; }
bg drive $RUN/out.log "${DRIVE[@]}"
bg policy $POUT/phase2.out "${POL2[@]}"
bg watcher $RUN/funnel.out "${WATCH[@]}"
setsid nohup bash -c "while [ ! -e $RUN/STOP ]; do sleep 3600; $PY ${REG[*]} >> $RUN/regions.out 2>&1; done" > /dev/null 2>&1 < /dev/null & echo "regions $!" >> $PIDS
[ "$REFLECT" = 1 ] && { setsid nohup bash -c "sleep 5400; exec $PY ${REFL[*]}" >> $RUN/reflect.out 2>&1 < /dev/null & echo "reflect $!" >> $PIDS; }
log "launched; curve $RUN/curve.txt (W = crl:M, C = crl:V); stop: touch $RUN/STOP $POUT/STOP_wmp"
