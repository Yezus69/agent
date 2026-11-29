#!/bin/bash
# One training run on the real game: a learner on cuda:0 and lock-step actors of 64 bodies, then the surgery read of what the run changed
# and where each actor's bodies got to. Objectives the learner keeps go to the lineage's folder, runs/core/one/kept, and every run
# rehearses them. CONTROL=n adds n actors that play CKPT frozen in the same session (RUN/C*) and keep their tapes, the control every rate and every pad is read beside.
# Every game is switched off and on again each RESTART game minutes (default 15; keep it under the tape ring, 30 minutes at --tape-cap 18000), so a tape always holds a power-on to time depth from.
# The learning actors keep their frames at 320 px every 2 s (RUN/A*/archive) for the teacher (scripts/coach.py), whose placed frames, in the lineage's folder runs/core/one/places
# (PLACES=dir for another), every run's learner fits the place reading on; frontier clips the teacher confirmed live in runs/core/one/front (FRONT=dir), rehearsed
# by every run with --front. TEACH=1 runs the teacher beside it (scripts/coach.py loop: every 20 minutes it confirms the
# frontier clips the learner kept and has the teacher place a round of moments; TEACH_ARGS="--n 96 --far 32 --round 20" sets the round).
# PROBE=1 adds RUN/P0: the learning net played as a control plays (frozen code path, weights reloaded from the pool, control 0's seed) and kept out of the pool: the learner beside its own start.
# REPLAY="TAPE ..." has the learner replay earlier play in every batch (a third of it: the start network's own frozen tape and the tapes of the leg that made it), with the
# start-net tether on those windows; unset, a leg begins from an empty pool, as every leg since One-v6 has.
# SEED=n gives actor i the seed n+i and control i n+100+i (seed-matched twins); CONTROL_TAPE=0 runs the control actors without a tape (telemetry and frames only); ACTOR_ARGS adds arguments to the learning actors, CONTROL_ARGS to the control actors.
# LEARNER=cuda:n, DEVICES="cuda:a cuda:b ..." and GPUS=i,j place the learner, the actors' networks and the games' rendering, so that two runs can share the box as the two arms of one session.
# Stop early with: touch RUN/A*/STOP RUN/C*/STOP RUN/learn/STOP RUN/teach/STOP
# Usage: [CONTROL=2] [TEACH=1] scripts/train.sh RUN CKPT MINUTES [ACTORS=2] [extra learner arguments]
set -eu
cd "$(dirname "$0")/.."
run=$1; ck=$2; minutes=$3; actors=${4:-2}; shift $(( $# < 4 ? $# : 4 ))
py=~/venvs/gpu/bin/python
devices=(${DEVICES:-cuda:1 cuda:2 cuda:0})
[ ! -e "$run/learn" ]
game=${GAME:-sm64}
core_dir="runs/core/one"
if [ "$game" != "sm64" ]; then
  core_dir="runs/core/one/$game"
fi
kept=${KEPT:-$core_dir/kept}; places=${PLACES:-$core_dir/places}; front=${FRONT:-$core_dir/front}; hints=${HINTS:-$core_dir/hints}; prefs=${PREFS:-$core_dir/prefs}
mkdir -p "$run/pool" "$kept" "$places" "$front" "$hints" "$prefs"
[ -e "$run/pool/kept" ] || ln -s "$(realpath "$kept")" "$run/pool/kept"
[ -e "$run/pool/places" ] || ln -s "$(realpath "$places")" "$run/pool/places"
[ -e "$run/pool/front" ] || ln -s "$(realpath "$front")" "$run/pool/front"
[ -e "$run/pool/hints" ] || ln -s "$(realpath "$hints")" "$run/pool/hints"
[ -e "$run/pool/prefs" ] || ln -s "$(realpath "$prefs")" "$run/pool/prefs"
film=(--archive 20 --archive-size 320)
lineage_args=()
if [ "$game" = "sm64" ] && [ -f runs/core/saves/one-star.sav ]; then
  cp runs/core/saves/one-star.sav "$run/lineage.sav"
  lineage_args=(--lineage "$run/lineage.sav")
fi
v7_args=(${V7_ARGS:-${V6_ARGS:---spatial 1 --quasimetric 1 --pref-ens 1 --search 1 --agency 1}})
actor_defaults=(--plan 1.0 --plan-explore 1 --gumbel-scale 0.5 --epistemic-exp 3 --bold 2.5 --goal-steer 0.35)
control_defaults=(--plan 1.0 --goal-steer 0.35)
echo "$(date +%F_%T) train.sh game=$game ckpt=$ck minutes=$minutes actors=$actors v7=${v7_args[*]} learner: $* commit=$(git rev-parse --short HEAD)" >> "$run/NOTE.txt"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
capped --max 30G --name "learn-$(basename "$run")" $py scripts/one.py --learn 1 --game "$game" --run "$run/learn" --ckpt "$ck" --pool "$run/pool" --device "${LEARNER:-cuda:0}" --keep-min 15 "${v7_args[@]}" ${REPLAY:+--replay $REPLAY} "$@" > "$run/learn.log" 2>&1 &
learner=$!
until [ -f "$run/pool/policy.pt" ]; do kill -0 $learner; sleep 2; done
trap 'touch "$run"/A*/STOP "$run"/C*/STOP "$run"/P*/STOP "$run/learn/STOP" "$run/teach/STOP" 2>/dev/null || true' EXIT
envs=${ENVS:-64}; shards=${SHARDS:-16}
pids=()
for i in $(seq 0 $((actors - 1))); do
  capped --max 24G --name "actor$i-$(basename "$run")" $py scripts/one.py --game "$game" --run "$run/A$i" --ckpt "$run/pool/policy.pt" --pool "$run/pool" --envs "$envs" --shards "$shards" --gpus "${GPUS:-1,2}" --device "${devices[$((i % ${#devices[@]}))]}" \
    --minutes "$minutes" --seed $([ -n "${SEED:-}" ] && echo $((SEED + i)) || echo $((RANDOM * 32768 + RANDOM + i))) "${lineage_args[@]}" --restart-every ${RESTART:-15} "${film[@]}" "${actor_defaults[@]}" ${ACTOR_ARGS:-} > "$run/A$i.log" 2>&1 &
  pids+=($!)
  until grep -q "Loading weights" "$run/A$i.log" 2>/dev/null; do kill -0 $! ; sleep 2; done
  sleep 8
done
for i in $(seq 0 $((${CONTROL:-0} - 1))); do
  ctrl_lin=()
  if [ "$game" = "sm64" ] && [ -f runs/core/saves/one-star.sav ]; then
    cp runs/core/saves/one-star.sav "$run/control$i.sav"
    ctrl_lin=(--lineage "$run/control$i.sav")
  fi
  capped --max 24G --name "control$i-$(basename "$run")" $py scripts/one.py --game "$game" --run "$run/C$i" --ckpt "$ck" --frozen 1 --envs "$envs" --shards "$shards" --gpus "${GPUS:-1,2}" --device "${devices[$(((i + 1) % ${#devices[@]}))]}" \
    --minutes "$minutes" --seed $([ -n "${SEED:-}" ] && echo $((SEED + 100 + i)) || echo $((RANDOM * 32768 + RANDOM + 100 + i))) "${ctrl_lin[@]}" --restart-every ${RESTART:-15} $([ "${CONTROL_TAPE:-1}" = 1 ] && echo --record-tape) "${control_defaults[@]}" ${CONTROL_ARGS:-} > "$run/C$i.log" 2>&1 &
  pids+=($!)
  until grep -q "Loading weights" "$run/C$i.log" 2>/dev/null; do kill -0 $! ; sleep 2; done
  sleep 8
done
if [ "${PROBE:-0}" = 1 ]; then
  probe_lin=()
  if [ "$game" = "sm64" ] && [ -f runs/core/saves/one-star.sav ]; then
    cp runs/core/saves/one-star.sav "$run/probe.sav"
    probe_lin=(--lineage "$run/probe.sav")
  fi
  capped --max 24G --name "probe-$(basename "$run")" $py scripts/one.py --game "$game" --run "$run/P0" --ckpt "$ck" --follow "$run/pool/policy.pt" --frozen 1 --envs "$envs" --shards "$shards" --gpus "${GPUS:-1,2}" --device "${devices[1]}" \
    --minutes "$minutes" --seed $([ -n "${SEED:-}" ] && echo $((SEED + 100)) || echo $((RANDOM * 32768 + RANDOM + 100))) "${probe_lin[@]}" --restart-every ${RESTART:-15} $([ "${CONTROL_TAPE:-1}" = 1 ] && echo --record-tape --tape-cap 6000) "${control_defaults[@]}" ${CONTROL_ARGS:-} > "$run/P0.log" 2>&1 &
  pids+=($!)
  until grep -q "Loading weights" "$run/P0.log" 2>/dev/null; do kill -0 $! ; sleep 2; done
  sleep 8
fi
if [ "${TEACH:-0}" = 1 ]; then
  capped --max 16G --name "teach-$(basename "$run")" $py scripts/coach.py loop --run "$run" --minutes "$minutes" --device "${TEACH_DEVICE:-cuda:0}" ${TEACH_ARGS:-} > "$run/teach.log" 2>&1 &
  teacher=$!
fi
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [ "${TEACH:-0}" = 1 ]; then touch "$run/teach/STOP"; wait $teacher || true; fi
touch "$run/learn/STOP"
wait $learner || status=1
[ $status = 0 ]
$py scripts/one_surgery.py --start "$ck" --end "$run/learn/net.pt" --tapes "$run"/pool/A*-* --device "${LEARNER:-cuda:0}" --out "$run/surgery.json" > /dev/null
if [ "$game" = "sm64" ]; then
  for a in "$run"/A[0-9] "$run"/C[0-9] "$run"/P[0-9]; do if [ -d "$a" ]; then $py scripts/summit.py "$a"; fi; done > "$run/ladder.jsonl"
elif [ "$game" = "doom" ]; then
  for a in "$run"/A[0-9] "$run"/C[0-9]; do if [ -d "$a" ]; then $py scripts/doom_eval.py "$a"; fi; done > "$run/doom_eval.jsonl"
fi
$py -c "
import json
from pathlib import Path
s = json.load(open('$run/surgery.json'))
print(json.dumps({'updates': s['updates'], 'weights_moved': s['weights_moved'], 'policy_kl_from_start': s['policy']['kl_from_start'], 'forecast_error_over_copy': {k: v['error_over_copy'] for k, v in s['forecast'].items()},
                  'pads_explain': {k: v['pads_explain'] for k, v in s['forecast'].items()}, 'hindsight_nats': s['hindsight']['later_frame_tells']}))
if '$game' == 'sm64' and Path('$run/ladder.jsonl').exists():
    for line in open('$run/ladder.jsonl'):
        r = json.loads(line)
        print(json.dumps({k: r[k] for k in ('run', 'body_hours', 'bob_visits_per_bh', 'wall_visits', 'past_wall', 'slope_after_pass', 'summit_visits', 'grabs', 'stars_in_bob', 'nearest_king')}))
elif '$game' == 'doom' and Path('$run/doom_eval.jsonl').exists():
    for line in open('$run/doom_eval.jsonl'):
        r = json.loads(line)
        print(json.dumps({k: r.get(k) for k in ('run', 'body_hours', 'lives', 'frags_per_bh', 'pos_frags_per_bh', 'suicides_per_bh', 'kills_per_bh', 'deaths_per_bh', 'frag_to_death', 'pos_frag_to_death', 'hits_per_bh', 'damage_dealt_per_bh', 'damage_taken_per_bh', 'pickups_per_bh', 'mean_speed_ups', 'attack_rate', 'stuck_frac')}))
"
