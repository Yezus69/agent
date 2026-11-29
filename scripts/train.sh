#!/bin/bash
# Usage: [CONTROL=2] [TEACH=1] scripts/train.sh RUN CKPT MINUTES [ACTORS=2] [extra learner arguments]
set -eu
train() {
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
parent_save="$(dirname "$(dirname "$ck")")/lineage.sav"
start_save=${LINEAGE:-$parent_save}
if [ -z "${LINEAGE:-}" ] && [ ! -f "$start_save" ]; then start_save=runs/core/saves/one-star.sav; fi
if [ -n "${LINEAGE:-}" ] && [ ! -f "$start_save" ]; then echo "Missing starting save $start_save" >&2; exit 1; fi
if [ "$game" = "sm64" ] && [ -f "$start_save" ]; then
  cp "$start_save" "$run/start.sav"
  cp "$run/start.sav" "$run/lineage.sav"
  lineage_args=(--lineage "$run/lineage.sav")
fi
v7_args=(${V7_ARGS:-${V6_ARGS:---spatial 1 --quasimetric 1 --pref-ens 1 --search 1 --agency 1}})
actor_defaults=(--plan 1.0 --plan-explore 1 --gumbel-scale 0.5 --epistemic-exp 3 --bold 2.5 --goal-steer 0.35)
control_defaults=(--plan 1.0 --goal-steer 0.35)
echo "$(date +%F_%T) train.sh game=$game ckpt=$ck minutes=$minutes actors=$actors v7=${v7_args[*]} learner: $* commit=$(git rev-parse --short HEAD)" >> "$run/NOTE.txt"
git diff --binary HEAD -- couch scripts > "$run/changes_at_launch.patch"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
control_models=()
if [ -n "${CONTROL_CKPTS:-}" ]; then mapfile -t control_models <<< "$CONTROL_CKPTS"; fi
controls=${CONTROL:-${#control_models[@]}}
if [ "${#control_models[@]}" -gt 0 ] && [ "$controls" -ne "${#control_models[@]}" ]; then
  echo "CONTROL must equal the number of checkpoints in CONTROL_CKPTS" >&2; exit 1
fi
capped --max 30G --name "learn-$(basename "$run")" $py scripts/one.py --learn 1 --game "$game" --run "$run/learn" --ckpt "$ck" --pool "$run/pool" --device "${LEARNER:-cuda:0}" --keep-min 15 "${v7_args[@]}" ${REPLAY:+--replay $REPLAY} "$@" > "$run/learn.log" 2>&1 &
learner=$!
trap 'touch "$run"/A*/STOP "$run"/C*/STOP "$run"/P*/STOP "$run/learn/STOP" "$run/teach/STOP" 2>/dev/null || true' EXIT
trap 'exit 143' TERM HUP
trap 'exit 130' INT
until [ -f "$run/pool/policy.pt" ]; do kill -0 $learner; sleep 2; done
envs=${ENVS:-64}; shards=${SHARDS:-16}
seed=${SEED:-$((RANDOM * 32768 + RANDOM))}
pids=()
for i in $(seq 0 $((actors - 1))); do
  capped --max 24G --name "actor$i-$(basename "$run")" $py "${ACTOR_SCRIPT:-scripts/one.py}" --game "$game" --run "$run/A$i" --ckpt "$run/pool/policy.pt" --pool "$run/pool" --envs "$envs" --shards "$shards" --gpus "${GPUS:-1,2}" --device "${devices[$((i % ${#devices[@]}))]}" \
    --minutes "$minutes" --seed "$((seed + i))" "${lineage_args[@]}" --restart-every ${RESTART:-0} "${film[@]}" "${actor_defaults[@]}" ${ACTOR_ARGS:-} > "$run/A$i.log" 2>&1 &
  pids+=($!)
  until grep -q "Loading weights" "$run/A$i.log" 2>/dev/null; do kill -0 $! ; sleep 2; done
  sleep 8
done
for ((arm=0; arm<controls+${PROBE:-0}; arm++)); do
  i=$arm
  control_ck=$ck
  role="control$i"
  name="C$i"
  extra=()
  tape=()
  if [ "${CONTROL_TAPE:-1}" = 1 ]; then tape=(--record-tape); fi
  if [ "$arm" = "$controls" ]; then
    i=0
    role=probe
    name=P0
    extra=(--follow "$run/pool/policy.pt")
    if [ "${#tape[@]}" -gt 0 ]; then tape+=(--tape-cap 6000); fi
  elif [ "${#control_models[@]}" -gt 0 ]; then
    control_ck=${control_models[$i]}
  fi
  if [ -f "$run/start.sav" ]; then
    cp "$run/start.sav" "$run/$role.sav"
    extra+=(--lineage "$run/$role.sav")
  fi
  capped --max 24G --name "$role-$(basename "$run")" $py scripts/one.py --game "$game" --run "$run/$name" --ckpt "$control_ck" --frozen 1 --envs "$envs" --shards "$shards" --gpus "${GPUS:-1,2}" --device "${devices[$(((i + 1) % ${#devices[@]}))]}" \
    --minutes "$minutes" --seed "$((seed + 100 + i))" --restart-every ${RESTART:-0} "${extra[@]}" "${tape[@]}" "${control_defaults[@]}" ${CONTROL_ARGS:-} > "$run/$name.log" 2>&1 &
  pids+=($!)
  until grep -q "Loading weights" "$run/$name.log" 2>/dev/null; do kill -0 $!; sleep 2; done
  sleep 8
done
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
}
train "$@"; exit
