#!/bin/bash
set -eu
train() {
cd "$(dirname "$0")/.."
run=$1; ck=$2; minutes=$3; actors=${4:-2}; shift $(( $# < 4 ? $# : 4 ))
py=~/venvs/gpu/bin/python
devices=(${DEVICES:-cuda:1 cuda:2 cuda:0})
[ ! -e "$run/learn" ]
game=${GAME:-sm64}
core_dir="runs/core/one"
[ "$game" != "sm64" ] && core_dir="runs/core/one/$game"
kept=${KEPT:-$core_dir/kept}; places=${PLACES:-$core_dir/places}; front=${FRONT:-$core_dir/front}; hints=${HINTS:-$core_dir/hints}; prefs=${PREFS:-$core_dir/prefs}
mkdir -p "$run/pool" "$kept" "$places" "$front" "$hints" "$prefs"
for sub in kept places front hints prefs; do
  [ -e "$run/pool/$sub" ] || ln -s "$(realpath "${!sub}")" "$run/pool/$sub"
done
film=(--archive 20 --archive-size 320)
lineage_args=()
parent_save="$(dirname "$(dirname "$ck")")/lineage.sav"
start_save=${LINEAGE:-$parent_save}
[ -z "${LINEAGE:-}" ] && [ ! -f "$start_save" ] && start_save=runs/core/saves/one-star.sav
[ -n "${LINEAGE:-}" ] && [ ! -f "$start_save" ] && { echo "Missing starting save $start_save" >&2; exit 1; }
if [ "$game" = "sm64" ] && [ -f "$start_save" ]; then
  cp "$start_save" "$run/start.sav"
  cp "$run/start.sav" "$run/lineage.sav"
  lineage_args=(--lineage "$run/lineage.sav")
fi
actor_defaults=(--plan 1.0 --bold 2.0)
control_defaults=(--plan 1.0)
echo "$(date +%F_%T) train.sh game=$game ckpt=$ck minutes=$minutes actors=$actors learner: $* commit=$(git rev-parse --short HEAD)" >> "$run/NOTE.txt"
git diff --binary HEAD -- couch scripts > "$run/changes_at_launch.patch"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
control_models=()
[ -n "${CONTROL_CKPTS:-}" ] && mapfile -t control_models <<< "$CONTROL_CKPTS"
controls=${CONTROL:-${#control_models[@]}}
capped --max 30G --name "learn-$(basename "$run")" $py scripts/one.py --learn 1 --game "$game" --run "$run/learn" --ckpt "$ck" --pool "$run/pool" --device "${LEARNER:-cuda:0}" --keep-min 15 ${REPLAY:+--replay $REPLAY} "$@" > "$run/learn.log" 2>&1 &
learner=$!
trap 'touch "$run"/A*/STOP "$run"/C*/STOP "$run"/P*/STOP "$run/learn/STOP" "$run/teach/STOP" 2>/dev/null || true' EXIT
trap 'exit 143' TERM HUP
trap 'exit 130' INT
until [ -f "$run/pool/policy.pt" ]; do kill -0 $learner; sleep 2; done
envs=${ENVS:-64}; shards=${SHARDS:-16}
seed=${SEED:-$((RANDOM * 32768 + RANDOM))}
pids=()
for i in $(seq 0 $((actors - 1))); do
  capped --max 24G --name "actor$i-$(basename "$run")" $py scripts/one.py --game "$game" --run "$run/A$i" --ckpt "$run/pool/policy.pt" --pool "$run/pool" --envs "$envs" --shards "$shards" --gpus "${GPUS:-1,2}" --device "${devices[$((i % ${#devices[@]}))]}" \
    --minutes "$minutes" --seed "$((seed + i))" "${lineage_args[@]}" --restart-every ${RESTART:-0} "${film[@]}" "${actor_defaults[@]}" ${ACTOR_ARGS:-} > "$run/A$i.log" 2>&1 &
  pids+=($!)
  until grep -q "Loading weights" "$run/A$i.log" 2>/dev/null; do kill -0 $!; sleep 2; done
  sleep 8
done
for ((arm=0; arm<controls+${PROBE:-0}; arm++)); do
  i=$arm; control_ck=$ck; role="control$i"; name="C$i"; extra=(); tape=()
  [ "${CONTROL_TAPE:-1}" = 1 ] && tape=(--record-tape)
  if [ "$arm" = "$controls" ]; then
    i=0; role=probe; name=P0; extra=(--follow "$run/pool/policy.pt")
    [ "${#tape[@]}" -gt 0 ] && tape+=(--tape-cap 6000)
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
[ "${TEACH:-0}" = 1 ] && { touch "$run/teach/STOP"; wait $teacher || true; }
touch "$run/learn/STOP"
wait $learner || status=1
[ $status = 0 ]
$py scripts/one_surgery.py --start "$ck" --end "$run/learn/net.pt" --tapes "$run"/pool/A*-* --device "${LEARNER:-cuda:0}" --out "$run/surgery.json" > /dev/null
if [ "$game" = "sm64" ]; then
  for a in "$run"/A[0-9] "$run"/C[0-9] "$run"/P[0-9]; do [ -d "$a" ] && $py scripts/summit.py "$a"; done > "$run/ladder.jsonl"
elif [ "$game" = "doom" ]; then
  for a in "$run"/A[0-9] "$run"/C[0-9]; do [ -d "$a" ] && $py scripts/doom_eval.py "$a"; done > "$run/doom_eval.jsonl"
fi
}
train "$@"; exit
