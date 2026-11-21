#!/bin/bash
# One training run on the real game: a learner on cuda:0 and lock-step actors of 64 bodies, then the surgery read of what the run changed
# and where each actor's bodies got to. Objectives the learner keeps go to the lineage's folder, runs/core/one/kept, and every run
# rehearses them. Stop early with: touch RUN/A*/STOP RUN/learn/STOP
# Usage: scripts/train.sh RUN CKPT MINUTES [ACTORS=2] [extra learner arguments]
set -eu
cd "$(dirname "$0")/.."
run=$1; ck=$2; minutes=$3; actors=${4:-2}; shift $(( $# < 4 ? $# : 4 ))
py=~/venvs/gpu/bin/python
devices=(cuda:1 cuda:2 cuda:0)
[ ! -e "$run/learn" ]
mkdir -p "$run/pool" runs/core/one/kept
ln -s "$(realpath runs/core/one/kept)" "$run/pool/kept"
cp runs/core/saves/one-star.sav "$run/lineage.sav"
echo "$(date +%F_%T) train.sh ckpt=$ck minutes=$minutes actors=$actors learner: $* commit=$(git rev-parse --short HEAD)" >> "$run/NOTE.txt"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
capped --max 30G --name "learn-$(basename "$run")" $py scripts/one.py --learn 1 --run "$run/learn" --ckpt "$ck" --pool "$run/pool" --device cuda:0 --keep-min 15 "$@" > "$run/learn.log" 2>&1 &
learner=$!
until [ -f "$run/pool/policy.pt" ]; do kill -0 $learner; sleep 2; done
trap 'touch "$run"/A*/STOP "$run/learn/STOP" 2>/dev/null || true' EXIT
pids=()
for i in $(seq 0 $((actors - 1))); do
  capped --max 24G --name "actor$i-$(basename "$run")" $py scripts/one.py --run "$run/A$i" --ckpt "$ck" --pool "$run/pool" --envs 64 --shards 16 --gpus 1,2 --device "${devices[$i]}" \
    --minutes "$minutes" --seed $((RANDOM * 32768 + RANDOM + i)) --lineage "$run/lineage.sav" > "$run/A$i.log" 2>&1 &
  pids+=($!)
  until grep -q "Loading weights" "$run/A$i.log" 2>/dev/null; do kill -0 $! ; sleep 2; done
  sleep 8
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
touch "$run/learn/STOP"
wait $learner || status=1
[ $status = 0 ]
$py scripts/one_surgery.py --start "$ck" --end "$run/learn/net.pt" --tapes "$run"/pool/A*-* --out "$run/surgery.json" > /dev/null
for i in $(seq 0 $((actors - 1))); do $py scripts/summit.py "$run/A$i"; done > "$run/ladder.jsonl"
$py -c "
import json
s = json.load(open('$run/surgery.json'))
print(json.dumps({'updates': s['updates'], 'weights_moved': s['weights_moved'], 'policy_kl_from_start': s['policy']['kl_from_start'], 'forecast_error_over_copy': {k: v['error_over_copy'] for k, v in s['forecast'].items()},
                  'pads_explain': {k: v['pads_explain'] for k, v in s['forecast'].items()}, 'hindsight_nats': s['hindsight']['later_frame_tells']}))
for line in open('$run/ladder.jsonl'):
    r = json.loads(line)
    print(json.dumps({k: r[k] for k in ('run', 'body_hours', 'bob_visits_per_bh', 'wall_visits', 'past_wall', 'slope_after_pass', 'summit_visits', 'grabs', 'stars_in_bob', 'nearest_king')}))"
