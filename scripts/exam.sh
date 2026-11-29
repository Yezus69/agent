#!/bin/bash
# The King exam: frozen weights, 24 bodies, 20 minutes each from power-on with the one-star save, real time at 10 Hz, no learner.
# One exam at a time on this host. EXAM_ARGS adds arguments to the actor. Usage: scripts/exam.sh RUN CKPT SEED [DEVICE=cuda:1] [GAME_GPU=2]
set -eu
exam() {
cd "$(dirname "$0")/.."
run=$1; ck=$2; seed=$3
game=${GAME:-sm64}
[ ! -e "$run/play" ]
mkdir -p "$run"
lineage_args=()
if [ "$game" = "sm64" ] && [ -f runs/core/saves/one-star.sav ]; then
  cp runs/core/saves/one-star.sav "$run/start.sav"
  lineage_args=(--lineage "$run/start.sav")
fi
exam_args=(${EXAM_ARGS:---plan 1.0 --goal-steer 0.35})
echo "$(date +%F_%T) exam.sh game=$game ckpt=$ck seed=$seed args=${exam_args[*]} commit=$(git rev-parse --short HEAD)" >> "$run/NOTE.txt"
git diff --binary HEAD -- couch scripts > "$run/changes_at_launch.patch"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
~/venvs/gpu/bin/python - "$ck" "$run/weights.pt" <<'PYTHON'
import sys
import torch
s = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
torch.save({k: s[k] for k in ("kind", "cfg", "net", "updates", "rl_updates") if k in s}, sys.argv[2])
PYTHON
capped --max 24G --name "exam-$(basename "$run")" ~/venvs/gpu/bin/python scripts/one.py --game "$game" --run "$run/play" --envs 24 --gpus "${5:-2}" --device "${4:-cuda:1}" \
  --body-hours 8 --seed "$seed" "${lineage_args[@]}" --record-tape --tape-cap 13000 --log-every 60 "${exam_args[@]}" --ckpt "$run/weights.pt" --frozen 1 --rt 1 > "$run/log" 2>&1
if [ "$game" = "sm64" ]; then
  ~/venvs/gpu/bin/python scripts/summit.py --exam --initial-save runs/core/saves/one-star.sav "$run/play" > "$run/result.json"
  ~/venvs/gpu/bin/python -c "
import json, sys
r = json.load(open('$run/result.json')); e = r['frozen_exam']
print(json.dumps({'king_stars': f\"{len(e['king_star_saved_bodies'])}/{e['power_ons']}\", 'wilson95': e['king_star_saved_wilson95'], 'entered_the_course': f\"{e['bodies_playing_bob']}/{e['power_ons']}\",
                  'gate_passes_over_contacts': f\"{r['past_wall']}/{r['wall_visits']}\", 'slope_after_a_pass': r['slope_after_pass'], 'summit_visits': r['summit_visits'], 'king_grabs': r['grabs'],
                  'nearest_king': r['nearest_king'], 'frame_to_pad_ms': e['frame_to_pad_ms'], 'late_decisions': f\"{e['rt']['late_decisions']}/{e['rt']['decisions']}\", 'seed': e['seed']}))" | tee "$run/row.json"
fi
}
exam "$@"; exit
