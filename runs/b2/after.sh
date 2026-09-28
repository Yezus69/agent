#!/bin/bash
# after D2: if the distilled network depends on its goal offline, evaluate it ALONE (no planner) on the MPC1 protocol
A=/c/Users/Asav/source/repos/agent
cd $A
export PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
until grep -q "^done" runs/b2/chain.log; do sleep 60; done
ok=$("/c/Program Files/Python310/python.exe" -c "
import json
rows=[json.loads(l) for l in open('runs/b2/d2/distill.log') if l.startswith('{\"step\"')]
t=rows[-1]['test']; print(int(t['real']['toward']-t['decoy']['toward']>=0.15))")
echo "offline gate $ok $(date)"
[ "$ok" = "1" ] || exit 0
run() { CUDA_VISIBLE_DEVICES=$2 "/c/Program Files/Python310/python.exe" scripts/play.py --run runs/b2/ev/$1 --minutes 60 --episodes 24 --envs 24 --shards 8 --episode-ticks 4500 --seed 13300 --buttons A,B,Z,C_LEFT,C_RIGHT --policy runs/b2/d2/policy.pt --task runs/t1/hud/reader.pt --drill runs/s2/spot/mario_v2.pt --film 4 --stride 1 "${@:3}" > runs/b2/ev_$1.log 2>&1; }
mkdir -p runs/b2/ev
run net 1 & run net_decoy 2 --shuffle-goals & wait
"/c/Program Files/Python310/python.exe" scripts/drills.py runs/b1/ev/base runs/b2/ev/net runs/b2/ev/net_decoy --audit > runs/b2/net_result.jsonl 2>&1
"/c/Program Files/Python310/python.exe" scripts/drills.py runs/b2/ev/net_decoy runs/b2/ev/net --audit | tail -1 >> runs/b2/net_result.jsonl
echo "evaluated $(date)"
