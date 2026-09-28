#!/bin/bash
A=/c/Users/Asav/source/repos/agent
cd $A
export PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
run() { "/c/Program Files/Python310/python.exe" scripts/play.py --run runs/b2/ev/$1 --minutes 30 --episodes 24 --envs 24 --shards 8 --episode-ticks 4500 --seed 13300 --buttons A,B,Z,C_LEFT,C_RIGHT --policy runs/b2/d4/policy.pt --task runs/t1/hud/reader.pt --drill runs/s2/spot/mario_v2.pt --film 4 --stride 1 "${@:2}" > runs/b2/ev_$1.log 2>&1; }
echo "d4 $(date)"
run d4
echo "d4_decoy $(date)"
run d4_decoy --shuffle-goals
"/c/Program Files/Python310/python.exe" scripts/drills.py runs/b1/ev/base runs/b2/ev/d4 runs/b2/ev/d4_decoy --audit > runs/b2/d4_result.jsonl 2>&1
"/c/Program Files/Python310/python.exe" scripts/drills.py runs/b2/ev/d4_decoy runs/b2/ev/d4 --audit | tail -1 >> runs/b2/d4_result.jsonl
echo "done $(date)"
