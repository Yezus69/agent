#!/bin/bash
# eval.sh <name> <policy> <gpu> [extra...]: frozen drill evaluation, seed 13100, 48 x 4,500-tick episodes, no learning, no scripted Z
A=/c/Users/Asav/source/repos/agent
cd $A
mkdir -p runs/d1/ev
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$3 PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 "/c/Program Files/Python310/python.exe" scripts/play.py --run runs/d1/ev/$1 --minutes 120 --episodes 48 --envs 24 --shards 8 --episode-ticks 4500 --seed 13100 --buttons A,B,Z,C_LEFT,C_RIGHT --policy $2 --task runs/t1/hud/reader.pt --drill runs/s2/spot/mario_v2.pt --film 4 --stride 1 "${@:4}" > runs/d1/ev/$1.log 2>&1
