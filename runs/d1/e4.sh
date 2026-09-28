#!/bin/bash
# e4.sh <name> <policy> <gpu> [extra...]: System 2 directs System 1 on the Chain Chomp star; frozen, seed 13200, 48 x 6,000-tick episodes
A=/c/Users/Asav/source/repos/agent
cd $A
mkdir -p runs/d1/e4
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$3 PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 "/c/Program Files/Python310/python.exe" scripts/play.py --run runs/d1/e4/$1 --minutes 150 --episodes 48 --envs 24 --shards 8 --episode-ticks 6000 --seed 13200 --buttons A,B,Z,C_LEFT,C_RIGHT --policy $2 --task runs/t1/hud/reader.pt --drill runs/s2/spot/mario_v2.pt --no-self-goals --film 8 --stride 2 "${@:4}" > runs/d1/e4/$1.log 2>&1
