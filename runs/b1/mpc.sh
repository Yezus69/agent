#!/bin/bash
# mpc.sh <name> <gpu> [extra...]: frozen drill evaluation with r5a, seed 13300, 24 x 4,500-tick episodes
A=/c/Users/Asav/source/repos/agent
cd $A
mkdir -p runs/b1/ev
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$2 PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 "/c/Program Files/Python310/python.exe" scripts/play.py --run runs/b1/ev/$1 --minutes 60 --episodes 24 --envs 24 --shards 8 --episode-ticks 4500 --seed 13300 --buttons A,B,Z,C_LEFT,C_RIGHT --policy runs/s1/r5a/policy.pt --task runs/t1/hud/reader.pt --drill runs/s2/spot/mario_v2.pt --film 4 --stride 1 "${@:3}" > runs/b1/ev/$1.log 2>&1
