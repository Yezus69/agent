#!/bin/bash
# eval.sh <name> <policy.pt> <gpu> [seed] [episode-ticks]: frozen evaluation, the runs/s1 protocol (64 episodes, 32 envs, as runs/s1/ev/r5a) without any task
A=/c/Users/Asav/source/repos/agent
PY="/c/Program Files/Python310/python.exe"
cd $A
mkdir -p runs/t1/ev/$1
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$3 PYTHONPATH=$A HF_HUB_OFFLINE=1 nohup "$PY" scripts/play.py --run runs/t1/ev/$1 --minutes 55 --envs 32 --shards 8 --episode-ticks ${5:-4500} --episodes 64 --seed ${4:-9300} --buttons A,B,Z,C_LEFT,C_RIGHT --policy $2 --film 4 --stride 5 > runs/t1/ev/$1/stdout.log 2>&1 &
echo $! > runs/t1/ev/$1/pid
echo "started ev/$1 pid $(cat runs/t1/ev/$1/pid)"
