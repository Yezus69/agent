#!/bin/bash
# collect.sh <name> <gpu> <seed> [minutes]: r5a drives; in the course self-set goals are executed by the planner over the forward model; all envs filmed every tick
A=/c/Users/Asav/source/repos/agent
cd $A
mkdir -p runs/b2/$1
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$2 PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 nohup "/c/Program Files/Python310/python.exe" scripts/play.py --run runs/b2/$1 --minutes ${4:-40} --envs 24 --shards 8 --episode-ticks 4500 --seed $3 --buttons A,B,Z,C_LEFT,C_RIGHT --policy runs/s1/r5a/policy.pt --task runs/t1/hud/reader.pt --drill runs/s2/spot/mario_v2.pt --mpc runs/b1/fm2/forward.pt --film 24 --stride 1 > runs/b2/$1/stdout.log 2>&1 &
sleep 4
wmic process where "name='python.exe'" get ProcessId,CommandLine /format:csv 2>/dev/null | grep -- "--run runs/b2/$1 " | awk -F, '{print $NF}' | tr -d '\r' > runs/b2/$1/pid
echo "started $1 pid $(cat runs/b2/$1/pid)"
