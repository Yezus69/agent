#!/bin/bash
# collect.sh <name> <gpu> <seed> [minutes]: r5a drives; inside the course the pad is babbled (rate 0.7); all envs filmed every tick
A=/c/Users/Asav/source/repos/agent
cd $A
mkdir -p runs/b1/$1
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$2 PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 nohup "/c/Program Files/Python310/python.exe" scripts/play.py --run runs/b1/$1 --minutes ${4:-40} --envs 24 --shards 8 --episode-ticks 4500 --seed $3 --buttons A,B,Z,C_LEFT,C_RIGHT --policy runs/s1/r5a/policy.pt --task runs/t1/hud/reader.pt --drill runs/s2/spot/mario_v2.pt --babble 0.7 --film 24 --stride 1 > runs/b1/$1/stdout.log 2>&1 &
sleep 4
wmic process where "name='python.exe'" get ProcessId,CommandLine /format:csv 2>/dev/null | grep -- "--run runs/b1/$1 " | awk -F, '{print $NF}' | tr -d '\r' > runs/b1/$1/pid
echo "started $1 pid $(cat runs/b1/$1/pid)"
