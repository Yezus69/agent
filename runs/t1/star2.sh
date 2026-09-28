#!/bin/bash
# star2.sh <arm> <gpu> <seed> [minutes] [plan.json] [envs]: PPO + imitation from r5a with System 2's revised plan as exploration and approach shaping
A=/c/Users/Asav/source/repos/agent
PY="/c/Program Files/Python310/python.exe"
cd $A
mkdir -p runs/t1/$1
rm -f runs/t1/$1/STOP
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$2 PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 nohup "$PY" scripts/play.py --run runs/t1/$1 --minutes ${4:-90} --envs ${6:-32} --shards 8 --episode-ticks 4500 --seed $3 --buttons A,B,Z,C_LEFT,C_RIGHT --policy runs/s1/r5a/policy.pt --learn runs/t1/$1/policy.pt --task runs/t1/hud/reader.pt --coin 0.1 --plan ${5:-runs/t1/plan_chomp2.json} --film 4 --stride 5 "${@:7}" > runs/t1/$1/stdout.log 2>&1 &
sleep 3
wmic process where "name='python.exe'" get ProcessId,CommandLine /format:csv 2>/dev/null | grep -- "--run runs/t1/$1 " | awk -F, '{print $NF}' | tr -d '\r' > runs/t1/$1/pid
echo "started $1 windows pid $(cat runs/t1/$1/pid)"
