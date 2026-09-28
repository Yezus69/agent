#!/bin/bash
# train.sh <arm> <gpu> <seed> [extra play.py flags]: PPO from r5a with the HUD-reader task (coins), 24 lock-step envs, 4,500-tick episodes, 75 min (the aborted coin smoke test)
A=/c/Users/Asav/source/repos/agent
PY="/c/Program Files/Python310/python.exe"
cd $A
mkdir -p runs/t1/$1
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$2 PYTHONPATH=$A HF_HUB_OFFLINE=1 nohup "$PY" scripts/play.py --run runs/t1/$1 --minutes 75 --envs 24 --shards 8 --episode-ticks 4500 --seed $3 --buttons A,B,Z,C_LEFT,C_RIGHT --policy runs/s1/r5a/policy.pt --learn runs/t1/$1/policy.pt --task runs/t1/hud/reader.pt --film 4 --stride 5 "${@:4}" > runs/t1/$1/stdout.log 2>&1 &
sleep 3
wmic process where "name='python.exe'" get ProcessId,CommandLine /format:csv 2>/dev/null | grep -- "--run runs/t1/$1 " | awk -F, '{print $NF}' | tr -d '\r' > runs/t1/$1/pid
echo "started $1 windows pid $(cat runs/t1/$1/pid)"
