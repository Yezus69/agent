#!/bin/bash
# train.sh <arm> <gpu> <seed> [minutes] [extra...]: goal-conditioned PPO on self-set drills from r5a
A=/c/Users/Asav/source/repos/agent
PY="/c/Program Files/Python310/python.exe"
cd $A
mkdir -p runs/d1/$1
rm -f runs/d1/$1/STOP
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$2 PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 nohup "$PY" scripts/play.py --run runs/d1/$1 --minutes ${4:-90} --envs 24 --shards 8 --episode-ticks 4500 --seed $3 --buttons A,B,Z,C_LEFT,C_RIGHT --policy runs/s1/r5a/policy.pt --learn runs/d1/$1/policy.pt --task runs/t1/hud/reader.pt --drill runs/s2/spot/mario_v2.pt --gamma 0.98 --film 8 --stride 1 "${@:5}" > runs/d1/$1/stdout.log 2>&1 &
sleep 4
wmic process where "name='python.exe'" get ProcessId,CommandLine /format:csv 2>/dev/null | grep -- "--run runs/d1/$1 " | awk -F, '{print $NF}' | tr -d '\r' > runs/d1/$1/pid
echo "started $1 windows pid $(cat runs/d1/$1/pid)"
