#!/bin/bash
# dev.sh <name> <gpu> <seed> <minutes> [extra...]: frozen r5a + drill goals only from System 1's sight / System 2, executed by the planner; code from the pinned worktree ../agent-run
A=/c/Users/Asav/source/repos/agent
cd $A
mkdir -p runs/s3/$1
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$2 PYTHONPATH=$A/../agent-run HF_HUB_OFFLINE=1 PYTHONUTF8=1 nohup "/c/Program Files/Python310/python.exe" ../agent-run/scripts/play.py --run runs/s3/$1 --minutes $4 --envs 24 --shards 8 --episode-ticks 6000 --seed $3 --buttons A,B,Z,C_LEFT,C_RIGHT --policy runs/s1/r5a/policy.pt --task runs/t1/hud/reader.pt --drill runs/s2/spot/mario_v2.pt --no-self-goals --exe binaries/v2/sm64.us.strict.exe --film 8 --stride 2 "${@:5}" > runs/s3/$1/stdout.log 2>&1 &
sleep 5
wmic process where "name='python.exe'" get ProcessId,CommandLine /format:csv 2>/dev/null | grep -- "--run runs/s3/$1 " | awk -F, '{print $NF}' | tr -d '\r' | head -1 > runs/s3/$1/pid
echo "started $1 pid $(cat runs/s3/$1/pid)"
