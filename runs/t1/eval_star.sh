#!/bin/bash
# eval_star.sh <name> <policy.pt> <gpu> <on|off> [seed]: frozen evaluation, 64 episodes x 4,500 ticks, 32 envs; "on" runs System 2's plan as well (exploration ceiling), "off" the network alone
A=/c/Users/Asav/source/repos/agent
PY="/c/Program Files/Python310/python.exe"
cd $A
mkdir -p runs/t1/ev/$1
EXTRA=""
[ "$4" = "on" ] && EXTRA="--task runs/t1/hud/reader.pt --coin 0.1 --plan runs/t1/plan_chomp.json"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$3 PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 nohup "$PY" scripts/play.py --run runs/t1/ev/$1 --minutes 55 --envs 32 --shards 8 --episode-ticks 4500 --episodes 64 --seed ${5:-9300} --buttons A,B,Z,C_LEFT,C_RIGHT --policy $2 $EXTRA --film 8 --stride 5 > runs/t1/ev/$1/stdout.log 2>&1 &
sleep 3
wmic process where "name='python.exe'" get ProcessId,CommandLine /format:csv 2>/dev/null | grep -- "--run runs/t1/ev/$1 " | awk -F, '{print $NF}' | tr -d '\r' > runs/t1/ev/$1/pid
echo "started ev/$1 windows pid $(cat runs/t1/ev/$1/pid)"
