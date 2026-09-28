#!/bin/bash
A=/c/Users/Asav/source/repos/agent
cd $A
while tasklist //FI "PID eq $(cat runs/s3/b3/pid)" 2>/dev/null | grep -q python; do sleep 15; done
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 PYTHONPATH=$A/../agent-run HF_HUB_OFFLINE=1 PYTHONUTF8=1 nohup "/c/Program Files/Python310/python.exe" ../agent-run/scripts/play.py --run runs/s3/b5 --minutes 40 --envs 24 --shards 8 --episode-ticks 4500 --seed 19003 --buttons A,B,Z,C_LEFT,C_RIGHT --policy runs/s1/r5a/policy.pt --task runs/t1/hud/reader.pt --drill runs/s2/spot/mario_v2.pt --no-self-goals --sight runs/s3/sight_chomp.json --mpc runs/fm3/forward.pt --land 20 --explore-act 0.3 --exe binaries/v2/sm64.us.strict.exe --film 24 --stride 1 > runs/s3/b5/stdout.log 2>&1 &
sleep 8
wmic process where "name='python.exe'" get ProcessId,CommandLine /format:csv 2>/dev/null | grep -- "--run runs/s3/b5 " | awk -F, '{print $NF}' | tr -d '\r' | head -1 > runs/s3/b5/pid
echo "b5 started $(date) pid $(cat runs/s3/b5/pid)"
