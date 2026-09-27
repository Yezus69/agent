#!/bin/bash
A=/c/Users/Asav/source/repos/agent
PY="/c/Program Files/Python310/python.exe"
cd $A
mkdir -p runs/s2/cal1
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 "$PY" scripts/play.py --run runs/s2/cal1 --realtime --envs 16 --minutes 150 --episodes 192 --episode-ticks 6000 --seed 10021 --buttons A,B,Z,C_LEFT,C_RIGHT --policy runs/s1/r5a/policy.pt --exe binaries/v2/sm64.us.strict.exe --film 4 --stride 1 --skill runs/s2/spot/post_v3c.pt,runs/s2/spot/mario_v2.pt,runs/s1/probes/chomp.pt,runs/s2/spot/star_v1.pt --point --runup 2 --gone 30 --dj --search --size 33000 --lead-arms 3.5,4,4.5,5 > runs/s2/cal1/stdout.log 2>&1
echo "$(date +%H:%M) cal1 exit $?" >> runs/s2/cal1/chain.log
