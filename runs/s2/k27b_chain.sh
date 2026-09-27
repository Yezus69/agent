#!/bin/bash
A=/c/Users/Asav/source/repos/agent
PY="/c/Program Files/Python310/python.exe"
cd $A
mkdir -p runs/s2/k27b
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 "$PY" scripts/play.py --run runs/s2/k27b --minutes 300 --episodes 96 --envs 24 --shards 6 --episode-ticks 6000 --no-stagger --seed 10012 --buttons A,B,Z,C_LEFT,C_RIGHT --policy runs/s1/r5a/policy.pt --exe binaries/v2/sm64.us.strict.exe --film 8 --stride 1 --skill runs/s2/spot/post_v3c.pt,runs/s2/spot/mario_v2.pt,runs/s1/probes/chomp.pt,runs/s2/spot/star_v1.pt --point --runup 2 --gone 30 --dj > runs/s2/k27b/stdout.log 2>&1
echo "$(date +%H:%M) k27b exit $?" >> runs/s2/k27_chain.log
