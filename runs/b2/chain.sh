#!/bin/bash
# after E4 v2: planner-driven collection (both GPUs, 40 min, bounded), extraction, distillation into the one network, offline goal test
A=/c/Users/Asav/source/repos/agent
cd $A
export PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
until [ -f runs/d1/e4/result2.jsonl ]; do sleep 30; done
until ! tasklist 2>/dev/null | grep -qi sm64; do sleep 10; done
echo "collect $(date)"
bash runs/b2/collect.sh p1 1 15001 40; bash runs/b2/collect.sh p2 2 15002 40
sleep 60
until ! tasklist //FI "PID eq $(cat runs/b2/p1/pid)" 2>/dev/null | grep -q python && ! tasklist //FI "PID eq $(cat runs/b2/p2/pid)" 2>/dev/null | grep -q python; do sleep 30; done
until ! tasklist 2>/dev/null | grep -qi sm64; do sleep 10; done
echo "extract $(date)"
CUDA_VISIBLE_DEVICES=1 "/c/Program Files/Python310/python.exe" scripts/hindsight.py extract runs/b2/p1 --out runs/b2/cache > runs/b2/extract1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 "/c/Program Files/Python310/python.exe" scripts/hindsight.py extract runs/b2/p2 --out runs/b2/cache > runs/b2/extract2.log 2>&1 &
wait
echo "distill $(date)"
mkdir -p runs/b2/d2
CUDA_VISIBLE_DEVICES=1 "/c/Program Files/Python310/python.exe" scripts/hindsight.py distill --cache runs/b2/cache --out runs/b2/d2/policy.pt --held p2_e2 --steps 2000 > runs/b2/d2/distill.log 2>&1
echo "done $(date)"
