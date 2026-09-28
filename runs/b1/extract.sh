#!/bin/bash
A=/c/Users/Asav/source/repos/agent
cd $A
export PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=1 "/c/Program Files/Python310/python.exe" scripts/hindsight.py extract runs/b1/c1 runs/d1/d1b runs/s1/ev/r5a --out runs/b1/cache > runs/b1/extract1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 "/c/Program Files/Python310/python.exe" scripts/hindsight.py extract runs/b1/c2 runs/d1/d1c --out runs/b1/cache > runs/b1/extract2.log 2>&1 &
wait
echo "extracted $(date)"
