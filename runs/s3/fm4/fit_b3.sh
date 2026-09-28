#!/bin/bash
# FM4 on b1+b2 (reused FM3 samples) + b3 (act attempts oversampled); then goal-query and act-attempt tables vs FM3
A=/c/Users/Asav/source/repos/agent
cd $A
export PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
until grep -q "assembled" runs/s3/fm4/prebuild_b3.log; do sleep 15; done
until grep -q "^eval\|^done" runs/s3/d5/run.log; do sleep 15; done
echo "fit $(date)"
"/c/Program Files/Python310/python.exe" scripts/forward.py --cache "runs/s3/cache/b3_*.npz" --out runs/s3/fm4/b3/forward.pt --reuse runs/fm3/forward.data.npz --base runs/fm3/forward.pt --held c2_e2,p2_e20,p2_e21,p2_e22,p2_e23,b3_e20,b3_e21,b3_e22,b3_e23 --act 40 > runs/s3/fm4/b3/fit.log 2>&1
echo "tables $(date)"
"/c/Program Files/Python310/python.exe" runs/s3/fm4/attempts.py runs/s3/fm4/b3/attempts.json fm4=runs/s3/fm4/b3/forward.pt,fm3=runs/fm3/forward.pt,fm4shuf=runs/s3/fm4/b3/shuffled.pt $(ls runs/s3/cache/b3_e2[0-3]_*.npz) > runs/s3/fm4/b3/attempts.log 2>&1
"/c/Program Files/Python310/python.exe" runs/s3/fm4/goals.py runs/s3/fm4/b3/forward.pt runs/s3/fm4/b3/shuffled.pt runs/fm3/forward.pt runs/s3/fm4/b3/goals.json held_b2,held_b3 > runs/s3/fm4/b3/goals.log 2>&1
echo "done $(date)"
