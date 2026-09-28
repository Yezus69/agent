#!/bin/bash
# FM4: reused b1+b2 + b3 + b4 + b5 (act attempts oversampled), 30 epochs; then act-attempt and goal-query tables vs FM3
A=/c/Users/Asav/source/repos/agent
cd $A
export PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
until grep -q "assembled" runs/s3/fm4/prebuild_b4.log && grep -q "^done" runs/s3/fm4/b3/run.log; do sleep 15; done
echo "fit $(date)"
H=c2_e2,p2_e20,p2_e21,p2_e22,p2_e23
for r in b3 b4 b5; do H=$H,${r}_e20,${r}_e21,${r}_e22,${r}_e23; done
"/c/Program Files/Python310/python.exe" scripts/forward.py --cache "runs/s3/cache/b4_*.npz" --out runs/s3/fm4/forward.pt --reuse runs/fm3/forward.data.npz,runs/s3/fm4/b3/forward.data.npz,runs/s3/fm4/b5.data.npz --base runs/fm3/forward.pt --held $H --act 40 > runs/s3/fm4/fit.log 2>&1
echo "tables $(date)"
"/c/Program Files/Python310/python.exe" runs/s3/fm4/attempts.py runs/s3/fm4/attempts.json fm4=runs/s3/fm4/forward.pt,fm3=runs/fm3/forward.pt,fm4b3=runs/s3/fm4/b3/forward.pt,fm4shuf=runs/s3/fm4/shuffled.pt $(ls runs/s3/cache/b[345]_e2[0-3]_*.npz) > runs/s3/fm4/attempts.log 2>&1
"/c/Program Files/Python310/python.exe" runs/s3/fm4/goals.py runs/s3/fm4/forward.pt runs/s3/fm4/shuffled.pt runs/fm3/forward.pt runs/s3/fm4/goals.json held_b2,held_b3,held_b4 > runs/s3/fm4/goals.log 2>&1
echo "done $(date)"
