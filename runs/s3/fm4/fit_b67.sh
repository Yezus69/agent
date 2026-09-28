#!/bin/bash
# FM4 + b6/b7 (post practice after the Sight fix), 20 epochs; act-attempt table vs FM4 and FM3
A=/c/Users/Asav/source/repos/agent
cd $A
export PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
until grep -q "assembled" runs/s3/fm4/prebuild_b6.log && grep -q "assembled" runs/s3/fm4/prebuild_b7.log && grep -q "^done" runs/s3/fm4/run.log; do sleep 15; done
echo "fit $(date)"
mkdir -p runs/s3/fm4/b67
ln -f runs/s3/fm4/b6.data.npz runs/s3/fm4/b67/forward.data.npz
H=c2_e2,p2_e20,p2_e21,p2_e22,p2_e23
for r in b3 b4 b5 b6 b7; do H=$H,${r}_e20,${r}_e21,${r}_e22,${r}_e23; done
"/c/Program Files/Python310/python.exe" scripts/forward.py --cache "runs/s3/cache/b6_*.npz" --out runs/s3/fm4/b67/forward.pt --reuse runs/fm3/forward.data.npz,runs/s3/fm4/b3/forward.data.npz,runs/s3/fm4/forward.data.npz,runs/s3/fm4/b5.data.npz,runs/s3/fm4/b7.data.npz --base runs/fm3/forward.pt --held $H --act 40 --epochs 20 > runs/s3/fm4/b67/fit.log 2>&1
echo "tables $(date)"
"/c/Program Files/Python310/python.exe" runs/s3/fm4/attempts.py runs/s3/fm4/b67/attempts.json fm4b67=runs/s3/fm4/b67/forward.pt,fm4=runs/s3/fm4/forward.pt,fm3=runs/fm3/forward.pt,fm4b67shuf=runs/s3/fm4/b67/shuffled.pt $(ls runs/s3/cache/b[34567]_e2[0-3]_*.npz) > runs/s3/fm4/b67/attempts.log 2>&1
echo "done $(date)"
