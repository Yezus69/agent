#!/bin/bash
# D5: gated distillation (as D4) on b2 + b3 planner windows, held out p2_e2*, b3_e2*; then per-set held-out evaluation vs D4
A=/c/Users/Asav/source/repos/agent
cd $A
export PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
until grep -q "extracted" runs/s3/fm4/extract_b3.log && ! ls runs/s3/cache/b3_*.lock >/dev/null 2>&1; do sleep 15; done
echo "distill $(date)"
"/c/Program Files/Python310/python.exe" scripts/hindsight.py distill --cache "runs/b2/cache,runs/s3/cache/b3_*.npz" --out runs/s3/d5/policy.pt --held p2_e2,b3_e2 --steps 2000 > runs/s3/d5/distill.log 2>&1
echo "eval $(date)"
"/c/Program Files/Python310/python.exe" runs/s3/d5/eval.py runs/s3/d5/eval.json d4=runs/b2/d4/policy.pt,d5=runs/s3/d5/policy.pt b2_held,b3_held > runs/s3/d5/eval.log 2>&1
echo "done $(date)"
