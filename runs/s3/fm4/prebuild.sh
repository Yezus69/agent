#!/bin/bash
# prebuild.sh <prefix> <workers> <out> <held>: once the run's extraction starts, build forward-model samples per extracted file, then assemble
A=/c/Users/Asav/source/repos/agent
cd $A
export PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 CUDA_VISIBLE_DEVICES=
until grep -q "^extract " runs/s3/fm4/extract_$1.log 2>/dev/null; do sleep 20; done
"/c/Program Files/Python310/python.exe" runs/s3/fm4/prebuild.py $1 runs/s3/fm4/extract_$1.log $2 $3 $4
