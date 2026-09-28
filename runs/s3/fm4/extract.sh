#!/bin/bash
# extract.sh <run> <gpu> <procs> <pidfile>: wait for the collection's pid to exit, then extract its films into runs/s3/cache with <procs> workers claiming files by lock
A=/c/Users/Asav/source/repos/agent
cd $A
export PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$2
until ! tasklist //FI "PID eq $(cat $4)" 2>/dev/null | grep -q python; do sleep 20; done
echo "extract $1 $(date)"
for j in $(seq 1 $3); do
  "/c/Program Files/Python310/python.exe" runs/s3/fm4/extract.py $1 runs/s3/cache > runs/s3/fm4/extract_$(basename $1)_$j.log 2>&1 &
  sleep 20
done
wait
echo "extracted $1 $(date)"
