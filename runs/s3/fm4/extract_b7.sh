#!/bin/bash
A=/c/Users/Asav/source/repos/agent
cd $A
until [ -s runs/s3/b7/pid ]; do sleep 20; done
until ! tasklist //FI "PID eq $(cat runs/s3/b7/pid)" 2>/dev/null | grep -q python; do sleep 20; done
g=1
nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 1 | grep -q . && g=2
echo "gpu $g"
bash runs/s3/fm4/extract.sh runs/s3/b7 $g 2 runs/s3/b7/pid
