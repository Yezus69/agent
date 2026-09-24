#!/bin/bash
# usage: scripts/loop.sh <run> <nav.pt> <every-seconds> <gpu> <extra runs...>
RUN=$1; NAV=$2; EVERY=$3; GPU=$4; shift 4
PY="/c/Program Files/Python310/python.exe"
cd /c/Users/Asav/source/repos/agent
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=. HF_HUB_OFFLINE=1
mkdir -p $RUN/mind
while [ ! -e $RUN/STOP ]; do
  "$PY" scripts/graph.py --nav $NAV --runs $RUN "$@" --out $RUN/mind/graph_next.pt >> $RUN/graph.log 2>&1 && mv -f $RUN/mind/graph_next.pt $RUN/mind/graph.pt && mv -f $RUN/mind/graph_next_evalpos.npy $RUN/mind/graph_evalpos.npy
  cp $RUN/mind/graph.pt $RUN/mind/graph_$(date +%H%M).pt
  sleep $EVERY
done
