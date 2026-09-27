#!/bin/bash
A=/c/Users/Asav/source/repos/agent
PY="/c/Program Files/Python310/python.exe"
cd $A
STAR=${STAR:-runs/s2/spot/star_v1.pt}
run() {
  name=$1; gpu=$2; seed=$3; shift 3
  mkdir -p runs/s2/$name
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 "$PY" scripts/play.py --run runs/s2/$name --minutes 300 --episodes 96 --envs 24 --shards 6 --episode-ticks 6000 --no-stagger --seed $seed --buttons A,B,Z,C_LEFT,C_RIGHT --policy runs/s1/r5a/policy.pt --exe binaries/v2/sm64.us.strict.exe --film 8 --stride 1 --skill runs/s2/spot/post_v3c.pt,runs/s2/spot/mario_v2.pt,runs/s1/probes/chomp.pt,$STAR --point "$@" > runs/s2/$name/stdout.log 2>&1
  echo "$(date +%H:%M) $name exit $?" >> runs/s2/k27_chain.log
}
run k27a 1 10011 --runup 2 --gone 30 --dj &
sleep 60
run k27b 2 10012 --runup 2 --gone 30 --dj &
wait
"$PY" runs/s2/score_post.py runs/s2/k27a runs/s2/k27b >> runs/s2/k27_chain.log 2>&1
echo "$(date +%H:%M) done" >> runs/s2/k27_chain.log
