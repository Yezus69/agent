#!/bin/bash
A=/c/Users/Asav/source/repos/agent
PY="/c/Program Files/Python310/python.exe"
cd $A
run() {
  name=$1; gpu=$2; seed=$3; shift 3
  mkdir -p runs/s2/ab/$name
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$A HF_HUB_OFFLINE=1 PYTHONUTF8=1 "$PY" scripts/play.py --run runs/s2/ab/$name --minutes 300 --episodes 96 --envs 24 --shards 6 --episode-ticks 6000 --no-stagger --seed $seed --buttons A,B,Z,C_LEFT,C_RIGHT --policy runs/s1/r5a/policy.pt --exe binaries/v2/sm64.us.strict.exe --film 0 --stride 1 --skill runs/s2/spot/post_v3c.pt,runs/s2/spot/mario_v2.pt,runs/s1/probes/chomp.pt,runs/s2/spot/star_v1.pt --point --runup 2 --gone 30 --dj --search --size 33000 "$@" > runs/s2/ab/$name/stdout.log 2>&1
  echo "$(date +%H:%M) $name exit $? free $(df -h /c | tail -1 | awk '{print $4}')" >> runs/s2/ab/chain.log
  rm -rf runs/s2/ab/$name/episodes
}
mkdir -p runs/s2/ab
for s in 10031 10032 10033 10034 10035 10036 10037 10038 10039 10040; do
  [ -f runs/s2/ab/STOP ] && break
  run base_$s 2 $s &
  sleep 30
  run gate_$s 1 $s --gate 35 &
  wait
done
echo "$(date +%H:%M) done" >> runs/s2/ab/chain.log
