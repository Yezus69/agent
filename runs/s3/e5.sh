#!/bin/bash
# e5.sh <arm> <gpu> <fm> [extra...]: frozen evaluation of the Chain Chomp star through the general loop; seed 17001, 48 x 6,000-tick episodes, 24 envs
A=/c/Users/Asav/source/repos/agent
cd $A
mkdir -p runs/s3/e5/$1
common="--minutes 150 --episodes 48 --envs 24 --shards 8 --episode-ticks 6000 --seed 17001 --buttons A,B,Z,C_LEFT,C_RIGHT --exe binaries/v2/sm64.us.strict.exe --film 8 --stride 2"
case $1 in
  base) args="--policy runs/s1/r5a/policy.pt" ;;
  s2off) args="--policy runs/s1/r5a/policy.pt --task runs/t1/hud/reader.pt --drill runs/s2/spot/mario_v2.pt --no-self-goals --sight runs/s3/sight_chomp.json --mpc $3 --land 20" ;;
  decoy) args="--policy runs/s1/r5a/policy.pt --task runs/t1/hud/reader.pt --drill runs/s2/spot/mario_v2.pt --no-self-goals --sight runs/s3/sight_chomp.json --mpc $3 --land 20 --shuffle-goals" ;;
  s2on) args="--policy runs/s1/r5a/policy.pt --task runs/t1/hud/reader.pt --drill runs/s2/spot/mario_v2.pt --no-self-goals --sight runs/s3/sight_chomp.json --mpc $3 --land 20 --director runs/s3/task_chomp_luna.txt --verify" ;;
esac
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$2 PYTHONPATH=$A/../agent-run HF_HUB_OFFLINE=1 PYTHONUTF8=1 "/c/Program Files/Python310/python.exe" ../agent-run/scripts/play.py --run runs/s3/e5/$1 $common $args "${@:4}" > runs/s3/e5/$1.log 2>&1
