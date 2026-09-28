cd /c/Users/Asav/source/repos/agent
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. HF_HUB_OFFLINE=1 PYTHONUTF8=1
"/c/Program Files/Python310/python.exe" scripts/play.py --run runs/d1/smoke --minutes 7 --envs 8 --shards 4 --policy runs/s1/r5a/policy.pt --task runs/t1/hud/reader.pt --drill runs/s2/spot/mario_v2.pt --learn runs/d1/smoke/policy.pt --episode-ticks 4500 --film 2 --stride 1 --gamma 0.98 --seed 13001 --buttons A,B,Z,C_LEFT,C_RIGHT > runs/d1/smoke.log 2>&1
