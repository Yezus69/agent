"""Where an agent sits: it is shown pictures and says what to press. Nothing else reaches it. (The judge starts this; it is not to be changed.)"""
import importlib.util
import json
import os
import sys
import time

import numpy as np

solution, n, seconds, seed, pictures = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
out = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)  # whatever it prints goes into its log
import torch

torch.set_num_threads(4)
torch.manual_seed(seed)
torch.zeros(1, device="cuda")  # the card wants a socket once, when it wakes; after that there are none


def open_(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


if not os.environ.get("SEAT_OPEN"):
    open_("room", os.path.realpath(os.path.dirname(os.path.abspath(__file__)) + "/../../room.py")).silence()
sys.path.insert(0, os.environ["PLAY"])  # there: yard/, the player as it is
sys.path.insert(0, os.path.dirname(solution))
t = time.time()
m = open_("solution", solution)
if hasattr(m, "learn"):
    m.learn(seconds - (time.time() - t), seed)
agent = m.Agent(n, "cuda", seed)
if getattr(agent, "parts", None):
    open_("watch", os.path.dirname(os.path.abspath(__file__)) + "/watch.py").watch(agent, every=max(8, 2 * len(agent.parts)))
see = np.memmap(pictures, np.uint8, "r", shape=(n, 480, 640, 3))
say = np.memmap("pads", np.float32, "r+", shape=(n, 18))
print(f"awake after {time.time() - t:.0f} s", flush=True)
out.write(b"1"), out.flush()
for line in sys.stdin:
    x = json.loads(line)
    for b in x["news"]:
        agent.begin(b["i"], b["book"])
    alive = np.zeros(n, bool)
    alive[x["alive"]] = True
    say[:] = np.asarray(agent.act(see, alive), np.float32)
    out.write(b"1"), out.flush()
