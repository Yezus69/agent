import cProfile, pstats, sys, time
import numpy as np, torch
sys.path.insert(0, ".")
from couch.agent.avatar import Avatar
from couch.agent.skill import Mount
from couch.agent.spot import Spot
n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
dev = "cuda"
m = Mount(n, Spot("runs/s2/spot/post_v3c.pt"), Spot("runs/s2/spot/mario_v2.pt"), ("A", "B", "Z", "C_LEFT", "C_RIGHT"), "runs/s2/skill_prof.jsonl",
          context=Avatar("runs/s1/probes/chomp.pt", dev), star=Spot("runs/s2/spot/star_v1.pt"), runup=2, gone=30, dj=True)
g = torch.Generator(device=dev).manual_seed(0)
P = [torch.randn(n, 300, 768, device=dev, generator=g).half() for _ in range(8)]
act = torch.zeros(n, 6, dtype=torch.long, device=dev)
frames = np.zeros((n, 240, 320, 3), np.uint8)
d = np.zeros(n, bool)
m.mode[: n // 2] = 5
def run(k):
    for t in range(k):
        m.mode[: n // 2] = 5
        m(act, P[t % 8], d, frames)
    torch.cuda.synchronize()
run(20)
t0 = time.perf_counter(); run(200); print("ms per call", round((time.perf_counter() - t0) / 200 * 1000, 2))
pr = cProfile.Profile(); pr.enable(); run(200); pr.disable()
pstats.Stats(pr).sort_stats("cumulative").print_stats(25)
