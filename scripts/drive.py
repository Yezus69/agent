import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("KMP_BLOCKTIME", "0")
HEADS = "/home/yezus/agent/runs/motor/labels"


class Route:
    def __init__(self, run, n):
        self.run, self.best, self.trace, self.t = Path(run), np.zeros(n, int), [], 0

    def stage(self, tel, i):
        lv, x, z = int(tel["level"][i]), float(tel["x"][i]), float(tel["z"][i])
        if lv == 9:
            return 5 if math.hypot(x - 260, z - 1920) < 600 else 4
        if lv == 6:
            return 3 if math.hypot(x + 3122, z + 793) < 1500 or x < -3000 else 2
        return int(lv == 16 and math.hypot(x, z + 3155) < 1200)

    def __call__(self, tel, d, has, goal, foot3):
        s = np.array([self.stage(tel, i) for i in range(len(self.best))])
        self.best = np.maximum(self.best, s)
        if self.t % 50 == 0:
            self.trace.append(s.tolist())
            self.save()
        self.t += 1

    def save(self):
        json.dump({"tick": self.t, "best": self.best.tolist(), "trace": self.trace}, open(self.run / "route.tmp", "w"))
        os.replace(self.run / "route.tmp", self.run / "route.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--envs", type=int, default=6)
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokens", default="/home/yezus/agent/runs/n5/start.pt")
    ap.add_argument("--heads", default=HEADS)
    ap.add_argument("--point", type=int, default=1)
    ap.add_argument("--objective", default="Behind Chain Chomp's Gate: in Bob-omb Battlefield, ground-pound Chain Chomp's post three times to open the gate and get the star.")
    ap.add_argument("--learn", type=int, default=0)
    ap.add_argument("--still", type=int, default=0, help="hold the neutral pad while a System 2 answer is pending and no goal is held")
    ap.add_argument("--resume", type=int, default=1, help="load the online-learned dynamics from <run>/dyn.pt if present")
    ap.add_argument("--film", type=int, default=6)
    a = ap.parse_args()
    from couch.adapter.fleet import make
    from couch.agent.motor import Dyn, Flow, Foot, Labels, Learner
    from couch.agent.play import drive
    from couch.agent.replay import Tokens
    from couch.agent.review import Pointer
    from couch.agent.s2 import S2
    from couch.configs import load
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    (run / "STOP").unlink(missing_ok=True)
    cfg = load("sm64")
    buttons = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
    env = make(a.envs, run / "sims", a.seed, shards=min(8, a.envs), buttons=buttons, gpus=(0,))
    s2 = route = None
    try:
        tokens = Tokens().to(dev)
        tokens.load_state_dict({k[7:]: v for k, v in torch.load(a.tokens, map_location="cpu", weights_only=False)["net"].items() if k.startswith("tokens.")})
        foot, flow, dyn = Foot().to(dev).eval(), Flow(env.factors).to(dev).eval(), Dyn(env.factors).to(dev).eval()
        foot.load_state_dict(torch.load(f"{a.heads}/foot/foot_head.pt", map_location=dev))
        flow.load_state_dict(torch.load(f"{a.heads}/flow/flow_head.pt", map_location=dev))
        dyn.load_state_dict(torch.load(f"{a.heads}/dyn2/f2_full.pt", map_location=dev))
        if a.resume and (run / "dyn.pt").exists():
            dyn.load_state_dict(torch.load(run / "dyn.pt", map_location=dev)["dyn"])
        pointer = None
        if a.point:
            s2 = S2(model="gpt-6.1-sol", effort="medium", workers=8, timeout=120.0, log=str(run / "s2_raw.jsonl"))
            pointer = Pointer(s2, cfg["brief"].strip(), a.objective, a.envs, buttons[:-1], env.frame_hw)
        labels = learner = None
        if a.learn:
            labels = Labels(a.envs, env.factors, dev)
            learner = Learner(dyn, labels, range(a.envs))
        route = Route(run, a.envs)
        out = drive(env, run, a.minutes, tokens, foot, flow, dyn, pointer, labels, learner, seed=a.seed, film=a.film, hz=a.hz, watch=route, save=run / "dyn.pt" if a.learn else None, still=bool(a.still))
        if pointer is not None:
            json.dump(pointer.answers, open(run / "answers.json", "w"))
        json.dump(out | {"best_stage": route.best.tolist()}, open(run / "meta.json", "w"), indent=1)
        print(json.dumps(out | {"best_stage": route.best.tolist()}), flush=True)
    finally:
        if route is not None:
            route.save()
        env.close()
        if s2 is not None:
            s2.close()


if __name__ == "__main__":
    main()
