import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

AGENT = Path("/home/yezus/agent")
sys.path.insert(0, str(AGENT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("KMP_BLOCKTIME", "0")
from couch.adapter.fleet import TELEM2, Fleet
from couch.adapter.sm64 import BUTTONS, Sm64
from couch.adapter.sm64_process import Sm64BridgeError

DIAG = AGENT / "binaries/diag/sm64.us.diag"
HEADS = AGENT / "runs/motor/labels"
WORTH = AGENT / "runs/motor/worth"
NEUTRAL = np.array([12] + [0] * 14)
FORWARD = np.array([22] + [0] * 14)
TAP_A = np.array([12, 1] + [0] * 13)
STARTS = {"summit": (2370.0, 4120.0, -3007.0), "plateau": (3800.0, 4400.0, -5000.0), "entry": None}
FAILS = (OSError, EOFError, Sm64BridgeError)


def route_class():
    spec = importlib.util.spec_from_file_location("drive_script", AGENT / "scripts/drive.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Route


class DiagFleet:
    def __init__(self, n, run_dir, seed, buttons, start, gpus=(0,)):
        self.n, self.buttons, self.start, self.seed, self.run_dir, self.gpus = n, tuple(buttons), start, seed, Path(run_dir), gpus
        self.factors = [25] + [2] * len(buttons)
        self.cols = [0] + [1 + BUTTONS.index(b) for b in buttons]
        self.fleet = Fleet(n, run_dir, seed, (320, 240), gpus, DIAG)
        self.frame_hw = self.fleet.frame_hw
        self.frames = np.zeros((n, *self.frame_hw, 3), np.uint8)
        self.tel = np.zeros(n, TELEM2)
        self.first, self.restarts, self.placed = np.ones(n, bool), 0, []
        self.each(self.place)
        self.each(self.get)

    def sim(self, i):
        return self.fleet.sims[i]

    def each(self, fn):
        return list(self.fleet.pool.map(fn, range(self.n)))

    def pads(self, i, pad, k):
        for _ in range(k):
            self.sim(i).set_pad(pad)
            self.sim(i).acks()
        self.sim(i).get_frame()
        return np.frombuffer(self.sim(i).telem, TELEM2)[0]

    def place(self, i):
        sim = self.sim(i)
        sim.get_frame()
        sim.proc.command("WARP 9 1 10")
        self.pads(i, NEUTRAL, 20)
        self.pads(i, TAP_A, 1)
        for _ in range(60):
            t = self.pads(i, NEUTRAL, 5)
            if int(t["level"]) == 9 and int(t["area"]) == 1 and int(t["action"]) != 0:
                break
        t = self.pads(i, NEUTRAL, 30)
        row = {"env": i, "entry": [float(t[c]) for c in "xyz"]}
        if self.start is not None:
            for k in range(12):
                x, z = float(t["x"]), float(t["z"])
                t = self.pads(i, FORWARD, 5)
                if abs(float(t["x"]) - x) + abs(float(t["z"]) - z) > 20:
                    break
                self.pads(i, TAP_A, 1)
                t = self.pads(i, NEUTRAL, 10)
            row["dialog_presses"] = k
            self.pads(i, NEUTRAL, 3)
            sim.get_frame()
            r = sim.proc.command("SETPOS %.1f %.1f %.1f" % self.start)
            t = self.pads(i, NEUTRAL, 20)
            row |= {"placed": [float(t[c]) for c in "xyz"], "action": int(t["action"]), "floor": r.get("floor_height")}
        self.placed.append(row)
        print(json.dumps(row), flush=True)

    def get(self, i):
        self.frames[i] = self.sim(i).get_frame().rgb
        self.tel[i] = np.frombuffer(self.sim(i).telem, TELEM2)[0]

    def reboot(self, i, error):
        print(f"env {i}: game failed ({error!r}); rebooting in place", flush=True)
        try:
            self.sim(i).close()
        except Exception:
            pass
        self.restarts += 1
        self.fleet.sims[i] = Sm64(self.run_dir / f"sim{i}", self.seed + (i << 16) + 1000 * self.restarts, DIAG, framebuffer=(320, 240), exclusive=False, gpu=self.gpus[i % len(self.gpus)])
        self.place(i)
        self.first[i] = True

    def send(self, actions):
        full = np.zeros((self.n, 15), np.int64)
        full[:, self.cols] = actions
        full[:, self.cols[1:]] *= 2

        def go(i):
            try:
                self.sim(i).set_pad(full[i])
                self.sim(i).acks()
            except FAILS as e:
                self.reboot(i, e)

        self.each(go)

    def recv(self):
        def get(i):
            try:
                self.get(i)
            except FAILS as e:
                self.reboot(i, e)
                self.get(i)

        self.each(get)
        return self.frames

    def step(self, actions):
        self.send(actions)
        return self.recv()

    def dones(self):
        d, self.first[:] = self.first.copy(), False
        return d

    def live(self):
        return np.ones(self.n, bool)

    def telem(self):
        return self.tel.copy()

    def latency_ms(self):
        return None

    def close(self):
        self.fleet.close()


class Watch:
    def __init__(self, route, run, n):
        self.route, self.run, self.n, self.tel, self.has, self.goal = route, Path(run), n, [], [], []

    def __call__(self, tel, d, has, goal, foot3):
        self.route(tel, d, has, goal, foot3)
        self.tel.append(tel.copy())
        self.has.append(has.copy())
        self.goal.append(goal.detach().cpu().numpy().copy())
        if len(self.tel) % 1200 == 0:
            self.save()

    def save(self):
        if not self.tel:
            return
        with open(self.run / "telem.tmp", "wb") as fh:
            np.savez(fh, tel=np.stack(self.tel), has=np.stack(self.has), goal=np.stack(self.goal))
        os.replace(self.run / "telem.tmp", self.run / "telem.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--start", choices=sorted(STARTS), default="summit")
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=9101)
    ap.add_argument("--dyn", default=str(WORTH / "couch4/dyn.pt"))
    ap.add_argument("--notebook", default=str(WORTH / "diag/notebook"))
    ap.add_argument("--source", default=str(WORTH / "couch1/notebook"))
    ap.add_argument("--weekly", type=int, default=95)
    a = ap.parse_args()
    from couch.agent.motor import Dyn, Flow, Foot, Head
    from couch.agent.play import drive
    from couch.agent.player import Notebook, Player
    from couch.agent.policy import grow
    from couch.agent.replay import Tokens
    from couch.agent.s2 import S2
    from couch.configs import load
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    (run / "STOP").unlink(missing_ok=True)
    book = Path(a.notebook)
    if not book.exists():
        shutil.copytree(a.source, book)
    shutil.copytree(book, run / "notebook_before", dirs_exist_ok=True)
    shutil.copy(a.dyn, run / "dyn_start.pt")
    (run / "revision.txt").write_text(subprocess.run(["git", "-C", str(AGENT), "log", "-1", "--format=%H %ci"], capture_output=True, text=True).stdout + subprocess.run(["git", "-C", str(AGENT), "status", "--short", "couch", "scripts"], capture_output=True, text=True).stdout)
    cfg = load("sm64")
    buttons = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
    env = DiagFleet(a.envs, run / "sims", a.seed, buttons, STARTS[a.start])
    json.dump(env.placed, open(run / "placed.json", "w"), indent=1)
    s2 = route = watch = None
    try:
        tokens = Tokens().to(dev)
        tokens.load_state_dict({k[7:]: v for k, v in torch.load(AGENT / "runs/n5/start.pt", map_location="cpu", weights_only=False)["net"].items() if k.startswith("tokens.")})
        foot, flow, dyn = Foot().to(dev).eval(), Flow(env.factors).to(dev).eval(), Dyn(env.factors).to(dev).eval()
        foot.load_state_dict(torch.load(HEADS / "foot/foot_head.pt", map_location=dev))
        flow.load_state_dict(torch.load(HEADS / "flow/flow_head.pt", map_location=dev))
        sd = torch.load(run / "dyn_start.pt", map_location=dev)
        dyn.load_state_dict(grow(dyn.state_dict(), sd.get("dyn", sd)), strict=False)
        reflex = Head().to(dev).eval()
        sd = torch.load(AGENT / "runs/motor/propose/head_final.pt", map_location=dev)
        reflex.load_state_dict(sd.get("state", sd))
        s2 = S2(model="gpt-6.1-sol", effort="medium", workers=min(12, a.envs + 1), timeout=120.0, log=str(run / "s2_raw.jsonl"), max_weekly=99)
        pointer = Player(s2, cfg["brief"].strip(), a.envs, buttons, env.factors, Notebook(book), env.frame_hw, reflect=600.0, hz=10.0, head=reflex, models=(("gpt-6.1-sol", a.weekly), ("gpt-6-luna", 99)))
        route = route_class()(run, a.envs)
        watch = Watch(route, run, a.envs)
        out = drive(env, run, a.minutes, tokens, foot, flow, dyn, pointer, None, None, seed=a.seed, film=a.envs, hz=10.0, watch=watch, still=True)
        json.dump(pointer.answers, open(run / "answers.json", "w"), default=str)
        res = out | {"stars": route.stars.tolist(), "star_events": route.events, "died": route.died.tolist(), "best_stage": route.best.tolist(), "restarts": env.restarts}
        json.dump(res, open(run / "meta.json", "w"), indent=1)
        print(json.dumps(res), flush=True)
    finally:
        if route is not None:
            route.save()
        if watch is not None:
            watch.save()
        env.close()
        if s2 is not None:
            s2.close()


if __name__ == "__main__":
    main()
