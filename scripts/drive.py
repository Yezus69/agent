import argparse
import importlib
import importlib.util
import inspect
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
CAMERA = ("C_LEFT", "C_RIGHT", "C_UP", "C_DOWN")


class Route:
    def __init__(self, run, n):
        self.run, self.best, self.clean, self.died, self.trace, self.t = Path(run), np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool), [], 0
        self.stars, self.events, self.rows, self.remap = np.zeros(n, int), [], [], None
        self.hp, self.oracle, self.pay = np.full(n, -1), None, None
        (self.run / "telem").mkdir(parents=True, exist_ok=True)
        if (self.run / "route.json").exists():
            state = json.loads((self.run / "route.json").read_text())
            if len(state["best"]) != n:
                raise ValueError("route resume body count changed")
            self.t, self.trace, self.events = state["tick"], state["trace"], state["star_events"]
            self.best, self.clean, self.died, self.stars = (np.asarray(state[k]) for k in ("best", "before_death", "died", "stars"))

    def stage(self, tel, i):
        lv, x, z = int(tel["level"][i]), float(tel["x"][i]), float(tel["z"][i])
        if lv == 9:
            return 5 if math.hypot(x - 260, z - 1920) < 600 else 4
        if lv == 6:
            return 3 if math.hypot(x + 3122, z + 793) < 1500 or x < -3000 else 2
        return int(lv == 16 and math.hypot(x, z + 3155) < 1200)

    def __call__(self, tel, d, has, goal, foot3):
        s = np.array([self.stage(tel, i) for i in range(len(self.best))])
        hp = tel["health"].astype(int)
        self.died |= (self.hp >= 0x100) & (hp < 0x100) & (tel["action"] != 0)
        self.hp = hp
        st = tel["stars"].astype(int)
        for i in np.flatnonzero(st > self.stars):
            self.events.append({"env": int(i), "tick": int(self.t), "stars": int(st[i])})
        self.stars = np.maximum(self.stars, st)
        self.best = np.maximum(self.best, s)
        self.clean = np.where(self.died, self.clean, np.maximum(self.clean, s))
        self.k0 = self.t if not self.rows else self.k0
        self.rows.append((tel["level"].astype(np.int16), np.stack([tel["x"], tel["y"], tel["z"]], 1).astype(np.float32), tel["health"].astype(np.int16), tel["action"].astype(np.uint32), st.astype(np.int16), np.array(has, bool),
                          *((tel["cam"].astype(np.float32), tel["focus"].astype(np.float32)) if "cam" in tel.dtype.names else (np.zeros((len(st), 3), np.float32),) * 2), goal.detach().cpu().numpy().astype(np.float32)))
        if len(self.rows) >= 600:
            self.flush()
        if self.t % 50 == 0:
            self.trace.append(s.tolist())
            self.save()
        if self.oracle is not None:
            for i, onset, success in self.oracle.step(self.t, tel):
                self.pay(i, onset, success)
        self.t += 1

    def flush(self):
        if self.rows:
            np.savez(self.run / "telem" / f"t{self.k0:08d}.npz", **{c: np.stack([r[j] for r in self.rows]) for j, c in enumerate(("level", "pos", "health", "action", "stars", "has", "cam", "focus", "goal"))})
            self.rows = []

    def save(self):
        json.dump({"tick": self.t, "best": self.best.tolist(), "before_death": self.clean.tolist(), "died": self.died.tolist(), "stars": self.stars.tolist(), "star_events": self.events, "trace": self.trace} | ({"map": self.remap.maps.tolist()} if self.remap is not None else {}), open(self.run / "route.tmp", "w"))
        os.replace(self.run / "route.tmp", self.run / "route.json")


HUD_COLS = ("dark", "lives", "coins", "stars")


class Hud:
    def __init__(self, reader, harm, n, dev, lives=""):
        from couch.agent.hud import Reader
        spec = importlib.util.spec_from_file_location("harm_sense", Path(harm).with_name("harm.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.net, self.reader, self.lives = mod.load(harm, dev), Reader(reader, dev), Reader(lives, dev) if lives else None
        self.ring = mod.Ring(self.net, n, dev)
        self.stable, self.cand, self.same, self.risk, self.t, self.back = np.full(n, -1), np.full(n, -1), np.zeros(n, int), np.full(n, -10 ** 9), 0, 29

    @torch.no_grad()
    def read(self, frames, fr, band):
        from couch.agent.hud import SLOTS, split, value
        p = split(self.reader.head(fr))
        v = {k: np.array([value(x) for x in p[k].argmax(-1).cpu().numpy()]) for k in SLOTS}
        if self.lives is not None:
            v["lives"] = np.array([value(x) for x in split(self.lives.head(fr))["lives"].argmax(-1).cpu().numpy()])
        hp = p["health"].argmax(-1).cpu().numpy()
        lum = frames[:, ::4, ::4].reshape(len(frames), -1).mean(1)
        dark = (lum < 24) | (lum > 250)
        meter = np.where(dark, 255, band.argmax(1).cpu().numpy())
        hud = np.stack([np.where(dark, -1, meter), v["lives"], v["coins"], v["stars"]], 1).astype(np.int16)
        count = np.where(dark[:, None], -1, np.stack([v["coins"], v["stars"], v["lives"], np.where(hp == 9, -1, hp)], 1)).astype(np.int16)
        return hud, meter.astype(np.uint8), count, dark

    def __call__(self, frames, fr, tok, d):
        band = self.ring.step(fr, tok, torch.as_tensor(d, device=fr.device))[4]
        hud, meter, count, dark = self.read(frames, fr, band)
        lives, self.t = hud[:, 1].astype(int), self.t + 1
        self.risk = np.where(dark | (meter == 6), self.t, self.risk)
        self.same = np.where(lives == self.cand, self.same + 1, 1)
        self.cand = lives
        ok = (self.same >= 30) & (lives >= 0)
        died = ok & (self.stable >= 0) & (lives < self.stable) & (self.t - self.risk <= 400) & ~d
        self.stable = np.where(d, -1, np.where(ok, lives, self.stable))
        return hud, meter, count, died

    @torch.no_grad()
    def once(self, frames, fr, tok):
        return self.read(frames, fr, self.net.lin("band", self.net.frame(tok)))[0]


def learn(a, env, run, cfg, buttons):
    from couch.agent.motor import Flow, Foot, Store
    from couch.agent.play import Keys, Library, Plan, live
    from couch.agent.player import BASE, Commander, Notebook
    from couch.agent.replay import Tokens
    from couch.agent.s2 import S2, Local
    dev, s2, route, judge = torch.device(a.device), None, Route(run, a.envs), None
    try:
        tokens = Tokens().to(dev)
        tokens.load_state_dict({k[7:]: v for k, v in torch.load(a.tokens, map_location="cpu", weights_only=False)["net"].items() if k.startswith("tokens.")})
        foot = Foot().to(dev).eval()
        foot.load_state_dict(torch.load(f"{a.heads}/foot/foot_head.pt", map_location=dev))
        flow = Flow(env.factors).to(dev).eval()
        flow.load_state_dict(torch.load(f"{a.heads}/flow/flow_head.pt", map_location=dev))
        stub, own = a.learner in ("stub", "random"), run / "learner.pt"
        mod = importlib.import_module("couch.agent.stub_learner" if stub else a.learner_module)
        takes = inspect.signature(mod.load).parameters
        kw = ({"plan_hz": a.stub_plan} if stub else {}) | ({"train_device": a.learner_dev} if a.learner_dev else {}) | {k: v for k, v in (("seed", a.seed), ("learn", not a.frozen), ("eps", a.eps), ("goals", a.goals or None), ("run", str(run)), ("brief", cfg["brief"].strip()), ("shuffle", bool(a.shuffle)), ("counters", cfg.get("counters")), ("hud_cols", HUD_COLS), ("buttons", buttons), ("camera", CAMERA), ("points", a.points), ("notebook", a.notebook or None), ("yoke", a.yoke or None), ("inflight", a.inflight), ("steer_force", a.steer_force), ("xp", tuple(float(v) for v in a.xp.split(",")) if a.xp else None), ("replan", a.replan), ("motor_credit", a.motor_credit), ("consequence", a.consequence), ("motion_control", a.motion_control), ("motion_goals", a.motion_goals), ("goal_select", a.goal_select), ("thinker_cap", a.thinker_cap), ("thinker", a.thinker), ("thinker_model", a.thinker_model), ("local_url", a.local_url), ("local_model", a.local_model)) if k in takes}
        agent = mod.load(str(own) if a.resume and own.exists() else a.learner, n=a.envs, factors=env.factors, device=dev, **kw)
        route.t = max(route.t, int(getattr(agent, "t", route.t)))
        if a.oracle != "off":
            import landings
            if not hasattr(agent, "outcome"):
                raise ValueError("--oracle needs a learner module with outcome(body, onset, success)")
            route.oracle, route.pay = landings.Stream(a.envs, a.oracle, a.seed), agent.outcome
        store = Store(run / "store", a.envs, env.factors, extra=True)
        sets = [g for x in a.goal_sets.split(",") if x for p in (sorted(Path(x).glob("*.json")) if Path(x).is_dir() else [Path(x)]) if isinstance(g := json.loads(p.read_text()), dict) and "exemplars" in g and "name" in g]
        lib = Library(Keys(run, a.envs), sets, a.runs_root, a.seed)
        thinker = None
        if a.chain:
            if a.point:
                raise ValueError("--chain is the thinker's fixed chain; pass --point 0")
            ch = json.loads(Path(a.chain).read_text())
            names = [x["goal"] for x in ch["answer"]["chain"]]
            byname = {g["name"]: g for g in sets}
            fam = None
            for f in (a.family or "").split(","):
                if f and Path(f).exists():
                    fam = json.loads(Path(f).read_text())
                    break
            stake = next((x for x in names if ch["slugs"].get(x) == "approach_tether_stake"), None)
            tries = {"segments": [dict(seg, ticks=[seg.get("min_ticks", 1), seg.get("max_ticks", 1)], stick="none" if seg.get("stick") == "neutral" else seg.get("stick")) for seg in fam["family"][0]["segments"]], "note": fam["family"][0].get("why"), "family": fam} if fam else None
            thinker = Plan(run, names, a.envs, {x: min(a.horizon, int(byname[x].get("deadline_ticks", a.horizon))) for x in names}, tries, stake)
        if a.point:
            if a.thinker == "local":
                s2, models = Local(url=a.local_url, model=a.local_model, log=str(run / "s2_raw.jsonl"), workers=a.envs + 2, timeout=60.0, think=False, temperature=0.5), ((a.local_model, 100),)
            else:
                other = "gpt-6-luna" if a.model == "gpt-6.1-sol" else "gpt-6.1-sol"
                s2, models = S2(model=a.model, effort=a.effort, workers=a.envs + 2, timeout=120.0, log=str(run / "s2_raw.jsonl"), max_weekly=99, base=BASE, tier=a.tier or None, limit=a.inflight), ((a.model, a.weekly), (other, 99))
            thinker = Commander(s2, cfg["brief"].strip(), a.envs, Notebook(a.notebook or run / "notebook"), lib, env.frame_hw, every=a.every, gap=a.gap, effort=a.effort, reflect=a.reflect, hz=a.hz or 10.0, models=models,
                                reflector=(a.reflector, 99) if a.thinker != "local" else None, lanes=[m for m in a.lanes.split(",") if m] if a.thinker != "local" else (), limit=a.horizon, buttons=buttons)
        if a.judge != "none":
            from couch.agent.attempts import INSTRUCT, Fake, Judge
            (run / "judge").mkdir(parents=True, exist_ok=True)
            sol = lambda m, tag: S2(model=m, effort=a.judge_effort, workers=4, limit=4, timeout=300.0, max_weekly=99, log=str(run / "judge" / f"{tag}_raw.jsonl"), instructions=INSTRUCT)
            model = a.local_model if a.judge == "local" else a.judge_model if a.judge == "codex" else "fake"
            prim = Local(url=a.local_url, model=a.local_model, log=str(run / "judge" / "local_raw.jsonl"), workers=4, timeout=120.0, instructions=INSTRUCT, temperature=0.2) if a.judge == "local" else sol(model, "judge") if a.judge == "codex" else Fake(3.0)
            aud = None if not (a.sol_audit and a.sol_max) else Fake(6.0, seed=1) if a.judge == "fake" else sol(a.audit_model, "audit")
            judge = Judge(prim, model, cap=a.judge_cap, random=a.judge_random, audit=aud, audit_model="fake_audit" if a.judge == "fake" else a.audit_model, audit_hour=a.sol_audit, audit_max=a.sol_max,
                          weekly=a.weekly, effort=a.judge_effort, game=cfg["brief"].split("\n")[0].removeprefix("GAME: ").split(" (")[0], seed=a.seed)
        out = live(env, run, a.minutes, tokens, agent, Hud(a.reader, a.harm, a.envs, dev, a.lives), foot, store, thinker, lib, seed=a.seed, film=a.film, hz=0.0 if a.rt else a.hz, watch=route, horizon=a.horizon, share=a.share,
                   tick0=route.t, save=own, learn=not a.frozen, device=a.device, flow=flow, judge=judge, arrive=a.arrive)
        if thinker is not None and hasattr(thinker, "answers"):
            earlier = json.loads((run / "answers.json").read_text()) if (run / "answers.json").exists() else []
            json.dump(earlier + thinker.answers, open(run / "answers.json", "w"), default=str)
        res = out | ({"deadline": env.deadline_stats()} if a.rt else {}) | {"learner": a.learner, "frozen": bool(a.frozen), "stars": route.stars.tolist(), "star_events": route.events}
        json.dump(res, open(run / "meta.json", "w"), indent=1)
        print(json.dumps(res), flush=True)
    finally:
        route.flush()
        route.save()
        env.close()
        if s2 is not None:
            s2.close()
        if judge is not None:
            judge.close(0.0)


def s4_arms(a, run):
    from couch.agent.play import bodies
    out = {k[4:]: np.flatnonzero(bodies(v, a.envs)).tolist() for k, v in sorted(vars(a).items()) if k.startswith("arm_")}
    json.dump(out, open(Path(run) / "s4_arms.json", "w"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--envs", type=int, default=6)
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--rt", type=int, default=0, help="play on the real-time fleet (the game never waits; a late pad holds the previous one) instead of the paced lock-step fleet")
    ap.add_argument("--restart-every", type=float, default=0.0, help="lock-step only: relaunch every game in place after this many game-minutes (600 ticks each), keeping its save (a game restart, H4); 0 = never")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--yoke", default="", help="couch.agent.body: the learn arm's body/gate.json; this arm's head steers exactly when learn's gate is open (the yoked twin)")
    ap.add_argument("--xp", default="", help="couch.agent.body: experiment share per decision as 'any,failed' (a failed kind is one whose last grade was no); empty keeps 0.3,0.5")
    ap.add_argument("--replan", type=int, default=3, help="couch.agent.body: a greedy steered decision re-plans toward the current target every this many ticks (closed loop)")
    ap.add_argument("--consequence", type=int, default=0)
    ap.add_argument("--goal-select", choices=("off", "learn", "prior", "shuffled"), default="off")
    ap.add_argument("--thinker-cap", type=float)
    ap.add_argument("--motion-control", type=int, default=0)
    ap.add_argument("--motion-goals", default="")
    ap.add_argument("--motor-credit", type=int, default=0, help="couch.agent.body: use acknowledged local consequence windows; learning and choice stay disabled until the visual outcome sense is validated")
    ap.add_argument("--steer-force", type=int, default=0, help="couch.agent.body, instrument cards only: steer to the pointer's estimate from its first update, with no gate and no confidence threshold, to walk the steering link")
    ap.add_argument("--tokens", default="/home/yezus/agent/runs/n5/start.pt")
    ap.add_argument("--heads", default=HEADS)
    ap.add_argument("--point", type=int, default=1, help="System 2 (gpt-6.1-sol) plays: watches, decides targets and button programs, keeps its own notebook")
    ap.add_argument("--thinker", default=None, choices=("codex", "local", "claude"), help="codex: gpt-6.1-sol / gpt-6-luna through the Codex app-server; local: the vLLM server on port 8100, no budget")
    ap.add_argument("--thinker-model", default=None)
    ap.add_argument("--local-url", default="http://127.0.0.1:8100/v1/chat/completions")
    ap.add_argument("--local-model", default="qwen3.6-35b-a3b-fp8", help="the served model name of the local thinker")
    ap.add_argument("--effort", default="low", help="the thinker's reasoning effort per play answer")
    ap.add_argument("--tier", default="", help="Codex serviceTier for play calls ('priority' answers faster at a higher usage rate)")
    ap.add_argument("--inflight", type=int, default=4, help="at most this many thinker turns in flight per model lane; couch.agent.body: Terra calls in flight across every process on the box (file slots)")
    ap.add_argument("--lanes", default="", help="comma-separated Codex models that play, body i on lane i mod len (each model has its own concurrency limit); empty = --model")
    ap.add_argument("--notebook", default="", help="continue from this notebook directory (default <run>/notebook); couch.agent.two: the notebook a run starts from (default the checkpoint's own)")
    ap.add_argument("--points", type=float, default=0.0, help="couch.agent.two with --goals think: the card's Codex points; the thinker stops, and the run ends, when the weekly meter reaches its value at launch plus these points")
    ap.add_argument("--reflect", type=float, default=600.0, help="seconds between notebook rewrites")
    ap.add_argument("--weekly", type=int, default=95, help="the first model plays until the Codex weekly budget reaches this percent, then the second until 99, then the reflex pointer")
    ap.add_argument("--model", default="gpt-6.1-sol", help="the Codex model that plays (gpt-6.1-sol or gpt-6-luna); the other is the fallback")
    ap.add_argument("--reflector", default="gpt-6.1-sol", help="the Codex model that rewrites the notebook at reflections")
    ap.add_argument("--resume", type=int, default=1, help="resume the learner from <run>/learner.pt if present")
    ap.add_argument("--film", type=int, default=6)
    ap.add_argument("--device", default="cuda:0", help="the hands' device (encoder, heads, planner)")
    ap.add_argument("--gpus", default="0", help="CUDA indices the fleet renders on, round-robin over envs")
    ap.add_argument("--reader", default="/home/yezus/agent/runs/k1/hud/reader_v8.pt")
    ap.add_argument("--lives", default="", help="a lives head (scripts/lives.py, Sol labels of own frames, D016) that replaces --reader's lives digit in the stored count column and the death sense; empty = --reader's")
    ap.add_argument("--arm-wm", default="none", help="bodies (all|none|even|odd|b,b,..) recorded in <run>/s4_arms.json")
    ap.add_argument("--arm-restart", default="none", help="bodies (all|none|even|odd|b,b,..) recorded in <run>/s4_arms.json")
    ap.add_argument("--learner", required=True, help="the one-learner live loop (couch/agent/play.live): stub or random (random 2-10 tick chunks, a control; couch/agent/stub_learner.py) or a checkpoint for --learner-module; every tick the actor's pad goes to the game with full authority; the thinker (--point) only names goals")
    ap.add_argument("--learner-module", default="couch.agent.learn", help="the module whose load(path, n, factors, device) returns the learner facade (observe, encode_goal, act, hit, level, save, start, stop, stats)")
    ap.add_argument("--stub-plan", type=float, default=0.0, help="with --learner stub: a background planner thread at this rate (Hz) whose latest plan biases every tick's pad (a harness check that act() never waits on planning)")
    ap.add_argument("--learner-dev", default="", help="the learner's training device, passed to load() as train_device")
    ap.add_argument("--frozen", type=int, default=0, help="1: the learner does not train (evaluation of a frozen checkpoint)")
    ap.add_argument("--goals", default="", help="the hands' goal source for learner modules that take one: 'free' (uniform over 300 screen cells and 4 edges), 'sol' (gpt-6.1-sol points on the brief, no objective line; stops at +2 weekly points) or a pointer head .pt; required by couch.agent.hands and couch.agent.land; couch.agent.two: 'think' (the thinker sets targets, the checkpoint's reflex head between answers) or 'reflex' (the reflex head only)")
    ap.add_argument("--shuffle", type=int, default=0, help="learner modules that take it (couch.agent.climb): the shuffled-outcome twin, whose pays and deaths are borrowed from random decisions and chunks of its own last 30 game-minutes")
    ap.add_argument("--eps", type=float, default=0.0, help="forced exploration of learner modules that take eps (the Dyn planner commits to a random top-quartile chunk)")
    ap.add_argument("--oracle", default="off", choices=("off", "on", "shuffled"), help="DIAGNOSTIC ONLY (H1 exception, D004/D007): pay the learner's outcome() with telemetry raised landings (scripts/landings.Stream); shuffled permutes them across attempts. Only on cards marked diagnostic: oracle; the weights are quarantined")
    ap.add_argument("--share", type=float, default=0.5, help="at most this share of the bodies follows a goal at any time; the others explore")
    ap.add_argument("--horizon", type=int, default=600, help="the longest goal deadline in ticks")
    ap.add_argument("--every", type=int, default=300, help="ticks before a body whose thinker answer was 'explore' is asked again")
    ap.add_argument("--gap", type=int, default=50, help="ticks between thinker answers for one body")
    ap.add_argument("--judge", default="local", choices=("none", "local", "codex", "fake"), help="learner mode: the attempt judge (couch/agent/attempts.Judge): every finished attempt of a goal's try field is written to <run>/attempts.jsonl; a judged sample is answered success / partial / fail / abstain by the local vLLM (--local-url, --local-model), a Codex model (--judge-model) or a fake client (tests, smokes; no calls), asynchronously, never a gate")
    ap.add_argument("--judge-model", default="gpt-6.1-sol", help="the Codex model with --judge codex")
    ap.add_argument("--judge-cap", type=int, default=200, help="at most this many judged attempts per hour")
    ap.add_argument("--judge-random", type=int, default=150, help="of --judge-cap, the content-independent random sample per hour (the primary rate is computed from it); the rest goes to near-band and sense-flagged attempts")
    ap.add_argument("--judge-effort", default="medium", help="reasoning effort of Codex judge and audit calls")
    ap.add_argument("--sol-audit", type=int, default=20, help="per hour, a random sample of judged attempts also judged by --audit-model (field 'audit' beside the primary judgement); 0 = off")
    ap.add_argument("--sol-max", type=int, default=200, help="at most this many audit calls in a run")
    ap.add_argument("--audit-model", default="gpt-6.1-sol")
    ap.add_argument("--chain", default="", help="the thinker's own fixed goal chain (runs/s5/loopon/chain.json, written by scripts/loopon_chain.py): goals issued per body in order, re-issued after a death or at the deadline, advanced on sensed arrival")
    ap.add_argument("--family", default="", help="comma-separated stake family files; the first that exists becomes the try field of the chain's stake goal")
    ap.add_argument("--arrive", type=int, default=-1, help="sensed arrival: the body's Recall route to the goal node is at most this many graph ticks (-1: off)")
    ap.add_argument("--goal-sets", default="", help="comma-separated goal-set JSON files or directories (runs/s5/goals): the thinker's goal library instead of the run's own keyframes")
    ap.add_argument("--runs-root", default="/home/yezus/agent", help="the directory relative run paths in goal sets resolve against")
    ap.add_argument("--harm", default="/home/yezus/agent/runs/s5/harm/harm_clean.pt", help="the clean health band reader (runs/s5/harm/harm.py)")
    a = ap.parse_args()
    from couch.adapter.fleet import make
    from couch.adapter.sm64_rt import RtFleet
    from couch.configs import load
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    (run / "STOP").unlink(missing_ok=True)
    s4_arms(a, run)
    cfg = load("sm64")
    buttons = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
    gpus = tuple(int(g) for g in a.gpus.split(","))
    if a.rt and a.restart_every:
        raise SystemExit("--restart-every is lock-step only")
    env = RtFleet(a.envs, run / "sims", a.seed, tick_hz=a.hz, buttons=buttons, gpus=gpus) if a.rt else make(a.envs, run / "sims", a.seed, shards=min(8, a.envs), buttons=buttons, gpus=gpus, restart_every=round(a.restart_every * 600))
    return learn(a, env, run, cfg, buttons)


if __name__ == "__main__":
    if not {"-h", "--help"} & set(__import__("sys").argv) and f"/runs/lab/{__import__('os').environ.get('LAB_CARD', '-')}/" not in str(__import__("pathlib").Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card> (AGENTS.md, protocol 2)")
    main()
