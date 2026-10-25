import argparse
import importlib
import importlib.util
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("KMP_BLOCKTIME", "0")
HEADS = "/home/yezus/agent/runs/motor/labels"
STUDENT = "/home/yezus/agent/runs/hands/student/student.pt"
BASE = "You are the player of a video game. Read the user's message and the images, then answer only with the requested JSON. Never run commands, never read or write files."


def grounded(a):
    return bool(a.ground and (a.point or (a.chain and a.chain_mode in ("qwen", "hybrid"))))


class Route:
    def __init__(self, run, n):
        self.run, self.best, self.clean, self.died, self.trace, self.t = Path(run), np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool), [], 0
        self.stars, self.events, self.rows, self.remap = np.zeros(n, int), [], [], None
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
        self.died |= tel["health"] < 0x100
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
        self.t += 1

    def flush(self):
        if self.rows:
            np.savez(self.run / "telem" / f"t{self.k0:08d}.npz", **{c: np.stack([r[j] for r in self.rows]) for j, c in enumerate(("level", "pos", "health", "action", "stars", "has", "cam", "focus", "goal"))})
            self.rows = []

    def save(self):
        json.dump({"tick": self.t, "best": self.best.tolist(), "before_death": self.clean.tolist(), "died": self.died.tolist(), "stars": self.stars.tolist(), "star_events": self.events, "trace": self.trace} | ({"map": self.remap.maps.tolist()} if self.remap is not None else {}), open(self.run / "route.tmp", "w"))
        os.replace(self.run / "route.tmp", self.run / "route.json")


class Hud:
    def __init__(self, reader, harm, n, dev):
        from couch.agent.hud import Reader
        spec = importlib.util.spec_from_file_location("harm_sense", Path(harm).with_name("harm.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.net, self.reader = mod.load(harm, dev), Reader(reader, dev)
        self.ring = mod.Ring(self.net, n, dev)
        self.stable, self.cand, self.same, self.risk, self.t, self.back = np.full(n, -1), np.full(n, -1), np.zeros(n, int), np.full(n, -10 ** 9), 0, 29

    @torch.no_grad()
    def read(self, frames, fr, band):
        from couch.agent.hud import SLOTS, split, value
        p = split(self.reader.head(fr))
        v = {k: np.array([value(x) for x in p[k].argmax(-1).cpu().numpy()]) for k in SLOTS}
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
    from couch.agent.play import Keys, Library, live
    from couch.agent.player import Commander, Notebook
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
        kw = ({"plan_hz": a.stub_plan} if stub else {}) | ({"train_device": a.learner_dev} if a.learner_dev else {})
        agent = mod.load(str(own) if a.resume and own.exists() else a.learner, n=a.envs, factors=env.factors, device=dev, **kw)
        store = Store(run / "store", a.envs, env.factors, extra=True)
        sets = [g for x in a.goal_sets.split(",") if x for p in (sorted(Path(x).glob("*.json")) if Path(x).is_dir() else [Path(x)]) if isinstance(g := json.loads(p.read_text()), dict) and "exemplars" in g and "name" in g]
        lib = Library(Keys(run, a.envs), sets, a.runs_root, a.seed)
        thinker = None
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
        out = live(env, run, a.minutes, tokens, agent, Hud(a.reader, a.harm, a.envs, dev), foot, store, thinker, lib, seed=a.seed, film=a.film, hz=0.0 if a.rt else a.hz, watch=route, horizon=a.horizon, share=a.share,
                   tick0=route.t, save=own, learn=not a.frozen, device=a.device, flow=flow, judge=judge)
        if thinker is not None:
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
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokens", default="/home/yezus/agent/runs/n5/start.pt")
    ap.add_argument("--heads", default=HEADS)
    ap.add_argument("--point", type=int, default=1, help="System 2 (gpt-6.1-sol) plays: watches, decides targets and button programs, keeps its own notebook")
    ap.add_argument("--thinker", default="codex", choices=("codex", "local"), help="codex: gpt-6.1-sol / gpt-6-luna through the Codex app-server; local: the vLLM server on port 8100, no budget")
    ap.add_argument("--local-url", default="http://127.0.0.1:8100/v1/chat/completions")
    ap.add_argument("--concrete", type=int, default=0)
    ap.add_argument("--local-model", default="qwen3.6-35b-a3b-fp8", help="the served model name of the local thinker")
    ap.add_argument("--effort", default="low", help="the thinker's reasoning effort per play answer")
    ap.add_argument("--tier", default="", help="Codex serviceTier for play calls ('priority' answers faster at a higher usage rate)")
    ap.add_argument("--ground", type=int, default=1, help="the local grounder (vLLM on port 8100) re-finds the thinker's intent on fresh frames and points hazards about once a second per body")
    ap.add_argument("--ground-model", default="qwen3.6-35b-a3b-fp8")
    ap.add_argument("--avoid", type=int, default=0, help="the planner's cost counts the grounder's hazard points (a hand-set scaffold, off by default)")
    ap.add_argument("--dodge", type=int, default=0, help="with --avoid, an idle body with a hazard point near it plans to stay safe instead of standing still")
    ap.add_argument("--samples", type=int, default=1024, help="candidate chunks per planning step")
    ap.add_argument("--inflight", type=int, default=4, help="at most this many thinker turns in flight per model lane")
    ap.add_argument("--lanes", default="", help="comma-separated Codex models that play, body i on lane i mod len (each model has its own concurrency limit); empty = --model")
    ap.add_argument("--afloat", default="", help="comma-separated buttons the planner may also press when the foot head says the body is neither standing nor airborne (in water)")
    ap.add_argument("--act", default="", help="comma-separated buttons the planner may press on its own toward a goal that names no buttons of its own (a goal's explicit use list, --afloat, programs and frame goals are unaffected); empty = every button")
    ap.add_argument("--eps", type=float, default=0.0, help="share of planner ticks that execute a random top-quartile candidate for 10 ticks (logged experiments that let consequences be learned)")
    ap.add_argument("--jitter", type=int, default=0, help="a single button program waits a random 0..jitter ticks before it fires (logged experiments for timing)")
    ap.add_argument("--sense", type=int, default=1, help="System 1's damage sense: a whole-frame hit detector and a scene danger estimate (both distilled from VLM labels of own frames); logs <run>/sense.bin, tells the thinker when its body is hurt, raises --eps in dangerous scenes")
    ap.add_argument("--hurt-head", default="/home/yezus/agent/runs/hands/harm_map/student.pt")
    ap.add_argument("--danger-head", default="/home/yezus/agent/runs/hands/harm_map/harm_const.pt")
    ap.add_argument("--dealt-head", default="", help="System 1's damage-dealt sense (an own-frame pair detector 1 s apart, distilled from VLM labels): marks DEALT in the store and events.jsonl; with --verify, a DEALT in a course asks Luna whether the chain's objective happened (MILESTONE)")
    ap.add_argument("--fast", type=int, default=0, help="the grounder becomes a step tactician: every N ticks per body it points where the feet should be in ~1 s toward the thinker's intent (safe ground, jump flag, done) and the planner follows; 0 = the 1 Hz intent grounder")
    ap.add_argument("--student", default="", help="a step student (couch/agent/student.py weights) re-points the fast loop's step every tick between the VLM's answers")
    ap.add_argument("--student-arm", default="0,3", help="bodies i with i %% 4 in this set use the student (the others are the VLM-only control)")
    ap.add_argument("--keep", type=float, default=0.0, help="hysteresis (px): the planner keeps its current plan unless another candidate is better by this much")
    ap.add_argument("--support", type=float, default=0.0, help="planner cost (px) for a chunk the controls model predicts ends without footing (water, a fall); 0 = off")
    ap.add_argument("--notebook", default="", help="continue from this notebook directory (default <run>/notebook)")
    ap.add_argument("--reflect", type=float, default=600.0, help="seconds between notebook rewrites")
    ap.add_argument("--weekly", type=int, default=95, help="the first model plays until the Codex weekly budget reaches this percent, then the second until 99, then the reflex pointer")
    ap.add_argument("--model", default="gpt-6.1-sol", help="the Codex model that plays (gpt-6.1-sol or gpt-6-luna); the other is the fallback")
    ap.add_argument("--reflector", default="gpt-6.1-sol", help="the Codex model that rewrites the notebook at reflections")
    ap.add_argument("--learn", type=int, default=0)
    ap.add_argument("--head", default="/home/yezus/agent/runs/motor/propose/head_final.pt", help="the distilled pointer: the reflex fallback under System 2 (--point 1), the only pointer with --point 0")
    ap.add_argument("--still", type=int, default=1, help="hold the neutral pad while a System 2 answer is pending and no goal is held")
    ap.add_argument("--resume", type=int, default=1, help="load the online-learned dynamics from <run>/dyn.pt if present")
    ap.add_argument("--film", type=int, default=6)
    ap.add_argument("--store", type=int, default=1, help="record every tick (tokens, foot, pads, counters, waypoint labels) into <run>/store")
    ap.add_argument("--study", type=int, default=0, help="train the controls model (pixel dynamics + time-to-goal) from the whole store while playing; replaces --learn")
    ap.add_argument("--study-dev", default="cuda:1")
    ap.add_argument("--ent", type=float, default=0.0, help="entity tracks: the open-vocabulary detector (OWLv2) asked for the chain's thinker-written \"entities\" this many times per second per body, a DINOv3 patch tracker between detections; logs <run>/entities.bin through the store (0 = off)")
    ap.add_argument("--ent-dev", default="cuda:1", help="the entity detector's device")
    ap.add_argument("--ent-size", type=int, default=640, help="the detector's square input side (px)")
    ap.add_argument("--ent-thr", type=float, default=0.2, help="the detector's score to open or confirm a track")
    ap.add_argument("--device", default="cuda:0", help="the hands' device (encoder, heads, planner)")
    ap.add_argument("--gpus", default="0", help="CUDA indices the fleet renders on, round-robin over envs")
    ap.add_argument("--dyn", default=f"{HEADS}/dyn2/f2_full.pt", help="initial controls model (a dyn.pt from a run, or the offline head)")
    ap.add_argument("--reader", default="/home/yezus/agent/runs/k1/hud/reader_v8.pt")
    ap.add_argument("--outcome", default="", help="outcome selector experiment JSON (paired training or frozen L/P/F0)")
    ap.add_argument("--chain", default="", help="a chain.json the thinker wrote (ordered waypoints of an objective from the course start); bodies follow it in the course, the pointer head drives castle legs")
    ap.add_argument("--chain-mode", default="student", choices=("student", "qwen", "hybrid", "thinker"), help="student: the 10 Hz step student points the chain phrase; qwen: the grounder's fast loop (--fast) walks the chain phrases; hybrid: the student points while its own vis >= 0.5, else the grounder is asked (one lost goal per lost spell); thinker: the Player plays in the course and before the first entry, the pointer head drives later castle legs")
    ap.add_argument("--chain-cap", type=int, default=0, help="thinker mode: at most this many bodies with the Player at once, deepest chain progress first (0 = no cap)")
    ap.add_argument("--verify", type=int, default=0, help="Luna judges claims: every firing, and every fade while a body was in a course (a star or a death)")
    ap.add_argument("--verify-cap", type=int, default=300, help="at most this many Luna verdicts per hour")
    ap.add_argument("--arrive", type=int, default=0, help="chain: the local VLM checks every 3 s per body whether Mario has reached the current (or next) waypoint; the chain advances only on its yes, never on a timeout")
    ap.add_argument("--life-cap", type=int, default=200, help="at most this many Luna life verdicts per hour (separate from --verify-cap)")
    ap.add_argument("--ask-floor", type=float, default=0.0, help="no new thinker ask within this many seconds of the last unless the body's queue is empty or an event happened (fade, hit, camera cut, verdict); 0 = off")
    ap.add_argument("--crl", default="", help="a CRL checkpoint (couch/agent/crl.py) that scores the planner's candidates on the bodies of arms K, S and P")
    ap.add_argument("--crl-arms", default="K,S,C", help="arms by body index modulo their count: K (CRL), S (CRL with each candidate's buttons from another candidate), C (the Dyn planner), P (on a chain waypoint without a program: the candidate with the highest predicted value of reaching that waypoint minus half its predicted hit and fade risk, committed like K; needs a --crl checkpoint with goals and a pv head, otherwise C; pv.jsonl), V (C plus the priced risk of a death and a hit from the CRL u/fade/hit heads), W (V with the --crl-control model)")
    ap.add_argument("--crl-control", default="", help="arm W: a second CRL checkpoint (the shuffled-outcome twin) priced like arm V, with its own belief ring and hot reload")
    ap.add_argument("--crl-ret", type=float, default=60.0, help="arms V/W: seconds a death costs when no waypoint reports its own measured return cost ('ret') yet; the price of a death is 30 px per second of it, of a hit p_dh times that")
    ap.add_argument("--prop", type=int, default=0, help="candidates per pool sampled from the proposal head (--prop-head) in place of the last random rows before the warm row; plan.bin flag PROP, the picked proposal goes to <run>/prop.bin; needs --crl; without --prop-head each body samples from its own lineage's head inside the CRL (arm W bodies from --crl-control), trained by crl_train on its arm's planned rows and imagined.bin, hot-reloaded with the model")
    ap.add_argument("--timing", default="", help="crl arms (V,W) whose planner also tries every top --timing-k candidate after a hold of 0/5/10/20/30/50 neutral ticks in the CRL's own rollout (priced cost at the chunk's end + the delay's ticks at the planner's pixel rate); the body holds, replans each tick and may shorten the hold; plan.bin flag WAIT, <run>/timing.bin, experiments.jsonl kind delay what=wait")
    ap.add_argument("--timing-k", type=int, default=16)
    ap.add_argument("--wm", default="", help="a world-model checkpoint (couch/agent/wm.py; default: the one the --wm-policy was trained on): on the --arm-wm bodies (scorer arm M) its open-loop rollout adds to the hands' goal cost of every candidate chunk the --timing-terms outcomes, priced (event heads and the policy's critic after the chunk, ensemble-pessimistic); --timing M runs the hold search on the candidate's goal cost + the hold's ticks at the planner's pixel rate + the same priced outcomes after the hold")
    ap.add_argument("--wm-policy", default="", help="the world-model actor-critic (scripts/wm_policy.py); its actor fills the --prop proposal rows of arm M bodies; hot-reloaded when the file changes")
    ap.add_argument("--arm-wm", default="none", help="bodies on the world-model arm M (all|none|even|odd|b,b,..; needed with --wm-policy); the others keep the current hands")
    ap.add_argument("--wm-beta", type=float, default=1.0, help="arm M: cost + this times the ensemble's disagreement")
    ap.add_argument("--timing-terms", default="death,hit,dealt", help="priced outcomes the hold decision and arm M's pool count (death, hit, dealt, milestone); the milestone head has not passed its chunk-level gate, and at its price (t_ms) its noise alone made the lineage hold on 37%% of rows far from any hit (runs/s4/opp/O2)")
    ap.add_argument("--timing-margin", type=float, default=0.0, help="a hold starts only if it lowers the best cost by more than this")
    ap.add_argument("--ent-price", type=int, default=0, help="1: the priced planner and the timing search add each tracked enemy's predicted contact with the avatar (box overlap along the CRL's predicted feet and the entity's predicted path: the CRL's ent_ahead head, else constant velocity) to the hit risk; a waypoint naming an entity aims at its predicted box (top for on=top)")
    ap.add_argument("--strike", type=int, default=0, help="1: on a waypoint with an entity and on=top, the planner presses the waypoint's strike buttons (its 'strike' list, else its program's last pressed buttons) for 2 ticks when the CRL predicts the feet airborne over the target box 2 ticks ahead; experiments.jsonl kind strike")
    ap.add_argument("--prop-head", default="", help="optional override: a frozen proposal head checkpoint (scripts/prop_gate.py prop_P.pt), bound to the frozen --crl it was trained on")
    ap.add_argument("--prop-twin", default="", help="the control twin head (prop_T.pt): odd bodies sample from it, even bodies from --prop-head (prop_arms.json)")
    ap.add_argument("--xp-model", default="", help="the CRL checkpoint whose ensemble spread chooses the experiments of arm A (default: the --crl model); hot-reloaded when the file changes, with its own belief ring")
    ap.add_argument("--xp", type=float, default=0.0, help="probability that a standing body blocked 15-80 px from its target runs one structured button-timing chunk (logged in experiments.jsonl and plan.bin); with --crl or --xp > 0 every pool holds 48 structured candidates and is logged per tick in <run>/plan.bin")
    ap.add_argument("--remap", type=float, default=0.0, help="controller remapping (lock-step fleet): each body plays under one of 48 mappings (8 stick-grid symmetries x 6 A/B/Z permutations) and draws a new one every this many seconds of game time; the agent chooses, logs and learns its own pads, the game receives the remapped pad; changes in <run>/maps.bin; 0 = off")
    ap.add_argument("--remap-held", default="", help="comma-separated bodies that draw only from the 8 held-out mappings (all other bodies never use them)")
    ap.add_argument("--proto", default="", help="the loop's one-shot visual memory of its practice target (couch/perception/prototype.py, built by scripts/proto_gate.py from thinker-confirmed first sightings): candidates of that entity pass a DINOv3 prototype check before any judge look (one judge look per remembered view), and a finder proposes the target where the detector has no box; empty = every candidate goes to the judge")
    ap.add_argument("--luna", default="gpt-6-luna", help="the Codex model that confirms every state-changing local-VLM yes (chain arrival); with --verify-effect-model, --ent and a chain, the always-on loop (couch/agent/loop.py) has the stronger model judge every salient moment near the goal box; none = the local VLM only and no loop")
    ap.add_argument("--luna-cap", type=int, default=60, help="at most this many confirmation calls per minute (token bucket); an overflow is logged (events.jsonl luna_skip) and the local VLM's second look decides")
    ap.add_argument("--verify-effect-model", default="", help="a stronger Codex model (e.g. gpt-6.1-sol) that judges the loop's attempts and identity looks (its own client, flight 3, timeout 90 s, outside the --luna-cap bucket) and the verifier's star and milestone claims; empty = no loop")
    ap.add_argument("--luna-checks", default="arrive", help="which local-VLM decisions Luna confirms (arrive); the loop adds its own attempt and identify kinds")
    ap.add_argument("--timings", default="", help="comma-separated own chain.jsonl files that seed the chain's measured timings (re-entry, entry to each waypoint, time at each waypoint) when the run has none yet")
    ap.add_argument("--arm-restart", default="none", help="bodies (all|none|even|odd|b,b,..) that end a life unlikely to progress by the chain's restart program (stopping over own timings)")
    ap.add_argument("--hands3d", default="", help="stub: the hands' per-tick 3-D window state (hands3d.Win beside the store, the 3-D goal term in the planner) from couch/agent/local3d.Stub; a real window stream implements local3d.Source later")
    ap.add_argument("--atlas", default="", help="a directory of per-arm atlases (map3d.Map, loaded if present, saved every 5 min and at the end): keyframes from the --hands3d source, cuts, outcomes, places; a Player sees its arm's graph and panels and may answer with atlas kinds")
    ap.add_argument("--arm3d", default="A", help="comma-separated arms repeated over the bodies: A atlas, J today's goal channel only, S the atlas with identity-shuffled places (seeded permutation at load) and moments")
    ap.add_argument("--goal3d-log", type=int, default=0, help="1: write <run>/goal3d.jsonl and <run>/local3d.jsonl (with link3d rows) in the scripts/eval3d.py schema")
    ap.add_argument("--goal-every", type=float, default=0.0, help="the matched goal schedule of runs/s5/PREREG_RUN3D.md: every this many seconds per body a remembered moment of its own, 30-120 s old on its current submap, issued through its arm's goal channel and held 20 s; 0 = off")
    ap.add_argument("--goal3", default="", help="the 3-D goal term's weights (hands3d.Goal3); empty = <run>/goal3.pt if present, else a fresh model; saved to <run>/goal3.pt")
    ap.add_argument("--goal3-term", type=int, default=0, help="1: the planner adds the learned 3-D goal term (hands3d.Term) for bodies with an atlas goal in the current window; off by default in every arm until a foreground-validation gate passes")
    ap.add_argument("--goal3-fit", type=int, default=0, help="1: train the 3-D goal term beside play on the store's own window records (hands3d.Fit), whether or not the planner uses it")
    ap.add_argument("--learner", default="", help="the one-learner live loop (couch/agent/play.live): stub or random (random 2-10 tick chunks, a control; couch/agent/stub_learner.py) or a checkpoint for --learner-module; every tick the actor's pad goes to the game with full authority; the thinker (--point) only names goals; none of the planner, chain, loop, judge or arm flags apply")
    ap.add_argument("--learner-module", default="couch.agent.learn", help="the module whose load(path, n, factors, device) returns the learner facade (observe, encode_goal, act, hit, level, save, start, stop, stats)")
    ap.add_argument("--stub-plan", type=float, default=0.0, help="with --learner stub: a background planner thread at this rate (Hz) whose latest plan biases every tick's pad (a harness check that act() never waits on planning)")
    ap.add_argument("--learner-dev", default="", help="the learner's training device, passed to load() as train_device")
    ap.add_argument("--frozen", type=int, default=0, help="1: the learner does not train (evaluation of a frozen checkpoint)")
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
    ap.add_argument("--goal-sets", default="", help="comma-separated goal-set JSON files or directories (runs/s5/goals): the thinker's goal library instead of the run's own keyframes")
    ap.add_argument("--runs-root", default="/home/yezus/agent", help="the directory relative run paths in goal sets resolve against")
    ap.add_argument("--harm", default="/home/yezus/agent/runs/s5/harm/harm_clean.pt", help="the clean health band reader (runs/s5/harm/harm.py)")
    a = ap.parse_args()
    if (a.atlas and not a.hands3d) or (a.goal3d_log and not a.atlas) or (a.hands3d and a.hands3d != "stub") or not set(a.arm3d.split(",")) <= {"A", "J", "S"}:
        raise ValueError("--hands3d takes stub (a real window stream implements couch/agent/local3d.Source later); --atlas needs --hands3d, --goal3d-log needs --atlas; --arm3d takes A, J and S")
    if a.remap and a.rt:
        raise ValueError("--remap needs the lock-step fleet")
    if not set(a.crl_arms.split(",")) <= {"K", "S", "C", "P", "V", "W"}:
        raise ValueError("--crl-arms takes K, S, C, P, V and W")
    if a.timing and not set(a.timing.split(",")) <= (set(a.crl_arms.split(",")) & {"V", "W"} if a.crl else set()) | ({"M"} if a.wm_policy else set()):
        raise ValueError("--timing takes V and/or W among --crl-arms (needs --crl) and M (needs --wm-policy)")
    if bool(a.wm) > bool(a.wm_policy) or (a.wm_policy and a.arm_wm == "none"):
        raise ValueError("--wm needs --wm-policy, and --wm-policy needs --arm-wm")
    if "W" in a.crl_arms.split(",") and not a.crl_control:
        raise ValueError("arm W needs --crl-control")
    outcome_config = json.loads(Path(a.outcome).read_text()) if a.outcome else None
    if outcome_config is not None and (a.learn or a.study or a.eps or not a.store):
        raise ValueError("outcome comparison freezes Dyn, owns exploration and requires --store 1")
    if outcome_config is not None and not a.rt:
        raise ValueError("outcome experiment requires --rt 1")
    from couch.adapter.fleet import make
    from couch.adapter.sm64_rt import RtFleet
    from couch.agent.hud import Reader
    from couch.agent.motor import Dyn, Flow, Foot, Head, Labels, Learner, Proposer, Store, Study
    from couch.agent.policy import grow
    from couch.agent.play import bodies, drive
    from couch.agent.player import Grounder, Notebook, Player
    from couch.agent.replay import Tokens
    from couch.agent.s2 import S2, Local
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
    env = RtFleet(a.envs, run / "sims", a.seed, tick_hz=a.hz, buttons=buttons, gpus=gpus) if a.rt else make(a.envs, run / "sims", a.seed, shards=min(8, a.envs), buttons=buttons, gpus=gpus)
    if a.learner:
        return learn(a, env, run, cfg, buttons)
    s2 = route = ground = writer = outcome = verifier = loop = luna = hands3d = world = fit3 = g3 = None
    try:
        tokens = Tokens().to(dev)
        tokens.load_state_dict({k[7:]: v for k, v in torch.load(a.tokens, map_location="cpu", weights_only=False)["net"].items() if k.startswith("tokens.")})
        foot, flow, dyn = Foot().to(dev).eval(), Flow(env.factors).to(dev).eval(), Dyn(env.factors).to(dev).eval()
        foot.load_state_dict(torch.load(f"{a.heads}/foot/foot_head.pt", map_location=dev))
        flow.load_state_dict(torch.load(f"{a.heads}/flow/flow_head.pt", map_location=dev))
        sd = torch.load(a.dyn, map_location=dev)
        dyn.load_state_dict(grow(dyn.state_dict(), sd.get("dyn", sd)), strict=False)
        if a.resume and (run / "dyn.pt").exists():
            dyn.load_state_dict(torch.load(run / "dyn.pt", map_location=dev)["dyn"])
        pointer = None
        if a.head and not a.point:
            head = Head().to(dev).eval()
            sd = torch.load(a.head, map_location=dev)
            head.load_state_dict(sd.get("state", sd))
            pointer = Proposer(head, a.envs)
        elif a.point:
            if a.thinker == "local":
                s2, models = Local(url=a.local_url, model=a.local_model, log=str(run / "s2_raw.jsonl"), workers=a.envs + 2, timeout=60.0, think=False, temperature=0.5), ((a.local_model, 100),)
                writer = S2(model=a.reflector, effort="medium", workers=2, timeout=300.0, log=str(run / "s2_reflect.jsonl"), max_weekly=99, base=BASE, limit=1) if a.reflector.startswith("gpt") else Local(model=a.reflector, workers=2, timeout=300.0, log=str(run / "s2_reflect.jsonl"), think=False, temperature=0.5)
            else:
                other = "gpt-6-luna" if a.model == "gpt-6.1-sol" else "gpt-6.1-sol"
                s2, models = S2(model=a.model, effort=a.effort, workers=a.envs + 2, timeout=120.0, log=str(run / "s2_raw.jsonl"), max_weekly=99, base=BASE, tier=a.tier or None, limit=a.inflight), ((a.model, a.weekly), (other, 99))
            reflex = None
            writer = writer if a.thinker == "local" else None
            if a.head:
                reflex = Head().to(dev).eval()
                sd = torch.load(a.head, map_location=dev)
                reflex.load_state_dict(sd.get("state", sd))
            notebook = Notebook(a.notebook or run / "notebook") if outcome_config is None else None
            if outcome_config is not None:
                books = {}
                keys = [f"{arm}/{i}" if outcome_config["mode"] == "frozen" else arm for i, arm in enumerate(outcome_config["arms"])]
                for key in dict.fromkeys(keys):
                    path = run / "notebook" / key
                    if not path.exists():
                        if a.notebook:
                            shutil.copytree(a.notebook, path)
                        else:
                            path.mkdir(parents=True)
                    books[key] = Notebook(path)
                notebook = [books[key] for key in keys]
                if a.thinker == "codex":
                    cap = min(a.weekly, outcome_config.get("weekly_cap", 44))
                    s2.max_weekly, models = cap, ((a.model, cap),)
            pointer = Player(s2, cfg["brief"].strip(), a.envs, buttons, env.factors, notebook, env.frame_hw, effort=a.effort, reflect=a.reflect, hz=a.hz or 10.0, head=reflex, models=models, reflector=(a.reflector, min(a.weekly, outcome_config.get("weekly_cap", 44)) if outcome_config is not None else 99) if writer is not None or a.thinker != "local" else None,
                             rel=a.thinker == "local", writer=writer, lanes=[m for m in a.lanes.split(",") if m] if a.thinker != "local" else ())
            pointer.concrete_intents = bool(a.concrete) or outcome_config is not None
        labels = learner = store = study = reader = None
        if a.learn or a.store or a.study:
            labels = Labels(a.envs, env.factors, dev)
        if a.learn and not a.study:
            learner = Learner(dyn, labels, range(a.envs))
        if a.store or a.study:
            store, reader = Store(run / "store", a.envs, env.factors), Reader(a.reader, dev)
        if a.study:
            study = Study(dyn, store, a.study_dev)
        ground = Grounder(Local(model=a.ground_model, log=str(run / "ground_raw.jsonl"), workers=2 * a.envs + 2, timeout=3.0 if a.fast else 10.0, temperature=0.0, max_tokens=80 if a.fast else 300, instructions="Answer only with the requested JSON."), a.envs, env.frame_hw, fast=bool(a.fast)) if grounded(a) else None
        student, starm = None, None
        if a.chain or a.chain_mode == "thinker":
            from couch.agent.chain import ChainPointer
            assert a.chain_mode != "thinker" or a.point, "--chain-mode thinker needs --point 1"
            pro = pointer if isinstance(pointer, Proposer) else None
            if pro is None:
                head = Head().to(dev).eval()
                sd = torch.load(a.head, map_location=dev)
                head.load_state_dict(sd.get("state", sd))
                pro = Proposer(head, a.envs)
            net = words = None
            if a.chain and a.chain_mode != "qwen":
                from couch.agent.student import load as load_student
                from couch.agent.words import Words
                net, words = load_student(a.student or STUDENT, dev), Words(str(dev))
            pointer = ChainPointer(a.chain or None, a.envs, pro, env.frame_hw, words=words, seed=a.seed, log=run, mode=a.chain_mode, student=net, player=pointer if a.chain_mode == "thinker" else None, buttons=buttons, factors=env.factors)
            pointer.cap(a.chain_cap)
            pointer.exits = bodies(a.arm_restart, a.envs)
            pointer.prime([x for x in a.timings.split(",") if x])
            if a.arrive:
                pointer.arrive = Grounder(Local(model=a.ground_model, log=str(run / "arrive_raw.jsonl"), workers=16, timeout=10.0, temperature=0.0, max_tokens=40, instructions="Answer only with the requested JSON."), a.envs, env.frame_hw)
        if a.student:
            from couch.agent.student import load as load_student
            from couch.agent.words import Words
            student = (load_student(a.student, dev), Words(str(dev)))
            starm = np.array([i % 4 in {int(x) for x in a.student_arm.split(",")} for i in range(a.envs)])
        sense = None
        if a.sense:
            from couch.agent.sense import load as load_sense
            sense = load_sense(a.hurt_head, a.danger_head, a.envs, dev, a.dealt_head)
        if outcome_config is not None:
            from couch.agent.outcome import Outcome
            outcome = Outcome(run, env.factors, a.envs, dev, a.seed, outcome_config)
        if a.luna != "none" and getattr(pointer, "arrive", None) is not None:
            from couch.agent.verify import Luna
            luna = Luna(run, a.luna, a.luna_cap, kinds=[k for k in a.luna_checks.split(",") if k], fx=a.verify_effect_model or None)
            if getattr(pointer, "arrive", None) is not None:
                pointer.luna = luna
        if a.verify:
            from couch.agent.verify import Verifier
            verifier = Verifier(run, a.envs, cap_per_hour=a.verify_cap, life_cap=a.life_cap, model=a.luna if a.luna != "none" else "gpt-6-luna", strong=a.verify_effect_model or None)
        if a.chain and a.ent and luna is not None and luna.sx is not None:
            from couch.agent.loop import Loop
            luna.kinds |= {"attempt", "identify"}
            if a.proto:
                from couch.perception.prototype import Prototype
            loop = Loop(run, a.envs, a.chain, luna, env.factors, proto=Prototype.load(a.proto) if a.proto else None)
        ents = None
        if a.ent:
            from couch.perception.entities import Entities, roster
            ros = roster(a.chain) if a.chain else []
            assert ros, "--ent needs --chain with a thinker-written \"entities\" list"
            ents = Entities(ros, a.envs, dev, det_device=a.ent_dev, hz=a.ent, size=a.ent_size, thr=a.ent_thr)
        route = Route(run, a.envs)
        if a.remap:
            from couch.adapter.remap import Schedule
            env.remap = route.remap = Schedule(a.envs, round(a.remap * 10), {int(x) for x in a.remap_held.split(",") if x}, run, a.seed, route.t - 2, tuple(1 + buttons.index(b) for b in ("A", "B", "Z")))
        if a.hands3d:
            from couch.agent.hands3d import Fit, Goal3, Hands, Source as Rows
            from couch.agent.local3d import Stub, World
            from couch.agent.player import schema
            if store is None:
                raise ValueError("--hands3d needs --store 1")
            arms3 = [x for x in a.arm3d.split(",") if x]
            arms3 = [arms3[i % len(arms3)] for i in range(a.envs)]
            ids = [f"{run.name}/{x}/i{i}/b{i}" for i, x in enumerate(arms3)]
            if a.goal3_term or a.goal3_fit:
                g3, p3 = Goal3(env.factors, scale=1.0, r=0.1).to(dev).eval(), Path(a.goal3) if a.goal3 else run / "goal3.pt"
                if p3.exists():
                    g3.load_state_dict(torch.load(p3, map_location=dev))
            hands3d = Hands(store, g3 if a.goal3_term else None, None, Stub(a.envs, env.frame_hw, ids, env.factors))
            if a.goal3_fit:
                fit3 = Fit(g3, Rows(store, hands3d.win), dev)
                if hands3d.term is not None:
                    hands3d.term.lock = fit3.lock
                fit3.start()
            if a.atlas:
                player = pointer if isinstance(pointer, Player) else getattr(pointer, "player", None)
                world = World(run, a.envs, arms3, hands3d.source, a.atlas, ids, hands=hands3d, store=store, hz=a.hz or 10.0, every=a.goal_every, log=bool(a.goal3d_log), thinker=player is not None, seed=a.seed, dev=dev, fit=fit3)
                if player is not None:
                    player.atlas, player.schema = world, schema(player.buttons, True)
        crl = None
        if a.crl or a.xp or a.wm_policy:
            from couch.agent.scorer import Scorer
            from couch.agent.crl import CRL, Prop
            from couch.agent.wmp import load as load_wm
            wm, wpol = load_wm(a.wm or None, a.wm_policy, dev) if a.wm_policy else (None, None)
            if a.prop and not (a.crl or a.wm_policy):
                raise ValueError("--prop needs --crl or --wm-policy")
            xpath = a.xp_model or a.crl or None
            crl = Scorer(a.envs, env.factors, buttons, [b for b in buttons if not b.startswith("C_") and b != "START"], run, a.seed, a.xp, tuple(a.crl_arms.split(",")) if a.crl else ("C",), CRL.load(a.crl, dev) if a.crl else None, route.t,
                         path=a.crl or None, xmodel=CRL.load(xpath, dev) if xpath and xpath != a.crl and Path(xpath).exists() else None, xpath=xpath, cmodel=CRL.load(a.crl_control, dev) if a.crl_control else None, cpath=a.crl_control or None, ret=a.crl_ret,
                         prop=a.prop, phead=Prop.load(a.prop_head, dev) if a.prop and a.prop_head else None, ptwin=Prop.load(a.prop_twin, dev) if a.prop and a.prop_twin else None,
                         timing=tuple(x for x in a.timing.split(",") if x), tk=a.timing_k, tmargin=a.timing_margin, tterms=tuple(("death", "hit", "dealt", "milestone").index(x) for x in a.timing_terms.split(",") if x), ents=bool(a.ent_price), strike=bool(a.strike),
                         wm=wm, wpol=wpol, wpath=a.wm_policy or None, warm=bodies(a.arm_wm, a.envs) if wm is not None else None, wbeta=a.wm_beta)
        out = drive(env, run, a.minutes, tokens, foot, flow, dyn, pointer, labels, learner, seed=a.seed, film=a.film, hz=0.0 if a.rt else a.hz, watch=route, save=run / "dyn.pt" if a.learn and not a.study else None, still=bool(a.still),
                    store=store, reader=reader, study=study, ground=ground, dodge=bool(a.dodge), avoid=bool(a.avoid), samples=a.samples, support=a.support, afloat=tuple(b for b in a.afloat.split(",") if b), act=tuple(b for b in a.act.split(",") if b), eps=a.eps, jitter=a.jitter, sense=sense, keep=a.keep, fast=a.fast, student=student, starm=starm, device=a.device, outcome=outcome,
                    verifier=verifier, ask_floor=a.ask_floor, tick0=route.t, crl=crl, luna=luna, ents=ents, loop=loop, hands3d=hands3d, world=world)
        if pointer is not None:
            earlier = json.loads((run / "answers.json").read_text()) if (run / "answers.json").exists() else []
            json.dump(earlier + pointer.answers, open(run / "answers.json", "w"), default=str)
        res = out | ({"deadline": env.deadline_stats()} if a.rt else {}) | {"best_stage": route.best.tolist(), "before_death": route.clean.tolist(), "died": route.died.tolist(), "stars": route.stars.tolist(), "star_events": route.events} | ({"map": route.remap.maps.tolist(), "map_changes": route.remap.changes} if route.remap is not None else {})
        json.dump(res, open(run / "meta.json", "w"), indent=1)
        print(json.dumps(res), flush=True)
    finally:
        if route is not None:
            route.flush()
            route.save()
        if fit3 is not None:
            fit3.stop = True
            fit3.join(30)
        if g3 is not None:
            torch.save(g3.state_dict(), run / "goal3.pt")
        env.close()
        if s2 is not None:
            s2.close()
        if ground is not None:
            ground.local.close()
        if getattr(pointer, "arrive", None) is not None:
            pointer.arrive.local.close()
        if writer is not None:
            writer.close()
        if verifier is not None:
            verifier.close()
        if luna is not None:
            luna.close()


if __name__ == "__main__":
    main()
