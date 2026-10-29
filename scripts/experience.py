import argparse
import copy
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from couch.agent.experience import JUDGE, JUDGE_SCHEMA, PLAN, PLAN_SCHEMA, Learner, Net, Search, agree, compile_plan, draw, label, record
from couch.agent.s2 import S2
from couch.agent.player import words as describe_pads
from couch.agent.squirrel import NB, load
from couch.agent.words import Words
from couch.configs import load as config
from squirrel import Archive, BUTTONS, Senses, Telem, pads


def digest(state):
    import hashlib
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class Practice:
    def __init__(self, args, agent, brief):
        self.args, self.agent, self.brief = args, agent, brief
        self.root = Path(args.run)
        (self.root / "attempts").mkdir(exist_ok=True)
        (self.root / "weights").mkdir(exist_ok=True)
        self.words = Words()
        self.s2 = S2(model=args.model, effort="medium", workers=4 * args.envs + 2, timeout=60, max_weekly=args.cap, log=str(self.root / "thinker.jsonl"))
        if self.s2.weekly is None or self.s2.weekly >= args.cap:
            self.s2.close()
            raise RuntimeError("thinker meter unavailable or cap exhausted")
        self.meter0 = self.s2.weekly
        self.learner = Learner(agent.feat, args.learn_device, args.seed, args.experience or None, not args.frozen, agent.stick)
        if args.experience:
            meta = Path(args.experience).with_suffix(".json")
            if meta.exists():
                self.words.restore(torch.load(Path(args.experience).with_suffix(".words.pt"), weights_only=False))
        self.search_agent = load(args.ckpt, 1, args.search_device, learn=False, replay=False, plan=1)
        self.search_net = Net(agent.feat, agent.stick).to(args.search_device).eval()
        self.search = Search(self.search_agent, self.search_net, args.seed)
        self.neural = [Net(agent.feat, agent.stick).to(agent.dev).eval() for _ in range(args.envs)]
        self.work, self.planning, self.disk = ThreadPoolExecutor(2 * args.envs + 2), ThreadPoolExecutor(1), ThreadPoolExecutor(1)
        self.jobs, self.active, self.recent = [None] * args.envs, [None] * args.envs, [[] for _ in range(args.envs)]
        self.carry, self.tail, self.past = [None] * args.envs, [None] * args.envs, [[] for _ in range(args.envs)]
        self.want_plan, self.success_spans = np.ones(args.envs, bool), {}
        self.revisions = np.zeros(args.envs, int)
        self.retiring = {}
        self.rng = np.random.default_rng(args.seed)
        self.epochs = np.zeros(args.envs, int)
        self.death_at = np.full(args.envs, -1)
        self.history, self.pending_grades, self.next_ask = [], {}, np.full(args.envs, 30)
        self.seq, self.last_meter, self.meter_job, self.stats = 0, time.monotonic(), None, {"plans": 0, "invalid": 0, "success": 0, "failure": 0, "unknown": 0, "admitted": 0, "student": 0, "ungraded": 0, "duplicates": 0, "directed_ticks": 0}
        if args.experience:
            meta = Path(args.experience).with_suffix(".json")
            if meta.exists():
                saved = json.loads(meta.read_text())
                self.history, self.seq = saved["history"], saved["seq"]
        self.start_seq = self.seq
        self.initial = self.learner.birth
        self.override = None
        if args.motor_state:
            if not args.frozen or args.arm != "learn":
                raise ValueError("a motor snapshot override is for frozen learned-arm reads only")
            self.override = torch.load(args.motor_state, map_location="cpu", weights_only=False)
        self.frozen_history = copy.deepcopy(self.history)
        self.start_hash = digest(self.learner.nets.state_dict())
        selected = self.selected()
        self.selected_hash = digest(selected)
        self.base_hash = digest(agent.state_dict())
        self.t = 0

    def selected(self):
        if self.override is not None:
            return self.override
        return self.initial if self.args.arm == "parent" else self.learner.published[0][int(self.args.arm == "shuffled")]

    def plan(self, i, t, images, current=None):
        memory = self.frozen_history[-8:] + [r for r in self.history[len(self.frozen_history):] if r["body"] == i][-3:] if self.args.frozen else [r for r in self.history[-24:] if r["body"] == i][-6:] + self.history[-8:]
        memory = [dict(r, answer=r["answer"] if isinstance(r.get("answer"), dict) else {}) for r in memory]
        memory = [{**{k: r.get(k) for k in ("id", "skill", "condition", "why", "next", "note", "executed", "outcome")},
                   "observed": {k: r.get("answer", {}).get(k) for k in ("evidence", "next_enabled", "next_evidence", "onset_evidence")}} for r in memory]
        prompt = PLAN + "\nBRIEF\n" + self.brief + "\nAVAILABLE BUTTONS\n" + str(BUTTONS[:NB]) + "\nOWN ATTEMPT MEMORY\n" + json.dumps(memory) + "\nCURRENT COMMITTED GOAL\n" + json.dumps(current)
        answer = self.s2.ask(prompt, images, schema=PLAN_SCHEMA, key=f"plan:{i}:{t}", cap=self.args.cap).result(70)
        if answer.get("retain_goal"):
            if current is None:
                raise ValueError("cannot retain a missing goal")
            answer = dict(answer, **{k: current[k] for k in ("skill", "condition")})
        programs = compile_plan(answer, BUTTONS[:NB])
        text = answer["skill"].strip() + ": " + answer["condition"].strip()
        gid = self.words.ids([text])[0]
        return answer, programs, self.words.vectors([gid])[0].numpy(), t

    def select(self, answer, programs, goal, asked, feat, previous):
        states, updates = self.learner.published
        state = self.selected()
        self.search_net.load_state_dict(state)
        own, noises = self.search.propose(feat, goal, self.args.trial_ticks, previous)
        own = list(own)
        candidates = (programs if self.args.programs else []) + own
        priors = np.array(([.5, .25] if self.args.programs else []) + ([.25 / len(own)] * len(own) if self.args.programs else [1 / len(own)] * len(own)))
        pick, scores = self.search.choose(feat, goal, candidates, priors, not self.args.frozen)
        source = "thinker" if self.args.programs and pick < len(programs) else "weights"
        return {"plan": answer, "goal": goal, "asked": asked, "pads": candidates[pick], "candidates": candidates,
                "pick": pick, "source": source, "scores": scores, "updates": updates,
                "noise": None if source == "thinker" else noises[pick - (len(programs) if self.args.programs else 0)], "motor_state": state,
                "motor_hash": digest(state), "search_feat": feat, "search_previous": previous.copy(), "limit": len(candidates[pick]), "fresh": True}

    def continue_goal(self, i, feat):
        old = self.carry[i]
        states, updates = self.learner.published
        state = self.selected()
        return {"plan": old["plan"], "goal": old["goal"], "asked": old["asked"], "reference": old["reference"], "pads": None, "candidates": [],
                "pick": 0, "source": "weights", "scores": {"scores": [], "probabilities": [1.], "propensity": 1., "search": False}, "updates": updates,
                "noise": self.rng.random((self.args.trial_ticks, 2 + NB)).astype(np.float32), "motor_state": state,
                "motor_hash": digest(state), "search_feat": feat.copy(), "search_previous": np.array([]), "limit": self.args.trial_ticks, "fresh": False}

    def begin(self, data, i, t, frame):
        self.seq += 1
        old = self.carry[i]
        retain = old is not None and old["plan"]["condition"] == data["plan"]["condition"]
        if self.args.retire_completed:
            retain = retain and (not data["fresh"] or data["plan"].get("retain_goal", False))
            if data["fresh"] and data["plan"].get("retain_goal") and not retain:
                raise ValueError("retained goal is no longer current")
        goal_id = old["goal_id"] if retain else self.seq
        tail = self.tail[i]
        same = tail is not None and tail["end"] == t and tail["goal_id"] == goal_id and not tail["interrupted"]
        n = min(20, len(tail["executed"])) if same else 0
        tr = data | {"id": self.seq, "goal_id": goal_id, "body": i, "start": t - n, "issued": t, "prefix": n,
                     **{k: list(tail[k][-n:]) if n else [] for k in ("feat", "base", "executed", "clock", "previous")},
                     "frames": list(tail["frames"][-n - 1:-1]) if n else []}
        tr["reference"] = old["reference"] if retain else data.get("reference", frame.copy())
        context = [x for tick, x in self.past[i] if tick < t - n]
        context = context[-20:]
        tr["context"] = [context[j] for j in np.unique(np.rint(np.linspace(0, len(context) - 1, min(5, len(context)))).astype(int))]
        self.carry[i] = {k: tr[k] for k in ("plan", "goal", "asked", "reference", "goal_id")}
        self.active[i] = tr
        state = tr.pop("motor_state")
        self.neural[i].load_state_dict(state)
        path = self.root / "weights" / f"{tr['motor_hash']}.pt"
        tr["motor_path"] = str(path.resolve())
        if not path.exists():
            self.disk.submit(torch.save, state, path)
        self.stats["student"] += int(tr["source"] == "weights")
        return tr

    def judge(self, trial):
        ids = np.unique(np.rint(np.linspace(0, len(trial["frames"]) - 1, min(25, len(trial["frames"])))).astype(int))
        frames = [trial["frames"][j] for j in ids]
        ticks = [int(j) for j in ids]
        plan = trial["plan"]
        text = JUDGE + "\nCOMMITTED CONDITION\n" + plan["condition"] + "\nPROPOSED NEXT PREREQUISITE\n" + plan["next"] + f"\nCONTEXT IMAGE COUNT\n{len(trial['context'])}"
        key = f"attempt:{trial['id']}"
        order = np.random.default_rng(trial["id"]).permutation(len(frames)).tolist()
        prefix = [trial["reference"]] + trial["context"]
        forward = self.s2.ask(text + f"\nCREDIT START OBSERVATION NUMBER\n0\nFINAL OBSERVATION NUMBER\n{len(frames) - 1}", prefix + frames, schema=JUDGE_SCHEMA, key=key, cap=self.args.cap)
        shuffled = self.s2.ask(text + f"\nCREDIT START OBSERVATION NUMBER\n{order.index(0)}\nFINAL OBSERVATION NUMBER\n{order.index(len(frames) - 1)}", prefix + [frames[j] for j in order], schema=JUDGE_SCHEMA, key=key + ":permuted", cap=self.args.cap)
        answer, check = forward.result(70), shuffled.result(70)
        y, until, states = agree(answer, check, order, ticks, trial["interrupted"])
        control = None
        if trial["id"] <= self.start_seq + 4:
            same = self.s2.ask(text + f"\nCREDIT START OBSERVATION NUMBER\n0\nFINAL OBSERVATION NUMBER\n{len(frames) - 1}", [trial["reference"]] * (len(frames) + len(prefix)), schema=JUDGE_SCHEMA, key=key + ":identical", cap=self.args.cap).result(70)
            control = same
            sy, _ = label(same, ticks)
            if sy == 1.:
                y, until = None, None
        return {"answer": answer, "permuted": check, "order": order, "consensus": states, "identical": control, "frame_ticks": ticks, "outcome": y, "until": until}

    def finish(self, i, t, frame, why=None):
        tr, self.active[i] = self.active[i], None
        tr["frames"].append(frame.copy())
        tr["end"], tr["interrupted"] = t, why is not None
        self.tail[i] = tr if why is None else None
        fields = {k: tr[k] for k in ("id", "goal_id", "body", "start", "issued", "prefix", "end", "plan", "asked", "fresh", "pick", "source", "scores", "updates", "interrupted", "motor_hash", "motor_path")}
        record(self.root / "attempts.jsonl", fields)
        self.disk.submit(np.savez_compressed, self.root / "attempts" / f"{tr['id']}.npz", feat=np.asarray(tr["feat"], np.float16), base=np.asarray(tr["base"], np.float16),
                         goal=tr["goal"], pads=np.asarray(tr["executed"], np.uint8), frames=np.asarray(tr["frames"], np.uint8), proposed=np.array([]) if tr["pads"] is None else tr["pads"],
                         clock=np.asarray(tr["clock"], np.float32), reference=tr["reference"], context=np.asarray(tr["context"], np.uint8),
                         previous=np.asarray(tr["previous"], np.uint8), search_previous=tr["search_previous"],
                         noise=np.array([]) if tr["noise"] is None else tr["noise"], search_feat=tr["search_feat"], **{f"candidate_{j}": c for j, c in enumerate(tr["candidates"])})
        if sum(r["body"] == i for r, f in self.pending_grades.values()) < 2:
            self.pending_grades[tr["id"]] = (tr, self.work.submit(self.judge, tr))
        else:
            self.stats["ungraded"] += 1
            record(self.root / "ungraded.jsonl", {"id": tr["id"], "body": i, "reason": "bounded grading backlog"})
        self.next_ask[i] = t + 10

    def retire(self, tr, until):
        i = tr["body"]
        current = self.carry[i]
        if not self.args.retire_completed or current is None or current["goal_id"] != tr["goal_id"]:
            return False
        self.revisions[i] += 1
        self.retiring[i] = tr["goal_id"]
        self.carry[i], self.tail[i] = None, None
        self.want_plan[i], self.next_ask[i] = True, 0
        record(self.root / "retired.jsonl", {"id": tr["id"], "body": i, "goal_id": tr["goal_id"], "condition": tr["plan"]["condition"],
                                            "attained": tr["start"] + until, "received": self.t, "revision": int(self.revisions[i])})
        return True

    def settle(self, final=False):
        for rid, (tr, future) in list(self.pending_grades.items()):
            if not future.done() or not final and self.t < tr["end"] + 80:
                continue
            del self.pending_grades[rid]
            try:
                result = future.result()
            except Exception as e:
                result = {"outcome": None, "until": None, "error": repr(e)}
            if tr["interrupted"] or final and self.t < tr["end"] + 80:
                result.update(outcome=None, until=None, censored="interrupted or incomplete delayed-death window")
            y, until = result["outcome"], result["until"]
            if y == 1.:
                lo = max(j for j, s in zip(result["frame_ticks"], result["consensus"]) if j < until and s == "false") + tr["start"]
                hi = tr["start"] + until
                key = (tr["body"], tr["plan"]["condition"])
                spans = self.success_spans.setdefault(key, [])
                if any(max(lo, a) <= min(hi, b) for a, b in spans):
                    y, until = None, None
                    result.update(outcome=None, until=None, censored="overlapping success onset")
                    self.stats["duplicates"] += 1
                else:
                    spans.append((lo, hi))
            if y == 1. and not final:
                self.retire(tr, until)
            self.want_plan[tr["body"]] = True
            self.stats["unknown" if y is None else "success" if y else "failure"] += 1
            summary = {"id": rid, "goal_id": tr["goal_id"], "body": tr["body"], "skill": tr["plan"]["skill"], "condition": tr["plan"]["condition"],
                       "why": tr["plan"]["why"], "next": tr["plan"]["next"], "note": tr["plan"].get("note", ""),
                       "executed": describe_pads(tr["executed"], BUTTONS[:NB]), "source": tr["source"], **result}
            self.history.append(summary)
            record(self.root / "outcomes.jsonl", summary)
            if y is not None:
                n = min(int(until), len(tr["executed"]))
                if n > 0:
                    row = {"id": rid, "body": tr["body"], "skill": tr["plan"]["skill"], "condition": tr["plan"]["condition"], "goal": tr["goal"],
                           "feat": np.asarray(tr["feat"], np.float32), "base": np.asarray(tr["base"], np.float32), "pads": np.asarray(tr["executed"], np.uint8),
                           "y": y, "motor_until": n, "horizon": tr["limit"], "clock": np.asarray(tr["clock"], np.float32),
                           "previous": np.asarray(tr["previous"], np.uint8),
                           "evidence": result["answer"]["evidence"], "propensity": tr["scores"]["propensity"]}
                    self.stats["admitted"] += int(self.learner.add(row))

    def tick(self, t, frames, feat, base, first, dark, fallback, events, previous):
        self.t = t
        for event in events:
            if event["kind"] == "death":
                self.death_at[event["body"]] = max(self.death_at[event["body"]], event["b"])
                for trial, future in self.pending_grades.values():
                    if trial["body"] == event["body"] and trial["start"] <= event["b"] and trial["end"] >= event["a"]:
                        trial["interrupted"] = True
        self.settle()
        self.learner.check()
        fallen = {e["body"] for e in events if e["kind"] == "death"}
        dead = {e["body"] for e in events if e["kind"] == "death" and self.active[e["body"]] is not None and self.active[e["body"]]["start"] <= e["b"]}
        out = fallback.copy()
        if time.monotonic() - self.last_meter > 30 and self.meter_job is None:
            self.meter_job = self.work.submit(self.s2.meter)
            self.last_meter = time.monotonic()
        if self.meter_job is not None and self.meter_job.done():
            meter = self.meter_job.result()
            self.meter_job = None
            if meter is None or meter >= self.args.cap:
                raise RuntimeError("thinker spend cap or unavailable meter")
        for i in range(len(frames)):
            if first[i]:
                self.epochs[i] += 1
            if first[i] or i in fallen:
                self.carry[i], self.tail[i], self.past[i] = None, None, []
                self.want_plan[i] = True
            if t % 10 == 0:
                self.recent[i] = (self.recent[i] + [frames[i].copy()])[-4:]
            tr = self.active[i]
            retired = self.retiring.pop(i, None)
            if tr is not None and retired == tr["goal_id"]:
                self.finish(i, t, frames[i], "goal_completed")
                self.next_ask[i] = 0
                tr = None
            if tr is not None and (first[i] or i in dead or len(tr["executed"]) - tr["prefix"] == tr["limit"]):
                self.finish(i, t, frames[i], "boundary" if first[i] or i in dead else None)
                tr = None
            job = self.jobs[i]
            if job is not None and job[1].done() and (job[0] == "plan" or tr is None):
                try:
                    data = job[1].result()
                    if job[2] != self.epochs[i]:
                        raise ValueError("plan crossed a natural restart")
                    if job[3] != self.revisions[i]:
                        self.jobs[i] = None
                        self.next_ask[i] = 0
                        self.want_plan[i] = True
                        self.stats["invalid"] += 1
                        record(self.root / "errors.jsonl", {"body": i, "t": t, "error": "plan predates completed goal", "revision": int(job[3])})
                        data = None
                    if data is None:
                        pass
                    elif job[0] == "plan":
                        self.jobs[i] = ("search", self.planning.submit(self.select, *data, feat[i].copy(), previous[i].copy()), self.epochs[i], int(self.revisions[i]))
                    else:
                        self.jobs[i] = None
                        if t - data["asked"] > 300 or data["asked"] < self.death_at[i] or first[i] or dark[i]:
                            self.stats["invalid"] += 1
                            self.want_plan[i] = True
                        else:
                            tr = self.begin(data, i, t, frames[i])
                except Exception as e:
                    self.jobs[i] = None
                    self.next_ask[i] = t + 30
                    self.want_plan[i] = True
                    self.stats["invalid"] += 1
                    record(self.root / "errors.jsonl", {"body": i, "t": t, "error": repr(e)})
            if tr is None and self.carry[i] is not None and not first[i] and i not in dead:
                tr = self.begin(self.continue_goal(i, feat[i]), i, t, frames[i])
            if tr is not None:
                j = len(tr["executed"]) - tr["prefix"]
                clock = [j / 10, (tr["limit"] - j) / 10]
                if tr["source"] == "weights":
                    with torch.no_grad():
                        to = lambda x: torch.as_tensor(x, device=self.agent.dev).float()[None]
                        logits, keep = self.neural[i].control(to(feat[i]), to(tr["goal"]), to(clock), to(base[i]))
                        out[i] = draw(logits, to(tr["noise"][j]), torch.as_tensor(previous[i], device=self.agent.dev)[None], keep)[0].cpu().numpy()
                else:
                    out[i] = tr["pads"][j]
                tr["feat"].append(feat[i].copy())
                tr["base"].append(base[i].copy())
                tr["frames"].append(frames[i].copy())
                tr["executed"].append(out[i].copy())
                tr["clock"].append(clock)
                tr["previous"].append(previous[i].copy())
                self.stats["directed_ticks"] += 1
            self.past[i] = (self.past[i] + [(t, frames[i].copy())])[-60:]
            if self.jobs[i] is None and self.want_plan[i] and t >= self.next_ask[i] and not dark[i]:
                current = {k: self.carry[i]["plan"][k] for k in ("skill", "condition")} if self.carry[i] is not None else None
                self.jobs[i] = ("plan", self.work.submit(self.plan, i, t, list(self.recent[i]), current), self.epochs[i], int(self.revisions[i]))
                self.stats["plans"] += 1
                self.want_plan[i] = False
        return out

    def close(self):
        for i, tr in enumerate(self.active):
            if tr is not None:
                tr["interrupted"] = True
                self.finish(i, tr["start"] + len(tr["executed"]), tr["frames"][-1], "end_of_run")
        self.work.shutdown(wait=True)
        self.planning.shutdown(wait=True)
        self.settle(final=True)
        if not self.args.frozen:
            self.learner.save(self.root / "experience.pt")
        else:
            self.learner.pool.shutdown(wait=True)
        end_hash = digest(self.learner.nets.state_dict())
        selected = self.selected()
        if self.args.frozen and (end_hash != self.start_hash or digest(selected) != self.selected_hash) or digest(self.agent.state_dict()) != self.base_hash:
            raise RuntimeError("a frozen network changed")
        self.disk.shutdown(wait=True)
        if not self.args.frozen:
            torch.save(self.words.state(), self.root / "experience.words.pt")
        (self.root / ("read.json" if self.args.frozen else "experience.json")).write_text(json.dumps({"history": self.history, "seq": self.seq, "parent": self.args.ckpt, "stats": self.stats, "meter0": self.meter0, "meter1": self.s2.weekly}))
        (self.root / "hashes.json").write_text(json.dumps({"start": self.start_hash, "end": end_hash, "base": self.base_hash, "selected_start": self.selected_hash,
                                                         "selected_end": digest(selected), "selected_source": self.args.motor_state or self.args.experience,
                                                         "frozen": bool(self.args.frozen)}))
        (self.root / "learning_trace.json").write_text(json.dumps(self.learner.trace))
        self.s2.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--experience", default="")
    ap.add_argument("--motor-state", default="")
    ap.add_argument("--game", default="sm64")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--learn-device", default="cuda:1")
    ap.add_argument("--search-device", default="cuda:2")
    ap.add_argument("--gpus", default="2")
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--minutes", type=float, default=8)
    ap.add_argument("--trial-ticks", type=int, default=30)
    ap.add_argument("--seed", type=int, default=651029)
    ap.add_argument("--model", default="gpt-6.1-terra")
    ap.add_argument("--cap", type=float, default=9)
    ap.add_argument("--programs", type=int, default=1)
    ap.add_argument("--retire-completed", type=int, choices=(0, 1), default=1)
    ap.add_argument("--frozen", type=int, default=0)
    ap.add_argument("--arm", choices=("learn", "shuffled", "parent"), default="learn")
    a = ap.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_device(torch.device(a.device))
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=False)
    agent = load(a.ckpt, a.envs, a.device, learn=False, replay=False, plan=1, seed=a.seed)
    practice = Practice(a, agent, config(a.game)["brief"])
    senses = Senses(a.envs, a.device)
    from couch.adapter.fleet import make
    env = make(a.envs, run / "sims", a.seed, shards=min(4, a.envs), buttons=BUTTONS, gpus=tuple(int(g) for g in a.gpus.split(",")))
    telem, archive = Telem(run), Archive(run)
    (run / "config.json").write_text(json.dumps(vars(a)))
    frames = env.step(pads(agent.prev, a.envs))
    start, last = time.monotonic(), 0
    try:
        for t in range(round(a.minutes * 600)):
            first = env.dones()
            tok, lives, dark, events = senses(t, frames, first)
            agent.observe(tok, np.zeros(a.envs, np.float32), first)
            with torch.no_grad(), agent.amp():
                feat = torch.cat([agent.h, agent.z], -1)
                base = agent.actor(feat, torch.zeros_like(feat), torch.zeros(a.envs, device=agent.dev))
            previous = agent.prev.copy()
            fallback = agent.act()
            act = practice.tick(t, frames, feat.float().cpu().numpy(), base.float().cpu().numpy(), first, dark, fallback, events, previous)
            agent.prev, agent.held = act.copy(), np.zeros(a.envs, bool)
            archive.add(t, frames, act, lives, first)
            restart = np.zeros(a.envs, bool)
            for e in events:
                if e.get("gameover"):
                    restart[e["body"]] = True
            if restart.any():
                env.restart(restart)
            frames = env.step(pads(act, a.envs))
            telem.add(t, env.telem())
            if t - last >= 300:
                row = {"tick": t, "seconds": time.monotonic() - start, "updates": practice.learner.updates, "feedback": practice.stats, "learner": practice.learner.stats}
                record(run / "log.jsonl", row)
                print(json.dumps(row), flush=True)
                last = t
            if (run / "STOP").exists():
                break
            left = start + (t + 1) / 10 - time.monotonic()
            if left > 0:
                time.sleep(left)
    finally:
        env.close()
        telem.flush()
        archive.close()
        practice.close()
    (run / "meta.json").write_text(json.dumps({"ticks": t + 1, "body_hours": (t + 1) * a.envs / 36000, "stats": practice.stats, "updates": practice.learner.updates}))


if __name__ == "__main__":
    if not {"-h", "--help"} & set(sys.argv) and f"/runs/lab/{os.environ.get('LAB_CARD', '-')}/" not in str(Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card>")
    main()
