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
        self.s2 = S2(model=args.model, effort="medium", workers=args.envs + 2, timeout=60, max_weekly=args.cap, log=str(self.root / "thinker.jsonl"))
        if self.s2.weekly is None or self.s2.weekly >= args.cap:
            self.s2.close()
            raise RuntimeError("thinker meter unavailable or cap exhausted")
        self.meter0 = self.s2.weekly
        self.learner = Learner(agent.feat, args.learn_device, args.seed, args.experience or None, not args.frozen)
        if args.experience:
            meta = Path(args.experience).with_suffix(".json")
            if meta.exists():
                self.words.restore(torch.load(Path(args.experience).with_suffix(".words.pt"), weights_only=False))
        self.search_agent = load(args.ckpt, 1, args.search_device, learn=False, replay=False, plan=1)
        self.search_net = Net(agent.feat).to(args.search_device).eval()
        self.search = Search(self.search_agent, self.search_net, args.seed)
        self.neural = [Net(agent.feat).to(agent.dev).eval() for _ in range(args.envs)]
        self.work, self.planning, self.disk = ThreadPoolExecutor(args.envs + 2), ThreadPoolExecutor(1), ThreadPoolExecutor(1)
        self.jobs, self.active, self.recent = [None] * args.envs, [None] * args.envs, [[] for _ in range(args.envs)]
        self.epochs = np.zeros(args.envs, int)
        self.death_at = np.full(args.envs, -1)
        self.history, self.pending_grades, self.next_ask = [], {}, np.full(args.envs, 30)
        self.seq, self.last_meter, self.meter_job, self.stats = 0, time.monotonic(), None, {"plans": 0, "invalid": 0, "success": 0, "failure": 0, "unknown": 0, "admitted": 0, "student": 0}
        if args.experience:
            meta = Path(args.experience).with_suffix(".json")
            if meta.exists():
                saved = json.loads(meta.read_text())
                self.history, self.seq = saved["history"], saved["seq"]
        self.start_seq = self.seq
        self.initial = self.learner.birth
        self.frozen_history = copy.deepcopy(self.history)
        self.start_hash = digest(self.learner.nets.state_dict())
        selected = self.initial if args.arm == "parent" else self.learner.published[0][int(args.arm == "shuffled")]
        self.selected_hash = digest(selected)
        self.base_hash = digest(agent.state_dict())
        self.t = 0

    def plan(self, i, t, images):
        memory = self.frozen_history[-8:] + [r for r in self.history[len(self.frozen_history):] if r["body"] == i][-3:] if self.args.frozen else [r for r in self.history[-24:] if r["body"] == i][-6:] + self.history[-8:]
        prompt = PLAN + "\nBRIEF\n" + self.brief + "\nAVAILABLE BUTTONS\n" + str(BUTTONS[:NB]) + "\nOWN ATTEMPT MEMORY\n" + json.dumps(memory)
        answer = self.s2.ask(prompt, images, schema=PLAN_SCHEMA, key=f"plan:{i}:{t}", cap=self.args.cap).result(70)
        programs = compile_plan(answer, BUTTONS[:NB])
        text = answer["skill"].strip() + ": " + answer["condition"].strip()
        gid = self.words.ids([text])[0]
        return answer, programs, self.words.vectors([gid])[0].numpy(), t

    def select(self, answer, programs, goal, asked, feat):
        states, updates = self.learner.published
        state = self.initial if self.args.arm == "parent" else states[int(self.args.arm == "shuffled")]
        self.search_net.load_state_dict(state)
        own, noises = self.search.propose(feat, goal, self.args.trial_ticks)
        own = list(own)
        candidates = (programs if self.args.programs else []) + own
        priors = np.array(([.5, .25] if self.args.programs else []) + ([.25 / len(own)] * len(own) if self.args.programs else [1 / len(own)] * len(own)))
        pick, scores = self.search.choose(feat, goal, candidates, priors, not self.args.frozen)
        source = "thinker" if self.args.programs and pick < len(programs) else "weights"
        return {"plan": answer, "goal": goal, "asked": asked, "pads": candidates[pick], "candidates": candidates,
                "pick": pick, "source": source, "scores": scores, "updates": updates,
                "noise": None if source == "thinker" else noises[pick - (len(programs) if self.args.programs else 0)], "motor_state": state,
                "motor_hash": digest(state), "search_feat": feat}

    def judge(self, trial):
        ids = np.unique(np.rint(np.linspace(0, len(trial["frames"]) - 1, min(17, len(trial["frames"])))).astype(int))
        frames = [trial["frames"][j] for j in ids]
        ticks = [int(j) for j in ids]
        plan = trial["plan"]
        text = JUDGE + "\nCOMMITTED CONDITION\n" + plan["condition"] + "\nPROPOSED NEXT PREREQUISITE\n" + plan["next"]
        key = f"attempt:{trial['id']}"
        order = np.random.default_rng(trial["id"]).permutation(len(frames)).tolist()
        forward = self.s2.ask(text + f"\nFINAL OBSERVATION NUMBER\n{len(frames) - 1}", [frames[0]] + frames, schema=JUDGE_SCHEMA, key=key, cap=self.args.cap)
        shuffled = self.s2.ask(text + f"\nFINAL OBSERVATION NUMBER\n{order.index(len(frames) - 1)}", [frames[0]] + [frames[j] for j in order], schema=JUDGE_SCHEMA, key=key + ":permuted", cap=self.args.cap)
        answer, check = forward.result(70), shuffled.result(70)
        y, until, states = agree(answer, check, order, ticks, trial["interrupted"])
        control = None
        if trial["id"] <= self.start_seq + 4:
            same = self.s2.ask(text + f"\nFINAL OBSERVATION NUMBER\n{len(frames) - 1}", [frames[0]] * (len(frames) + 1), schema=JUDGE_SCHEMA, key=key + ":identical", cap=self.args.cap).result(70)
            control = same
            sy, _ = label(same, ticks)
            if sy == 1.:
                y, until = None, None
        return {"answer": answer, "permuted": check, "order": order, "consensus": states, "identical": control, "frame_ticks": ticks, "outcome": y, "until": until}

    def finish(self, i, t, frame, why=None):
        tr, self.active[i] = self.active[i], None
        tr["frames"].append(frame.copy())
        tr["end"], tr["interrupted"] = t, why is not None
        fields = {k: tr[k] for k in ("id", "body", "start", "end", "plan", "asked", "pick", "source", "scores", "updates", "interrupted", "motor_hash", "motor_path")}
        record(self.root / "attempts.jsonl", fields)
        self.disk.submit(np.savez_compressed, self.root / "attempts" / f"{tr['id']}.npz", feat=np.asarray(tr["feat"], np.float16), base=np.asarray(tr["base"], np.float16),
                         goal=tr["goal"], pads=np.asarray(tr["executed"], np.uint8), frames=np.asarray(tr["frames"], np.uint8), proposed=tr["pads"],
                         noise=np.array([]) if tr["noise"] is None else tr["noise"], search_feat=tr["search_feat"], **{f"candidate_{j}": c for j, c in enumerate(tr["candidates"])})
        self.pending_grades[tr["id"]] = (tr, self.work.submit(self.judge, tr))
        self.next_ask[i] = t + 10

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
            self.stats["unknown" if y is None else "success" if y else "failure"] += 1
            summary = {"id": rid, "body": tr["body"], "skill": tr["plan"]["skill"], "condition": tr["plan"]["condition"],
                       "why": tr["plan"]["why"], "next": tr["plan"]["next"], "note": tr["plan"].get("note", ""),
                       "executed": describe_pads(tr["executed"], BUTTONS[:NB]), "source": tr["source"], **result}
            self.history.append(summary)
            record(self.root / "outcomes.jsonl", summary)
            if y is not None:
                n = min(int(until), len(tr["executed"]))
                if n > 0:
                    row = {"id": rid, "body": tr["body"], "skill": tr["plan"]["skill"], "condition": tr["plan"]["condition"], "goal": tr["goal"],
                           "feat": np.asarray(tr["feat"], np.float32), "base": np.asarray(tr["base"], np.float32), "pads": np.asarray(tr["executed"], np.uint8),
                           "y": y, "motor_until": n, "horizon": len(tr["pads"]), "evidence": result["answer"]["evidence"], "propensity": tr["scores"]["propensity"]}
                    self.stats["admitted"] += int(self.learner.add(row))

    def tick(self, t, frames, feat, base, first, dark, fallback, events):
        self.t = t
        for event in events:
            if event["kind"] == "death":
                self.death_at[event["body"]] = max(self.death_at[event["body"]], event["b"])
                for trial, future in self.pending_grades.values():
                    if trial["body"] == event["body"] and trial["start"] <= event["b"] and trial["end"] >= event["a"]:
                        trial["interrupted"] = True
        self.settle()
        self.learner.check()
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
            if t % 10 == 0:
                self.recent[i] = (self.recent[i] + [frames[i].copy()])[-4:]
            tr = self.active[i]
            if tr is not None and (first[i] or i in dead or len(tr["executed"]) == len(tr["pads"])):
                self.finish(i, t, frames[i], "boundary" if first[i] or i in dead else None)
                tr = None
            job = self.jobs[i]
            if job is not None and job[1].done():
                try:
                    data = job[1].result()
                    if job[2] != self.epochs[i]:
                        raise ValueError("plan crossed a natural restart")
                    if job[0] == "plan":
                        self.jobs[i] = ("search", self.planning.submit(self.select, *data, feat[i].copy()), self.epochs[i])
                    else:
                        self.jobs[i] = None
                        if t - data["asked"] > 300 or data["asked"] < self.death_at[i] or first[i] or dark[i]:
                            self.stats["invalid"] += 1
                        else:
                            self.seq += 1
                            tr = data | {"id": self.seq, "body": i, "start": t, "feat": [], "base": [], "frames": [], "executed": []}
                            self.active[i] = tr
                            state = tr.pop("motor_state")
                            self.neural[i].load_state_dict(state)
                            path = self.root / "weights" / f"{tr['motor_hash']}.pt"
                            tr["motor_path"] = str(path.resolve())
                            if not path.exists():
                                self.disk.submit(torch.save, state, path)
                            self.stats["student"] += int(tr["source"] == "weights")
                except Exception as e:
                    self.jobs[i] = None
                    self.next_ask[i] = t + 30
                    self.stats["invalid"] += 1
                    record(self.root / "errors.jsonl", {"body": i, "t": t, "error": repr(e)})
            if tr is not None:
                j = len(tr["executed"])
                if tr["source"] == "weights":
                    with torch.no_grad():
                        to = lambda x: torch.as_tensor(x, device=self.agent.dev).float()[None]
                        logits = self.neural[i].logits(to(feat[i]), to(tr["goal"]), to([j / 10, (len(tr["pads"]) - j) / 10]), to(base[i]))
                        out[i] = draw(logits, to(tr["noise"][j]))[0].cpu().numpy()
                else:
                    out[i] = tr["pads"][j]
                tr["feat"].append(feat[i].copy())
                tr["base"].append(base[i].copy())
                tr["frames"].append(frames[i].copy())
                tr["executed"].append(out[i].copy())
            elif self.jobs[i] is None and t >= self.next_ask[i] and not dark[i] and not any(r["body"] == i for r, f in self.pending_grades.values()):
                self.jobs[i] = ("plan", self.work.submit(self.plan, i, t, list(self.recent[i])), self.epochs[i])
                self.stats["plans"] += 1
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
        selected = self.initial if self.args.arm == "parent" else self.learner.published[0][int(self.args.arm == "shuffled")]
        if self.args.frozen and (end_hash != self.start_hash or digest(selected) != self.selected_hash) or digest(self.agent.state_dict()) != self.base_hash:
            raise RuntimeError("a frozen network changed")
        self.disk.shutdown(wait=True)
        if not self.args.frozen:
            torch.save(self.words.state(), self.root / "experience.words.pt")
        (self.root / ("read.json" if self.args.frozen else "experience.json")).write_text(json.dumps({"history": self.history, "seq": self.seq, "parent": self.args.ckpt, "stats": self.stats, "meter0": self.meter0, "meter1": self.s2.weekly}))
        (self.root / "hashes.json").write_text(json.dumps({"start": self.start_hash, "end": end_hash, "base": self.base_hash, "selected_start": self.selected_hash,
                                                         "selected_end": digest(selected), "frozen": bool(self.args.frozen)}))
        (self.root / "learning_trace.json").write_text(json.dumps(self.learner.trace))
        self.s2.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--experience", default="")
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
            fallback = agent.act()
            act = practice.tick(t, frames, feat.float().cpu().numpy(), base.float().cpu().numpy(), first, dark, fallback, events)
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
