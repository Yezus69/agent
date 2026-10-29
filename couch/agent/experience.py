import copy
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from couch.agent.player import STICKS, program
from couch.agent.squirrel import NA, NB, STICK, logp_ent, onehot, policy, sample


PLAN = """You are the thinking part of a continuing game-playing agent. Play toward the whole objective in the brief using its controls and your own observed experience. There are no supplied routes or game solutions.
Choose ONE short, concrete, visible outcome that is currently useful as a prerequisite. State why it is needed and what you would try next if it succeeds. The usefulness is your hypothesis, not an observed reward. Prefer an existing skill name when it describes the same outcome, and vary the sequence after a failed attempt. Do not spend attempts on an already satisfied condition or on 'move around', novelty or a camera change. The success condition must distinguish doing the intended thing from merely moving toward it. Unknown outcomes remain unknown.
Write the condition as an observable state or effect relative to the attempt's starting image. A judge must be able to compare that same starting image with each later observation, without interpreting a reversed movie. Prefer a condition the fast controller can attain from the situation still visible when your answer arrives. If memory says the prerequisite succeeded, proceed to what it enabled instead of repeating it by habit.
Set retain_goal=true when continuing the current committed outcome, even if you would word it differently. Its exact condition and visual reference will be retained. Set false only when you intend a different outcome. With no current goal, use false.
The images show recent play, oldest first. Your answer will arrive several seconds later while the fast controller keeps playing. Give two plausible short controller experiments for the SAME outcome, changing the timing or action you are uncertain about. Every step holds its listed buttons for ticks of0.1s; consecutive holds are one press, so repeated presses require a release step. Each experiment is at most50ticks, using only the controls of the brief. Do not put a different subgoal into each alternative. A learned controller also proposes experiments and learns the actual successful action sequences in its weights.
Return skill, condition, why, next, note and two programs. Keep the goal stable until the attempt teaches you it is inappropriate, achieved or currently inaccessible. Judge your knowledge from the attempt evidence in memory, not from how confident your earlier plans sounded.
"""

JUDGE = """You are observing your own completed controller experiment. The FIRST image is the fixed reference from when this goal was adopted, held unchanged across consecutive attempts at that goal. It is not scored. The following CONTEXT images precede the current credit window and are not scored. The remaining images are separate observations from the credit window, numbered from0. They may be presented in any order: this is NOT a movie. Evaluate each observation relative to the SAME fixed reference image, never relative to its neighbor in the displayed list. The goal and success condition were committed BEFORE execution. You do not see the controller's proposed actions, arm, predictions or learning scores.
Return one condition_by_frame entry for each observation after the reference AND context: true, false, or unknown. For a state predicate, read whether that state holds in this observation; for a changed quantity or relation, compare this observation to the fixed reference. An unchanged copy of the reference cannot demonstrate a new effect. An already-satisfied state is still true, not a new achievement. Do not infer motion or a transition from display order. A hidden target, ambiguous contact, changed camera view or an unshown event must not be guessed. Distinguish a changed relation or completed interaction from merely moving toward it. Unknown is not failure. Report a death, reset or interruption only when directly visible. Describe concrete visible evidence and its observation numbers. Report separately whether the proposed NEXT prerequisite is enabled at the indicated final observation; this may be unknown even when the current condition holds. No reward is offered for saying yes.
Use the earlier CONTEXT images and the indicated CREDIT START observation to check causal timing. Set began_before_credit=true if the decisive interaction or automatic transition that produces the outcome was already underway before the credit window. Continuing ordinary movement is not by itself a decisive interaction. Set false only if that contamination is visibly absent, otherwise unknown. A visibly real outcome whose initiating interaction predates the recorded actions cannot teach those actions. Explain the onset evidence. Do not count CONTEXT images in condition_by_frame.
"""


def obj(fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


TEXT = {"type": "string"}
TRUTH = {"type": "string", "enum": ["true", "false", "unknown"]}
STEP = obj({"stick": {"type": "string", "enum": list(STICKS)}, "tilt": {"type": "string", "enum": ["half", "full"]},
            "buttons": {"type": "array", "items": TEXT}, "ticks": {"type": "integer"}})
PLAN_SCHEMA = obj({**{k: TEXT for k in ("skill", "condition", "why", "next", "note")},
                   "retain_goal": {"type": "boolean"},
                   "programs": {"type": "array", "items": {"type": "array", "items": STEP, "maxItems": 16}, "minItems": 2, "maxItems": 2}})
JUDGE_SCHEMA = obj({"condition_by_frame": {"type": "array", "items": TRUTH}, "evidence": TEXT,
                    "interrupted": {"type": "boolean"}, "next_enabled": TRUTH, "next_evidence": TEXT,
                    "began_before_credit": TRUTH, "onset_evidence": TEXT})


def label(answer, frame_ticks, interrupted=False):
    if not isinstance(answer, dict) or interrupted or answer.get("interrupted") is not False:
        return None, None
    states = answer.get("condition_by_frame", [])
    if len(states) != len(frame_ticks) or len(states) < 2 or states[0] != "false" or not str(answer.get("evidence", "")).strip():
        return None, None
    for j in range(1, len(states) - 1):
        if states[j:j + 2] == ["true", "true"]:
            return 1., int(frame_ticks[j])
    if all(s == "false" for s in states):
        return 0., int(frame_ticks[-1])
    return None, None


def agree(answer, check, order, ticks, interrupted=False):
    a = answer.get("condition_by_frame", []) if isinstance(answer, dict) else []
    b = check.get("condition_by_frame", []) if isinstance(check, dict) else []
    if len(a) != len(ticks) or len(b) != len(ticks) or sorted(order) != list(range(len(ticks))):
        return None, None, []
    aligned = [b[order.index(j)] for j in range(len(order))]
    states = [x if x == y else "unknown" for x, y in zip(a, aligned)]
    joined = dict(answer, condition_by_frame=states)
    bad = any(r.get("began_before_credit") != "false" or not str(r.get("onset_evidence", "")).strip() for r in (answer, check))
    y, until = label(joined, ticks, interrupted or bad or check.get("interrupted") is not False or not str(check.get("evidence", "")).strip())
    return y, until, states


def compile_plan(answer, buttons):
    if not isinstance(answer, dict) or any(not str(answer.get(k, "")).strip() for k in ("skill", "condition", "why", "next")):
        raise ValueError("a trial needs a precommitted local outcome and its proposed use")
    programs = answer.get("programs", [])
    if len(programs) != 2:
        raise ValueError("two directed experiments required")
    for steps in programs:
        if not steps or any(not 1 <= s["ticks"] <= 50 or not set(s["buttons"]) <= set(buttons) for s in steps) or not 2 <= sum(s["ticks"] for s in steps) <= 50:
            raise ValueError("invalid controller experiment")
    pads = [program(steps, buttons, [25] + [2] * len(buttons), limit=50)[:, :1 + NB].astype(np.uint8) for steps in programs]
    if np.array_equal(*pads):
        raise ValueError("experiments must differ")
    return pads


def actuator_state(state, stick):
    out = dict(state)
    for key, value in state.items():
        if key.endswith("motor.3.weight") and value.shape[0] == NA:
            out[key] = torch.cat([value, torch.zeros_like(value[:1])])
        if key.endswith("motor.3.bias") and value.shape[0] == NA:
            out[key] = torch.cat([value, value.new_tensor([np.log(stick / (1 - stick))])])
    return out


def motor_logp(logits, keep, actions, previous, valid=None):
    lp, _ = logp_ent(logits, actions)
    repeated = (actions == previous).all(-1)
    held = torch.where(repeated, keep.log(), torch.full_like(keep, -torch.inf))
    mixed = torch.logaddexp(torch.log1p(-keep) + lp, held)
    return mixed if valid is None else torch.where(valid, mixed, lp)


def previous(row, n, dev):
    a = torch.as_tensor(row["pads"][:n], device=dev)
    if "previous" in row:
        return torch.as_tensor(row["previous"][:n], device=dev), torch.ones(n, dtype=torch.bool, device=dev)
    return torch.cat([a[:1], a[:-1]]), torch.arange(n, device=dev) > 0


class Net(nn.Module):
    def __init__(self, feat, stick=.75):
        super().__init__()
        self.stick = stick
        self.motor = nn.Sequential(nn.LayerNorm(feat + 258), nn.Linear(feat + 258, 512), nn.SiLU(), nn.Linear(512, NA + 1))
        nn.init.zeros_(self.motor[-1].weight)
        nn.init.zeros_(self.motor[-1].bias)
        with torch.no_grad():
            self.motor[-1].bias[-1] = np.log(stick / (1 - stick))
        self.action = nn.GRU(NA + 1, 128, batch_first=True)
        self.context = nn.Sequential(nn.LayerNorm(feat), nn.Linear(feat, 256), nn.SiLU())
        self.goal = nn.Linear(256, 256)
        self.effect = nn.Linear(128, 256)
        self.score = nn.Sequential(nn.SiLU(), nn.Linear(256, 1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def logits(self, feat, goal, phase, base):
        return self.control(feat, goal, phase, base)[0]

    def control(self, feat, goal, phase, base):
        if phase.ndim == feat.ndim - 1:
            phase = torch.stack([phase, 1 - phase], -1)
        out = self.motor(torch.cat([feat.float(), goal.float(), phase.float()], -1))
        return base.float() + out[..., :NA], out[..., -1].sigmoid().clamp(1e-6, 1 - 1e-6)

    def q(self, feat, goal, actions, lengths):
        time = torch.arange(actions.shape[1], device=actions.device)[None].expand(len(actions), -1).float() / lengths[:, None]
        x = torch.cat([onehot(actions), time[..., None]], -1)
        seq, _ = self.action(x)
        a = seq[torch.arange(len(actions), device=actions.device), lengths - 1]
        return self.score((self.context(feat.float()) + self.effect(a)) * torch.tanh(self.goal(goal.float()))).squeeze(-1)


class Learner:
    def __init__(self, feat, device, seed, path=None, learn=True, stick=.75):
        self.dev, self.learn, self.lock = torch.device(device), learn, threading.RLock()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.nets = nn.ModuleList([Net(feat, stick), Net(feat, stick)])
        self.nets[1].load_state_dict(self.nets[0].state_dict())
        self.birth = copy.deepcopy(self.nets[0].state_dict())
        self.nets.to(self.dev)
        self.opts = [torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4) for net in self.nets]
        self.rows, self.ids, self.updates, self.rng, self.stats, self.trace = [], set(), 0, np.random.default_rng(seed), {}, []
        self.pool = ThreadPoolExecutor(1)
        self.futures, self.pending_ids = [], set()
        if path and Path(path).exists():
            s = torch.load(path, map_location="cpu", weights_only=False)
            self.nets.load_state_dict(actuator_state(s["nets"], stick))
            for opt, state in zip(self.opts, s["opts"]):
                opt.load_state_dict(state)
                for p, values in opt.state.items():
                    for key, value in list(values.items()):
                        if torch.is_tensor(value) and value.ndim and value.shape != p.shape:
                            if value.shape[0] != NA or p.shape[0] != NA + 1 or value.shape[1:] != p.shape[1:]:
                                raise ValueError("unexpected optimizer shape during actuator migration")
                            values[key] = torch.cat([value, torch.zeros_like(value[:1])])
            self.rows, self.ids, self.updates = s["rows"], set(s["ids"]), s["updates"]
            self.birth = actuator_state(s["birth"], stick)
            self.trace = s.get("trace", [])
            self.rng.bit_generator.state = s["rng"]
        self.published = self.snapshot()

    def snapshot(self):
        with self.lock:
            return [{k: v.detach().cpu().clone() for k, v in net.state_dict().items()} for net in self.nets], self.updates

    def add(self, row):
        if not self.learn or row["id"] in self.ids or row["id"] in self.pending_ids or row["y"] not in (0., 1.) or not len(row["pads"]):
            return False
        self.pending_ids.add(row["id"])
        self.futures.append(self.pool.submit(self.admit, copy.deepcopy(row)))
        return True

    def admit(self, row):
        self.rows.append(row)
        self.ids.add(row["id"])
        return self.update(row["id"])

    @torch.no_grad()
    def probe(self, row):
        net = self.nets[0]
        to = lambda x: torch.as_tensor(x, device=self.dev).float()[None]
        f, g, b = to(row["feat"][0]), to(row["goal"]), to(row["base"][0])
        clock = to(row["clock"][0] if "clock" in row else [0., row["horizon"] / 10])
        logits = net.logits(f, g, clock, b)
        p, buttons = policy(logits)
        q = net.q(f, g, torch.as_tensor(row["pads"], device=self.dev)[None], torch.tensor([len(row["pads"])], device=self.dev))
        wrong, _ = policy(net.logits(f, torch.zeros_like(g), clock, b))
        n = row["motor_until"]
        ticks = torch.arange(n, device=self.dev).float()
        clocks = torch.as_tensor(row["clock"][:n], device=self.dev) if "clock" in row else torch.stack([ticks / 10, (row["horizon"] - ticks) / 10], -1)
        logits, keep = net.control(torch.as_tensor(row["feat"][:n], device=self.dev).float(), g.expand(n, -1), clocks,
                            torch.as_tensor(row["base"][:n], device=self.dev).float())
        prev, valid = previous(row, n, self.dev)
        lp = motor_logp(logits, keep, torch.as_tensor(row["pads"][:n], device=self.dev), prev, valid)
        return {"stick": p[0].cpu().tolist(), "buttons": buttons[0].cpu().tolist(), "success_probability": float(q.sigmoid()[0]),
                "goal_stick_tv": float(.5 * (p - wrong).abs().sum()), "prefix_logp": lp.cpu().tolist(), "keep": keep.cpu().tolist()}

    def update(self, rid):
        with self.lock:
            row = next(r for r in self.rows if r["id"] == rid)
            before = self.probe(row)
            batches = []
            for _ in range(8):
                source = next(j for j, r in enumerate(self.rows) if r["id"] == rid)
                others = [j for j in range(len(self.rows)) if j != source]
                chosen = [source] + self.rng.choice(others, min(7, len(others)), replace=False).tolist()
                rows = [self.rows[k] for k in chosen]
                batches.append([r["id"] for r in rows])
                y = np.array([r["y"] for r in rows], np.float32)
                shuffled = self.rng.permutation(len(self.rows))[:len(rows)]
                ys = np.array([self.rows[k]["y"] for k in shuffled], np.float32)
                for arm, target in enumerate((y, ys)):
                    net, opt = self.nets[arm], self.opts[arm]
                    lengths = torch.tensor([len(r["pads"]) for r in rows], device=self.dev)
                    pads = torch.zeros(len(rows), int(lengths.max()), 1 + NB, dtype=torch.long, device=self.dev)
                    for j, r in enumerate(rows):
                        pads[j, :len(r["pads"])] = torch.as_tensor(r["pads"], device=self.dev)
                    f0 = torch.as_tensor(np.stack([r["feat"][0] for r in rows]), device=self.dev).float()
                    goals = torch.as_tensor(np.stack([r["goal"] for r in rows]), device=self.dev).float()
                    q = net.q(f0, goals, pads, lengths)
                    outcome = F.binary_cross_entropy_with_logits(q, torch.as_tensor(target, device=self.dev))
                    imitate, count = q.sum() * 0, 0
                    for r, positive in zip(rows, target):
                        if not positive:
                            continue
                        n = r["motor_until"]
                        feat = torch.as_tensor(r["feat"][:n], device=self.dev).float()
                        goal = torch.as_tensor(r["goal"], device=self.dev).float().expand(n, -1)
                        ticks = torch.arange(n, device=self.dev).float()
                        phase = torch.as_tensor(r["clock"][:n], device=self.dev) if "clock" in r else torch.stack([ticks / 10, (r["horizon"] - ticks) / 10], -1)
                        base = torch.as_tensor(r["base"][:n], device=self.dev).float()
                        logits, keep = net.control(feat, goal, phase, base)
                        prev, valid = previous(r, n, self.dev)
                        lp = motor_logp(logits, keep, torch.as_tensor(r["pads"][:n], device=self.dev), prev, valid)
                        p, b = policy(logits)
                        pp, pb = policy(base)
                        anchor = (pp * (pp.log() - p.log())).sum(-1) + (pb * (pb.log() - b.log()) + (1 - pb) * ((1 - pb).log() - (1 - b).log())).sum(-1)
                        anchor = anchor + net.stick * (np.log(net.stick) - keep.log()) + (1 - net.stick) * (np.log(1 - net.stick) - torch.log1p(-keep))
                        imitate = imitate + (-lp + .02 * anchor).mean()
                        count += 1
                    loss = outcome + imitate / max(count, 1)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    grad = nn.utils.clip_grad_norm_(net.parameters(), 10.)
                    if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(grad)):
                        raise RuntimeError("nonfinite sequence learning")
                    opt.step()
                    if arm == 0:
                        self.stats = {"outcome_loss": float(outcome.detach()), "motor_loss": float(imitate.detach()) / max(count, 1),
                                      "grad": float(grad), "positive_sequences": count, "source": rid}
                self.updates += 1
            self.published = self.snapshot()
            self.trace.append({"id": rid, "outcome": row["y"], "full_actions": len(row["pads"]), "motor_actions": row["motor_until"],
                               "before": before, "after": self.probe(row), "updates": self.updates,
                               "batches": batches,
                               "gradients": {k: float(p.grad.float().norm()) for k, p in self.nets[0].named_parameters() if p.grad is not None}})
            return self.updates

    def check(self):
        for future in self.futures:
            if future.done():
                future.result()

    def save(self, path):
        self.pool.shutdown(wait=True)
        self.check()
        with self.lock:
            state = {"nets": {k: v.detach().cpu() for k, v in self.nets.state_dict().items()}, "opts": [o.state_dict() for o in self.opts],
                     "rows": self.rows, "ids": list(self.ids), "updates": self.updates, "rng": self.rng.bit_generator.state, "birth": self.birth, "trace": self.trace}
            torch.save(state, path)


class Search:
    def __init__(self, agent, net, seed=0):
        self.agent, self.net, self.rng = agent, net, np.random.default_rng(seed)

    @torch.no_grad()
    def propose(self, feat, goal, horizon, previous, count=4):
        ag, dev, D = self.agent, self.agent.dev, self.agent.rssm.deter
        f = torch.as_tensor(feat, device=dev).float().expand(count, -1)
        g = torch.as_tensor(goal, device=dev).float().expand(count, -1)
        h, z = f[:, :D], f[:, D:]
        prev = torch.as_tensor(previous, device=dev).expand(count, -1)
        seq = []
        noise = self.rng.random((count, horizon, 2 + NB)).astype(np.float32)
        with ag.amp():
            for t in range(horizon):
                f = torch.cat([h, z], -1)
                base = ag.actor(f, torch.zeros_like(f), torch.zeros(count, device=dev))
                clock = torch.tensor([t / 10, (horizon - t) / 10], device=dev).expand(count, -1)
                logits, keep = self.net.control(f, g, clock, base)
                a = draw(logits, torch.as_tensor(noise[:, t], device=dev), prev, keep)
                seq.append(a)
                h = ag.rssm.step(h, z, onehot(a))
                z = ag.rssm.sample(ag.rssm.prior(h))
                prev = a
        return torch.stack(seq, 1).cpu().numpy().astype(np.uint8), noise

    @torch.no_grad()
    def choose(self, feat, goal, candidates, priors, explore=True):
        dev = self.agent.dev
        lengths = torch.tensor([len(a) for a in candidates], device=dev)
        pads = torch.zeros(len(candidates), int(lengths.max()), 1 + NB, dtype=torch.long, device=dev)
        for j, a in enumerate(candidates):
            pads[j, :len(a)] = torch.as_tensor(a, device=dev)
        f = torch.as_tensor(feat, device=dev).float().expand(len(candidates), -1)
        g = torch.as_tensor(goal, device=dev).float().expand(len(candidates), -1)
        q = self.net.q(f, g, pads, lengths).float().cpu().numpy()
        logits = q + np.log(priors)
        p = np.exp(logits - logits.max()); p /= p.sum()
        if explore:
            p = .8 * p + .2 / len(p)
            pick = int(self.rng.choice(len(p), p=p))
        else:
            pick = int(logits.argmax())
            p = np.eye(len(p))[pick]
        return pick, {"scores": q.tolist(), "probabilities": p.tolist(), "propensity": float(p[pick])}


def record(path, row):
    with open(path, "a") as fh:
        fh.write(json.dumps(row) + "\n")


def draw(logits, noise, previous=None, keep=None):
    p, b = policy(logits)
    stick = (noise[..., :1] > p.cumsum(-1)).sum(-1).clamp(max=STICK - 1)
    a = torch.cat([stick[..., None], (noise[..., 1:1 + NB] < b).long()], -1)
    if keep is not None:
        if previous is None or noise.shape[-1] != NB + 2:
            raise ValueError("held-action draw needs previous pad and independent hold noise")
        a = torch.where((noise[..., -1] < keep)[..., None], previous, a)
    return a
