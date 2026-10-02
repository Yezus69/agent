import ast
import builtins
import json
import math
import operator
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

API = """Define PARAMS = {name: [lo, hi]} with 2-8 finite numeric ranges, when(see, mem, P) -> bool, and act(see, mem, P) -> {'stick': int 0..24, 'buttons': [button names], 'done': bool}, or None to return control.
Stick is a row-major 5x5 grid, cell = row*5 + column: column 0 = stick fully left, 4 = fully right; row 0 = stick pulled fully DOWN (toward the player), row 4 = pushed fully UP (away from the player); 12 rests at centre; rows/columns 1 and 3 are half tilts, so 22 = full up, 2 = full down, 10 = full left, 14 = full right. Screen y grows downward, so stick UP is NOT screen-down.
Called at 10 Hz. Each call has 2 ms; exceptions or overruns end the attempt. Maximum 150 ticks. see is a fresh plain dict: t (ticks since attempt start, 0 for shadow), life_t (ticks since reset),
objs {fitted object name: {x,y,w,h,top,bottom,score}} in 320x240 screen pixels; x,y are box center, bottom is detector base y, top=bottom-h; width is unknown (w=0). Every fitted detector is included,
even at low confidence. me {x,y,score} is the avatar's bottom-center. facts maps condition text to S1 probability (S1's own learned recognisers: some are unreliable; prefer objs/me geometry for precise checks). hud has coins,stars,lives,health (-1 means unknown). prev is the last pad
{'stick':cell,'buttons':[names]}. stage is the objective chain stage. No hidden game state.
mem is a private mutable dict, reset for each attempt; P contains sampled float parameters. when must be observational; shadow act uses separate memory and the CEM mean on S1 states.
Use only functions, if/for, ordinary assignments (no +=), plain dict/list/tuple literals, arithmetic (no power), comparisons, indexing and the builtins abs,min,max,round,int,float,len,range,enumerate,zip,sum,
sorted,any,all,bool. range has at most 256 entries. Allowed methods: get,append; math exposes
sin,cos,tan,atan2,hypot,sqrt,floor,ceil,isfinite,pi. No imports, private names, recursion, while, comprehensions, exceptions, file access or other calls. Arithmetic is numeric and bounded to +/-1e9; sequence multiplication is forbidden. Return JSON-compatible values.
The harness tunes parameters using verified outcomes and keeps competing versions.
"""
BUILTINS = "abs min max round int float len range enumerate zip sum sorted any all bool".split()
MATH = "sin cos tan atan2 hypot sqrt floor ceil isfinite pi".split()
NODES = "Module FunctionDef arguments arg Assign Return If For Break Continue Pass Expr Name Load Store Constant Dict List Tuple Subscript Slice Attribute Call keyword BinOp UnaryOp BoolOp Compare Add Sub Mult Div FloorDiv Mod USub UAdd Not And Or Eq NotEq Lt LtE Gt GtE In NotIn Is IsNot IfExp".split()
OPS = dict(zip(("Add", "Sub", "Mult", "Div", "FloorDiv", "Mod"), (operator.add, operator.sub, operator.mul, operator.truediv, operator.floordiv, operator.mod)))


def arithmetic(op, a, b):
    if any(type(x) not in (int, float, bool) or not math.isfinite(x) or abs(x) > 1e9 for x in (a, b)):
        raise ValueError("arithmetic requires bounded numbers")
    out = OPS[op](a, b)
    if not math.isfinite(out) or abs(out) > 1e9:
        raise ValueError("arithmetic exceeds 1e9")
    return out


class Arithmetic(ast.NodeTransformer):
    def visit_BinOp(self, node):
        self.generic_visit(node)
        return ast.copy_location(ast.Call(ast.Name("_arithmetic", ast.Load()), [ast.Constant(type(node.op).__name__), node.left, node.right], []), node)

def bounded_range(*args):
    r = range(*args)
    if len(r) > 256:
        raise ValueError("range exceeds 256")
    return r


class Sandbox:
    def __init__(self, source, budget=0.002):
        tree = ast.parse(source)
        if len(source) > 48000 or len(list(ast.walk(tree))) > 8000:
            raise ValueError("program too large")
        helpers = {x.name for x in tree.body if isinstance(x, ast.FunctionDef)}
        for node in ast.walk(tree):
            if type(node).__name__ not in NODES or isinstance(node, ast.Name) and node.id.startswith("_"):
                raise ValueError(f"forbidden {type(node).__name__}")
            if isinstance(node, ast.Attribute) and (isinstance(node.ctx, ast.Store) or node.attr.startswith("_") or node.attr not in [*MATH, "get", "append"]):
                raise ValueError(f"forbidden attribute {node.attr}")
            if isinstance(node, ast.Call):
                f = node.func
                if not (isinstance(f, ast.Name) and f.id in [*BUILTINS, *helpers] or isinstance(f, ast.Attribute) and f.attr in [*MATH, "get", "append"]):
                    raise ValueError("forbidden call")
            if isinstance(node, ast.FunctionDef) and (node not in tree.body or node.decorator_list or node.returns or node.args.posonlyargs or node.args.kwonlyargs or any(a.annotation for a in node.args.args) or node.args.kw_defaults or node.args.vararg or node.args.kwarg
                                                      or node.name in ("when", "act") and ([a.arg for a in node.args.args] != ["see", "mem", "P"] or node.args.defaults)):
                raise ValueError("functions only at top level; when(see, mem, P) and act(see, mem, P) take exactly these arguments")
        names = [getattr(x, "name", None) for x in tree.body[1:]]
        if not isinstance(tree.body[0], ast.Assign) or len(tree.body[0].targets) != 1 or not isinstance(tree.body[0].targets[0], ast.Name) or tree.body[0].targets[0].id != "PARAMS" or names.count("when") != 1 or names.count("act") != 1 \
                or not all(isinstance(x, ast.FunctionDef) or isinstance(x, ast.Assign) and all(isinstance(t, ast.Name) and t.id != "PARAMS" for t in x.targets) for x in tree.body[1:]):
            raise ValueError("PARAMS literal first, then constants and functions including when and act")
        self.space = ast.literal_eval(tree.body[0].value)
        if not isinstance(self.space, dict) or not 2 <= len(self.space) <= 8 or any(not isinstance(k, str) or not isinstance(v, (list, tuple)) or len(v) != 2 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in v) or v[0] >= v[1] for k, v in self.space.items()):
            raise ValueError("PARAMS needs 2-8 finite ranges")
        self.scope = {"__builtins__": {k: getattr(builtins, k) for k in BUILTINS}, "math": math}
        self.scope["__builtins__"]["range"] = bounded_range
        self.scope["_arithmetic"] = arithmetic
        exec(compile(ast.fix_missing_locations(Arithmetic().visit(tree)), "<practice>", "exec"), self.scope)
        self.budget, self.failures, self.ms = budget, 0, 0.0

    def call(self, name, see, mem, P):
        start, old = time.perf_counter(), sys.gettrace()
        def trace(frame, event, arg):
            if time.perf_counter() - start > self.budget:
                raise TimeoutError("practice call exceeded 2 ms")
            frame.f_trace_opcodes = True
            return trace
        try:
            sys.settrace(trace)
            value = self.scope[name](see, mem, P)
            if time.perf_counter() - start > self.budget or len(str(mem)) > 16000:
                raise TimeoutError("practice call budget exceeded")
            return value
        except Exception:
            self.failures += 1
            raise
        finally:
            sys.settrace(old)
            self.ms = (time.perf_counter() - start) * 1000


class See:
    def __init__(self, avatar):
        self.avatar = avatar

    def __call__(self, patches, chain, task, prev, life_t, stage):
        boxes = getattr(chain, "program_boxes", {})
        facts = getattr(chain, "program_facts", {})
        p, base, _ = self.avatar(patches)
        me = np.concatenate([base.float().cpu().numpy(), p.float().cpu().numpy()[:, None]], 1)
        hud = getattr(task, "readout", {})
        return [{"t": 0, "life_t": int(life_t[i]), "stage": int(stage[i]),
                 "objs": {name: {k: float(v) for k, v in zip(("x", "y", "w", "h", "top", "bottom", "score"), b[i])} for name, b in boxes.items()},
                 "me": dict(zip(("x", "y", "score"), map(float, me[i]))),
                 "facts": {name: float(prob[i]) for name, prob in facts.items()},
                 "hud": {k: float(hud.get(k, [-1] * len(prev))[i]) for k in ("coins", "stars", "lives", "health")}, "prev": prev[i]} for i in range(len(prev))]


def trace(see, pad):
    o = {k[:40]: [round(v["x"]), round(v["bottom"]), round(v["h"]), round(v["score"], 2)] for k, v in see.get("objs", {}).items() if v["score"] >= 0.1}
    me = see.get("me")
    return [see.get("t"), [round(me["x"]), round(me["y"]), round(me["score"], 2)] if me else None, o, pad, see.get("hud", {}).get("health", -1)]


class Runner:
    def __init__(self, n, buttons, run, rho=0.5, seed=0, see=None, coach=None, revise=20):
        self.n, self.buttons, self.run, self.rho, self.see = n, tuple(buttons), Path(run), rho, see
        self.rng, self.versions, self.active, self.pool = np.random.default_rng(seed), [], [None] * n, []
        self.closed, self.shadow, self.life = [deque() for _ in range(n)], [{} for _ in range(n)], np.zeros(n, int)
        self.coach, self.revise, self.revised = coach, revise, time.time()
        self.tick, self.serial, self.failed, self.missed = 0, 0, 0, 0
        self.run.mkdir(parents=True, exist_ok=True)
        self.writer = ThreadPoolExecutor(1)
        if (self.run / "programs.json").exists():
            state = json.loads((self.run / "programs.json").read_text())
            self.serial, self.tick = state["serial"], state.get("tick", 0)
            self.failed, self.missed = state.get("failures", 0), state.get("credit_missed", 0)
            for v in state["versions"]:
                if v.get("retired"):
                    self.versions.append(v | {"sandbox": None, "batch": [], "last_batch": []})
                else:
                    self.add(v["source"], v if "hist" in v else v | {"attempts": 0, "wins": 0, "score": 0.0, "hist": {}})

    def add(self, source, state=None):
        box = Sandbox(source)
        lo, hi = np.array(list(box.space.values()), float).T
        v = state or {"source": source, "mean": ((lo + hi) / 2).tolist(), "std": ((hi - lo) / 2).tolist(), "attempts": 0, "wins": 0, "score": 0.0, "batch": [], "hist": {}}
        self.versions.append(v | {"sandbox": box})
        self.pool.append(len(self.versions) - 1)
        if state is None:
            self.persist()

    def persist(self):
        data = {"serial": self.serial, "tick": self.tick, "failures": self.failed, "credit_missed": self.missed,
                "versions": [{k: x for k, x in v.items() if k != "sandbox" and (not v.get("retired") or k not in ("source", "batch", "last_batch"))} for v in self.versions]}
        self.writer.submit(self.state, json.dumps(data))

    def retire(self, live_v):
        busy = {a["version"] for a in self.active if a is not None}
        for j in list(self.pool):
            v = self.versions[j]
            if j not in live_v and j not in busy:
                v["retired"], v["sandbox"] = True, None
                self.pool.remove(j)
                self.writer.submit(self.write, json.dumps({"retired": j, "attempts": v["attempts"], "wins": v["wins"], "score": v["score"], "hist": v["hist"], "mean": v["mean"]}), "programs_retired.jsonl")

    def state(self, text):
        path = self.run / "programs.tmp"
        try:
            path.write_text(text)
            path.replace(self.run / "programs.json")
        except OSError:
            pass

    def record(self, a):
        row = {k: v for k, v in a.items() if k not in ("mem", "frames")}
        self.writer.submit(self.write, json.dumps(row))

    def write(self, line, name="program.jsonl", most=20000):
        path = self.run / name
        try:
            with open(path, "a") as f:
                f.write(line + "\n")
            self.written = getattr(self, "written", 0) + 1
            if self.written >= most:
                lines = path.read_text().splitlines()[-most // 2:]
                path.with_suffix(".tmp").write_text("\n".join(lines) + "\n")
                path.with_suffix(".tmp").replace(path)
                self.written = 0
        except OSError:
            pass

    def finish(self, i, end):
        a, self.active[i] = self.active[i], None
        if a is not None:
            a["end"] = end
            self.closed[i].append(a)
            while len(self.closed[i]) > 8 and self.closed[i][0]["end"] + 30 < self.tick:
                old = self.closed[i].popleft()
                self.score(old)
                self.writer.submit((self.run / f"attempt_{old['id']}.jpg").unlink, missing_ok=True)
            a["until"] = min(a["until"], a["end"] + 30)
            frames = a.pop("frames", [])
            if frames:
                self.writer.submit(self.film, a["id"], frames)
            self.record(a)

    def film(self, ident, frames):
        cv2.imwrite(str(self.run / f"attempt_{ident}.jpg"), np.concatenate([cv2.imdecode(frames[int(j)], cv2.IMREAD_COLOR) for j in np.linspace(0, len(frames) - 1, 8)], 1))

    def score(self, a):
        if a["scored"]:
            return
        a["scored"] = True
        v = self.versions[a["version"]]
        v["attempts"] += 1
        v["wins"] += a["outcome"] > 0
        v["score"] += a["outcome"]
        v["hist"][str(a["outcome"])] = v["hist"].get(str(a["outcome"]), 0) + 1
        v["batch"].append({k: a[k] for k in ("params", "outcome", "id")})
        if len(v["batch"]) == 24:
            self.refit(v)
            v["last_batch"] = v["batch"]
            v["batch"] = []
        self.record(a)
        self.persist()

    def refit(self, v, batch=None):
        if v.get("sandbox") is None:
            return
        elite = sorted(v["batch"] if batch is None else batch, key=lambda a: a["outcome"], reverse=True)[:6]
        x = np.array([list(a["params"].values()) for a in elite])
        lo, hi = np.array(list(v["sandbox"].space.values()), float).T
        v["mean"], v["std"] = x.mean(0).tolist(), np.maximum(x.std(0), (hi - lo) * 0.05).tolist()

    def credit(self, i, tick, reward):
        attempts = ([self.active[i]] if self.active[i] else []) + list(reversed(self.closed[i]))
        a = next((a for a in attempts if a["start"] <= tick <= (a["end"] if a["end"] is not None else self.tick)), None)
        a = a or next((a for a in attempts if a["end"] is not None and a["end"] >= a["start"] and a["end"] < tick <= a["until"]), None)
        if a is None:
            self.missed += 1
            return False
        old = a["outcome"]
        a["outcome"] = max(a["outcome"], float(reward))
        if a["scored"]:
            v = self.versions[a["version"]]
            v["wins"] += int(a["outcome"] > 0) - int(old > 0)
            v["score"] += a["outcome"] - old
            v["hist"][str(old)] -= 1
            v["hist"][str(a["outcome"])] = v["hist"].get(str(a["outcome"]), 0) + 1
            for b in v["batch"]:
                if b["id"] == a["id"]:
                    b["outcome"] = a["outcome"]
            for b in v.get("last_batch", []):
                if b["id"] == a["id"]:
                    b["outcome"] = a["outcome"]
                    self.refit(v, v["last_batch"])
            self.persist()
        self.record(a)
        return a

    def top(self):
        tier = max((float(k) for j in self.pool for k, c in self.versions[j]["hist"].items() if c > 0), default=0.0)
        out = [0] * len(self.versions)
        for j in self.pool:
            out[j] = sum(c for k, c in self.versions[j]["hist"].items() if float(k) >= tier / 2) if tier > 0 else 0
        return out

    def live(self, most=16):
        top = self.top()
        rate = {j: (top[j] + 1) / (self.versions[j]["attempts"] + 2) for j in self.pool}
        best = max([rate[j] for j in self.pool if self.versions[j]["attempts"] >= 30] or [0.0])
        proven = [j for j in self.pool if self.versions[j]["attempts"] >= 300 and rate[j] >= 0.25 * best]
        fresh = [j for j in self.pool if self.versions[j]["attempts"] < 300]
        return sorted(proven[-most:] + fresh[-max(most - len(proven[-most:]), 4):])

    def pad(self, value):
        if value is None:
            return None
        if not isinstance(value, dict) or type(value.get("stick")) is not int or not 0 <= value["stick"] <= 24 or not isinstance(value.get("buttons"), list) or any(b not in self.buttons for b in value["buttons"]) or type(value.get("done", False)) is not bool:
            raise ValueError("invalid pad")
        return [value["stick"], *[int(b in value["buttons"]) for b in self.buttons]]

    def __call__(self, seen, tick, reset, live, frames=None, s1=None):
        self.tick = tick
        pads, teach = np.zeros((self.n, 1 + len(self.buttons)), int), np.zeros((self.n, 1 + len(self.buttons)), int)
        used, mask = np.zeros(self.n, bool), np.zeros(self.n, bool)
        if self.coach:
            self.coach.poll(self)
            if (self.run / "REVISE").exists():
                (self.run / "REVISE").unlink(missing_ok=True)
                self.revised = 0
            if self.revise and time.time() - self.revised >= self.revise * 60:
                self.revised = time.time()
                self.coach.request(self)
        live_v = self.live()
        self.retire(live_v)
        for i in range(self.n):
            if reset[i]:
                self.finish(i, tick - 1)
                for a in self.closed[i]:
                    a["until"] = min(a["until"], tick - 1)
                self.shadow[i], self.life[i] = {}, 0
            for a in self.closed[i]:
                if a["end"] + 30 < tick:
                    self.score(a)
            if not live[i]:
                continue
            see = dict(seen[i], life_t=int(self.life[i]), t=0)
            self.life[i] += 1
            try:
                if self.active[i] is None:
                    eligible = [j for j in live_v if self.versions[j]["sandbox"].call("when", see, {}, dict(zip(self.versions[j]["sandbox"].space, self.versions[j]["mean"])))]
                    if not eligible:
                        continue
                    w = self.top()
                    j = max(eligible, key=lambda j: self.rng.beta(1 + w[j], 1 + self.versions[j]["attempts"] - w[j]))
                    v = self.versions[j]
                    if self.rng.random() < self.rho:
                        lo, hi = np.array(list(v["sandbox"].space.values()), float).T
                        P = dict(zip(v["sandbox"].space, np.clip(self.rng.normal(v["mean"], v["std"]), lo, hi).tolist()))
                        self.active[i] = {"id": self.serial, "env": i, "version": j, "params": P, "start": tick, "end": None, "until": tick + 179, "outcome": 0.0, "scored": False, "mem": {}, "frames": []}
                        self.serial += 1
                    elif s1 is None or s1[i]:
                        value = v["sandbox"].call("act", see, self.shadow[i].setdefault(j, {}), dict(zip(v["sandbox"].space, v["mean"])))
                        label = self.pad(value)
                        if label is not None:
                            teach[i], mask[i] = label, True
                a = self.active[i]
                if a is not None:
                    see["t"] = tick - a["start"]
                    if frames is not None:
                        a["frames"].append(cv2.imencode(".jpg", np.ascontiguousarray(frames[i][..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 80])[1])
                    value = self.versions[a["version"]]["sandbox"].call("act", see, a["mem"], a["params"].copy())
                    pad = self.pad(value)
                    a.setdefault("trace", []).append(trace(see, pad))
                    hp = see.get("hud", {}).get("health", -1)
                    if hp is not None and hp >= 0:
                        a["h0"] = a.get("h0", hp)
                        a["damage"] = max(a.get("damage", 0), a["h0"] - hp)
                    if pad is not None:
                        pads[i], used[i] = pad, True
                    if value is None or value.get("done", False) or see["t"] >= 149:
                        a["until"] = tick + 30
                        self.finish(i, tick if used[i] else tick - 1)
            except Exception:
                self.failed += 1
                if self.active[i]:
                    self.active[i]["until"] = tick + 29
                    self.finish(i, tick - 1)
        return pads, used, teach, mask

    def stats(self):
        return {"failures": self.failed, "credit_missed": self.missed, "active": sum(a is not None for a in self.active), "coach_error": getattr(self.coach, "error", None), "retired": sum(bool(v.get("retired")) for v in self.versions),
                "versions": [{"attempts": self.versions[j]["attempts"], "top": top[j], "hist": self.versions[j]["hist"], "mean": self.versions[j]["mean"], "std": self.versions[j]["std"], "call_ms": self.versions[j]["sandbox"].ms} for top in [self.top()] for j in self.pool]}

    def close(self):
        for i in range(self.n):
            if self.active[i]:
                self.active[i]["censored"] = True
            self.finish(i, self.tick)
            for a in self.closed[i]:
                if a["end"] + 30 >= self.tick:
                    a["censored"] = True
                self.score(a)
        self.persist()
        if self.coach:
            self.coach.close()
        self.writer.shutdown()
