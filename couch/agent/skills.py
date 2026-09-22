import ast
import builtins
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np


WINDOW = 64
GRACE = 10


class SkillError(Exception):
    pass


BUILTINS = {name: getattr(builtins, name) for name in
            "abs min max sum len range float int bool any all round sorted enumerate zip slice".split()}
NUMERIC = set("abs absolute all any arange argmax argmin argsort array asarray bool_ ceil clip concatenate "
              "convolve count_nonzero cumprod cumsum diff dot exp expm1 float32 float64 floor full full_like "
              "hypot int32 int64 interp inf isclose isfinite isinf isnan linspace log log1p logical_and logical_not "
              "logical_or logical_xor max maximum mean median min minimum nan nanmax nanmean nanmedian nanmin "
              "nanstd nansum nan_to_num newaxis nonzero ones ones_like pad percentile quantile repeat reshape "
              "round sign sin sqrt stack std sum tanh transpose unique where zeros zeros_like".split())
NUMPY = SimpleNamespace(**{name: getattr(np, name) for name in NUMERIC},
                        linalg=SimpleNamespace(norm=np.linalg.norm))
ATTRIBUTES = NUMERIC | set("linalg norm T motion cut dark pad stick x y score area seen dist button "
                           "done count rate ticks goal ago shape size ndim astype copy flatten ravel".split())
NODES = {getattr(ast, name) for name in
         "FunctionDef arguments arg Return Assign AnnAssign AugAssign Expr If For Break Continue Pass "
         "Name Load Store Constant List Tuple Dict Set Subscript Slice Attribute Call keyword BinOp "
         "UnaryOp BoolOp Compare IfExp ListComp SetComp DictComp GeneratorExp comprehension JoinedStr "
         "FormattedValue Add Sub Mult Div FloorDiv Mod Pow MatMult UAdd USub Not Invert And Or Eq NotEq "
         "Lt LtE Gt GtE Is IsNot In NotIn BitAnd BitOr BitXor LShift RShift".split()}


def _name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise SkillError("invalid skill name")
    return name


class _Loops(ast.NodeTransformer):
    def visit_For(self, node):
        self.generic_visit(node)
        node.iter = ast.Call(ast.Name("_iterate", ast.Load()), [node.iter], [])
        return node

    def visit_comprehension(self, node):
        self.generic_visit(node)
        node.iter = ast.Call(ast.Name("_iterate", ast.Load()), [node.iter], [])
        return node


def _compile(source, functions, fields=(), optional=()):
    try:
        if not isinstance(source, str) or len(source) > 32768:
            raise SkillError("source must be a string of at most 32768 characters")
        tree = ast.parse(source)
        if sum(1 for _ in ast.walk(tree)) > 4096:
            raise SkillError("source exceeds 4096 AST nodes")
        metadata, found = {}, set()
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                key = node.targets[0].id
                if key not in fields or key in metadata:
                    raise SkillError(f"unexpected or duplicate metadata: {key}")
                metadata[key] = ast.literal_eval(node.value)
                continue
            if not isinstance(node, ast.FunctionDef) or node.name not in functions or node.name in found:
                raise SkillError("only the specified functions and literal metadata are allowed at module scope")
            found.add(node.name)
            args = node.args
            if (node.decorator_list or node.returns or args.defaults or args.kw_defaults or args.vararg or
                    args.kwarg or args.posonlyargs or args.kwonlyargs or
                    [a.arg for a in args.args] != functions[node.name] or any(a.annotation for a in args.args)):
                raise SkillError(f"{node.name}: use the exact parameters, without decorators, annotations or defaults")
            locals_ = {a.arg for a in args.args} | {n.id for n in ast.walk(node) if isinstance(n, ast.Name)
                                                  and isinstance(n.ctx, ast.Store)}
            if locals_ & (set(BUILTINS) | {"np"}):
                raise SkillError("locals cannot overwrite np or sandbox builtins")
            for item in ast.walk(node):
                if type(item) not in NODES or (isinstance(item, ast.FunctionDef) and item is not node):
                    raise SkillError(f"forbidden construct: {type(item).__name__}")
                if isinstance(item, ast.Name) and ((item.id.startswith("_") and item.id != "_") or
                                                  item.id not in locals_ | set(BUILTINS) | {"np"}):
                    raise SkillError(f"line {item.lineno}: forbidden name: {item.id} (allowed: np, {', '.join(BUILTINS)}, your parameters and locals)")
                if isinstance(item, ast.arg) and item.arg.startswith("_"):
                    raise SkillError(f"forbidden parameter: {item.arg}")
                if isinstance(item, ast.Attribute) and (item.attr.startswith("_") or item.attr not in ATTRIBUTES):
                    raise SkillError(f"forbidden attribute: {item.attr}")
                if isinstance(item, ast.Attribute) and isinstance(item.ctx, ast.Store):
                    raise SkillError(f"line {item.lineno}: attributes cannot be assigned")
                if isinstance(item, ast.Subscript) and isinstance(item.ctx, ast.Store) and not (
                        isinstance(item.value, ast.Name) and item.value.id in locals_):
                    raise SkillError(f"line {item.lineno}: only elements of your own local arrays can be assigned, e.g. out[i] = v")
                if isinstance(item, ast.keyword) and (item.arg is None or item.arg.startswith("_") or item.arg == "out"):
                    raise SkillError("expanded, private and out keyword arguments are forbidden")
                if isinstance(item, ast.AnnAssign) or (isinstance(item, ast.comprehension) and item.is_async):
                    raise SkillError("annotations and async comprehensions are forbidden")
        if not set(functions).difference(optional) <= found or set(metadata) != set(fields):
            raise SkillError(f"required functions: {', '.join(name for name in functions if name not in optional)}; metadata: {', '.join(fields)}")
        budget = [0]

        def iterate(values):
            for value in values:
                budget[0] -= 1
                if budget[0] < 0:
                    raise SkillError("execution exceeded 10000 loop iterations")
                yield value

        scope = {"__builtins__": BUILTINS.copy(), "np": NUMPY, "_iterate": iterate}
        code = compile(ast.fix_missing_locations(_Loops().visit(tree)), "<skill>", "exec")
        exec(code, scope)

        def wrap(fn):
            def call(*args):
                budget[0] = 10000
                try:
                    return fn(*args)
                except Exception as exc:
                    raise SkillError(f"{fn.__name__}: {type(exc).__name__}: {exc}") from exc
            return call

        return metadata, {name: wrap(scope[name]) for name in found}
    except SkillError:
        raise
    except Exception as exc:
        raise SkillError(f"{type(exc).__name__}: {exc}") from exc


class Skill:
    def __init__(self, name, version, source, metadata, functions):
        self.name, self.version, self.source = name, version, source
        self.text, self.targets, self.prior = metadata["TEXT"], metadata["TARGETS"], metadata["PRIOR"]
        self.buttons, self.timeout, self._functions = metadata["BUTTONS"], metadata["TIMEOUT"], functions
        self.has_control = "control" in functions
        self.key = hashlib.sha256(json.dumps([self.text, self.targets]).encode()).hexdigest()[:32]

    def control(self, s, p):
        result = np.asarray(self._functions["control"](s, p), np.float32) if self.has_control else np.zeros(p.T, np.float32)
        if result.shape != (p.T,):
            raise SkillError(f"{self.name}.control returned shape {result.shape}; expected ({p.T},), one utility per candidate")
        if not np.isfinite(result).all():
            raise SkillError(f"{self.name}.control returned {int((~np.isfinite(result)).sum())} nonfinite utilities")
        if ((result < -1) | (result > 1)).any():
            raise SkillError(f"{self.name}.control utilities must lie in [-1,1]")
        return result

    def control_only(self, other):
        if other is None or not (self.has_control or other.has_control):
            return False
        body = lambda source: ast.dump(ast.Module([node for node in ast.parse(source).body
                                                  if not isinstance(node, ast.FunctionDef) or node.name != "control"], type_ignores=[]))
        return body(self.source) == body(other.source) and ast.dump(ast.parse(self.source)) != ast.dump(ast.parse(other.source))

    def _verdict(self, name, s):
        value = self._functions[name](s)
        if value is not None and not isinstance(value, (bool, np.bool_)):
            raise SkillError(f"{self.name}.{name} must return True, False or None")
        return None if value is None else bool(value)

    def success(self, s):
        return self._verdict("success", s)

    def failure(self, s):
        return self._verdict("failure", s)


def compile_skill(name, source, version=0):
    _name(name)
    if type(version) is not int or version < 0:
        raise SkillError("version must be a nonnegative integer")
    fields = ("TEXT", "TARGETS", "PRIOR", "BUTTONS", "TIMEOUT")
    metadata, functions = _compile(source, {"progress": ["s"], "success": ["s"], "failure": ["s"], "control": ["s", "p"]}, fields, optional=("progress", "control"))
    if not isinstance(metadata["TEXT"], str) or not metadata["TEXT"].strip():
        raise SkillError("TEXT must be nonempty text")
    for key in ("TARGETS", "BUTTONS"):
        value = metadata[key]
        if not isinstance(value, list) or any(not isinstance(v, str) or not v for v in value):
            raise SkillError(f"{key} must be a list of nonempty names")
    if metadata["PRIOR"] not in ("toward", "away", "none"):
        raise SkillError("PRIOR must be toward, away or none")
    if type(metadata["TIMEOUT"]) is not int or metadata["TIMEOUT"] < 1:
        raise SkillError("TIMEOUT must be a positive integer")
    return Skill(name, version, source, metadata, functions)


def compile_program(source):
    _, functions = _compile(source, {"program": ["s", "m"]})

    def program(s, m):
        result = functions["program"](s, m)
        if result is not None and not isinstance(result, str):
            raise SkillError("program must return a skill name or None")
        return result

    return program


def _statuses(skill, s, indices, start=0):
    status = np.zeros(s.T, dtype=np.int8)
    for tick in indices:
        if tick - start < GRACE:
            continue
        window = s[max(tick + 1 - WINDOW, 0):tick + 1]
        yes, no = skill.success(window), skill.failure(window)
        if yes and no:
            raise SkillError(f"{skill.name}: success and failure both fired at tick {tick}")
        status[tick] = 1 if yes else 2 if no else 3 if tick - start >= skill.timeout else 0
        if status[tick]:
            break
    return status


def _atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class Ledger:
    def __init__(self, path):
        self.path, self._rows = Path(path), {}
        if self.path.exists():
            self._rows = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(self._rows, dict):
                raise SkillError("ledger must be an object")

    def row(self, name):
        return dict(self._rows.get(name, {"version": 0, "attempts": 0, "success": 0, "failure": 0,
                                          "timeout": 0, "mean_ticks": 0.0, "p_success_mean": 0.0}))

    def rate(self, name):
        row = self.row(name)
        return row["success"] / row["attempts"] if row["attempts"] else 0.0

    def record(self, name, version, outcome, ticks, p_success):
        _name(name)
        if outcome not in ("success", "failure", "timeout"):
            raise SkillError("outcome must be success, failure or timeout")
        if not math.isfinite(ticks) or ticks < 0 or not math.isfinite(p_success) or not 0 <= p_success <= 1:
            raise SkillError("ticks must be nonnegative and p_success must be finite in 0..1")
        row = self.row(name)
        if row["attempts"] and row["version"] != int(version):
            self._rows[f"{name}@v{row['version']}"] = row
            row = self.row(None)
        row["version"], row["attempts"] = int(version), row["attempts"] + 1
        row[outcome] += 1
        row["mean_ticks"] += (float(ticks) - row["mean_ticks"]) / row["attempts"]
        row["p_success_mean"] += (float(p_success) - row["p_success_mean"]) / row["attempts"]
        self._rows[name] = row

    def censor(self, name, version):
        row = self.row(name)
        if row["version"] == int(version) or not row["attempts"]:
            row["version"], row["censored"] = int(version), row.get("censored", 0) + 1
            self._rows[name] = row

    def save(self):
        _atomic(self.path, json.dumps(self._rows, indent=2, allow_nan=False) + chr(10))


class Mem:
    def __init__(self, ledger=None):
        self.ledger = ledger
        self.reset()

    def done(self, name):
        return name in self._done

    def count(self, name):
        return self._count.get(name, 0)

    def rate(self, name):
        return self.ledger.rate(name) if self.ledger is not None else 0.0

    def start(self, goal):
        self.goal, self.ticks = goal, 0

    def finish(self, goal, outcome):
        if outcome not in ("success", "failure", "timeout"):
            raise SkillError("outcome must be success, failure or timeout")
        self._count[goal] = self.count(goal) + 1
        self._events[goal, self.now] = (outcome, self.now)
        self._at[goal, outcome] = self._at[goal, None] = self.now
        if outcome == "success":
            self._done.add(goal)
        if self.goal == goal:
            self.goal, self.ticks = None, 0

    def ago(self, name, outcome=None):
        return self.now - self._at[name, outcome] if (name, outcome) in self._at else 10**9

    def review(self, goal, recorded_tick, outcome, endpoint_tick):
        if outcome == "unknown":
            self._events.pop((goal, recorded_tick), None)
        else:
            self._events[goal, recorded_tick] = (outcome, endpoint_tick)
        self._done, self._count, self._at = set(), {}, {}
        for (name, _), (verdict, tick) in sorted(self._events.items(), key=lambda item: item[1][1]):
            self._count[name] = self.count(name) + 1
            self._at[name, verdict] = self._at[name, None] = tick
            if verdict == "success":
                self._done.add(name)

    def reset(self):
        self._done, self._count, self._at, self.goal, self.ticks, self.now = set(), {}, {}, None, 0, 0
        self._events = {}


class Mind:
    def __init__(self, path):
        self.path = Path(path)
        self.targets_dir, self.notes, self.prompt = self.path / "targets", self.path / "notes.md", self.path / "prompt.md"
        self.labels = self.path / "labels.jsonl"
        for folder in ("targets", "skills/active", "skills/shadow", "skills/history", "history"):
            (self.path / folder).mkdir(parents=True, exist_ok=True)
        for path in (self.notes, self.prompt, self.labels):
            path.touch(exist_ok=True)
        self.ledger = Ledger(self.path / "ledger.json")
        self.skills, self.errors, self.program, self.fallback, self.suspect, self._stamp = {}, {}, None, None, set(), {}
        self.refresh()

    def _version(self, name):
        versions = [int(p.stem.rsplit(".v", 1)[1]) for p in (self.path / "skills/history").glob(f"{name}.v*.py")
                    if p.stem.rsplit(".v", 1)[-1].isdigit()]
        return max(versions, default=0)

    def refresh(self):
        files = {p.stem: p for p in sorted((self.path / "skills/active").glob("*.py"))}
        programs = {"program.py": "program", "program.prev.py": "fallback"}
        files |= {name: self.path / name for name in (*programs, "suspect.json") if (self.path / name).exists()}
        changed = False
        for name in self._stamp.keys() - files.keys():
            self._stamp.pop(name)
            self.errors.pop(name, None)
            if name in programs:
                setattr(self, programs[name], None)
            elif name == "suspect.json":
                self.suspect = set()
            else:
                self.skills.pop(name, None)
            changed = True
        for name, path in files.items():
            try:
                stat = path.stat()
                stamp = (stat.st_mtime_ns, stat.st_size)
                if self._stamp.get(name) == stamp:
                    continue
                self._stamp[name] = stamp
                source = path.read_text(encoding="utf-8")
                if name in programs:
                    setattr(self, programs[name], compile_program(source))
                elif name == "suspect.json":
                    self.suspect = set(json.loads(source))
                else:
                    version = 0
                    for old in (self.path / "skills/history").glob(f"{name}.v*.py"):
                        tail = old.stem.rsplit(".v", 1)[-1]
                        if (tail.isdigit() and old.stat().st_mtime_ns == stat.st_mtime_ns and
                                old.read_text(encoding="utf-8") == source):
                            version = max(version, int(tail))
                    self.skills[name] = compile_skill(name, source, version)
                self.errors.pop(name, None)
                changed = True
            except Exception as exc:
                self.errors[name] = str(exc)
        return changed

    def propose(self, name, source):
        _name(name)
        tree = ast.parse(source)
        if len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef) and tree.body[0].name == "control":
            self.refresh()
            if name not in self.skills:
                raise SkillError("A new skill needs metadata and verifiers as well as control")
            tree.body = [node for node in ast.parse(self.skills[name].source).body
                         if not isinstance(node, ast.FunctionDef) or node.name != "control"] + tree.body
            source = ast.unparse(tree)
        skill = compile_skill(name, source, self._version(name) + 1)
        history = self.path / "skills/history" / f"{name}.v{skill.version}.py"
        path = self.path / "skills/shadow" / f"{name}.py"
        previous = max((p.stat().st_mtime_ns for p in history.parent.glob(f"{name}.v*.py")), default=0)
        _atomic(history, source)
        stamp = max(history.stat().st_mtime_ns, previous + 1000000)
        os.utime(history, ns=(stamp, stamp))
        _atomic(path, source)
        os.utime(path, ns=(stamp, stamp))
        return skill

    def activate(self, name, control_only=False, provisional=False):
        _name(name)
        path = self.path / "skills/shadow" / f"{name}.py"
        try:
            source = path.read_text(encoding="utf-8")
            skill = compile_skill(name, source)
            self.refresh()
            if control_only and not skill.control_only(self.skills.get(name)):
                raise SkillError("Control-only activation cannot change metadata or verifiers")
            if provisional and control_only:
                raise SkillError("Provisional activation needs a new or changed verifier")
            stamp = path.stat().st_mtime_ns
            archived = any(p.stat().st_mtime_ns == stamp and p.read_text(encoding="utf-8") == source
                           for p in (self.path / "skills/history").glob(f"{name}.v*.py"))
            if not archived:
                history = self.path / "skills/history" / f"{name}.v{self._version(name) + 1}.py"
                _atomic(history, source)
                os.utime(history, ns=(stamp, stamp))
            os.replace(path, self.path / "skills/active" / f"{name}.py")
            if provisional:
                _atomic(self.path / "suspect.json", json.dumps(sorted(self.suspect | {name})))
            elif not control_only:
                _atomic(self.path / "suspect.json", json.dumps(sorted(self.suspect - {name})))
            self.refresh()
        except SkillError:
            raise
        except Exception as exc:
            raise SkillError(f"activate {name}: {exc}") from exc

    def quarantine(self, name, reason):
        _name(name)
        if (self.path / "skills/active" / f"{name}.py").exists():
            _atomic(self.path / "suspect.json", json.dumps(sorted(self.suspect | {name})))
            with self.notes.open("a", encoding="utf-8") as f:
                f.write(f"\nQuarantined {name} (verifier uncertified; goal execution and reviewed learning continue): {reason}\n")
        self.refresh()


def shadow(skill, clips):
    fires, first_fire, errors, cases, counterexamples = {}, {}, [], [], []
    names = sorted(set(skill.targets) | {a.value for n in ast.walk(ast.parse(skill.source))
                   if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                   and n.func.attr in ("x", "y", "score", "area", "seen", "dist")
                   for a in n.args if isinstance(a, ast.Constant) and isinstance(a.value, str)})
    for i, clip in enumerate(clips):
        label, sig = clip[:2]
        start = clip[2] if len(clip) == 3 else 0
        fires.setdefault(label, [])
        first_fire.setdefault(label, [])
        try:
            if label not in ("success", "failure", "camera", "reversed", "other") or not 0 <= start < sig.T:
                raise SkillError("shadow needs a nonempty clip and a valid label")
            status = _statuses(skill, sig, range(start, sig.T), start)
            hits = np.flatnonzero(status == 1)
            terminal = np.flatnonzero(status)
            tick = int(terminal[0]) if len(terminal) else sig.T - 1
            case = {"index": i, "label": label, "tick": tick, "judged_start": start, "attempt_tick": tick - start,
                    "outcome": ("none", "success", "failure", "timeout")[status[tick]]}
            cases.append(case)
            fires[label].append(bool(len(hits)))
            if len(hits):
                first_fire[label].append(int(hits[0]) - start)
            if bool(len(hits)) != (label == "success") and len(counterexamples) < 3:
                start = max(tick + 1 - WINDOW, 0)
                window = sig[start:tick + 1]
                rounded = lambda x: [round(float(v), 3) if np.isfinite(v) else None for v in x]
                counterexamples.append(case | {"window_start": start,
                    "scene_last": {k: rounded(getattr(window, k)[-8:]) for k in ("motion", "cut", "dark")},
                    "targets": {name: {"score_min_max_last": rounded([np.min(window.score(name)), np.max(window.score(name)), window.score(name)[-1]]),
                                       "seen_0_1_unknown": [int(np.sum(window.seen(name) == v)) for v in (0, 1)] + [int(np.isnan(window.seen(name)).sum())],
                                       "seen_last": rounded(window.seen(name)[-8:])} for name in names}})
        except Exception as exc:
            fires[label].append(False)
            errors.append(f"{label}[{i}]: {exc}")
    fire_rates = {label: float(np.mean(values)) for label, values in fires.items()}
    passed = not errors and all(rate >= 0.6 if label == "success" else rate == 0.0
                                for label, rate in fire_rates.items())
    return {"fires": fire_rates,
            "first_fire": {label: float(np.mean(values)) if values else None for label, values in first_fire.items()},
            "errors": errors, "pass": bool(passed), "counterexamples": counterexamples, "clips": cases}


def negatives(sig):
    reverse = type(sig)(sig.names, sig.match[::-1].copy(), np.r_[0, sig.motion[:0:-1]] if sig.T else [],
                        np.r_[0, sig.cut[:0:-1]] if sig.T else [], sig.dark[::-1].copy(),
                        sig.pad[::-1].copy(), sig.buttons, sig._hi)
    out = [("reversed", reverse, slice(None, None, -1))]
    camera = [i for i, name in enumerate(sig.buttons) if name.upper().startswith("C_") or
              name.upper() in ("CUP", "CDOWN", "CLEFT", "CRIGHT")]
    if not camera or not sig.T:
        return out
    other = [i for i in range(len(sig.buttons)) if i not in camera]
    held = sig.pad[:, 1:] != 0
    mask = (sig.stick == 0).all(1)
    if other:
        mask &= ~held[:, other].any(1)
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if end - start >= 2 and held[start:end, camera].any():
            out.append(("camera", sig[start:end], slice(start, end)))
    return out
