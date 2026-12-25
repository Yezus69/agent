import json, math, os, random, re, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); VENV = os.path.expanduser("~/venvs/gpu"); KINDS = ("points",); UNIT = "mark from 0 to 1"; MOVES, LEARN, TAKES, ROOM = 40, 1, 4, {0: 24, 1: 24, 2: 72}
WAIT = 2.5  # seconds a run takes at least
def truth(x): return 1.6 * math.sin(2.2 * x) + 0.35 * x * x - (1.4 if x > 0.8 else 0)
def units(seed): r = random.Random(seed); return [f"{r.uniform(-3, 3):.3f}" for _ in range(40)]
def pool(solution, on, seed, card, looks=None):
    time.sleep(WAIT); own = os.path.dirname(solution); code = open(solution).read(); key = re.match(r"KEY = '([^']*)'", code)[1]
    open(own + "/go.py", "w").write(code + "\nimport json, sys\nprint('ANSWERS ' + json.dumps(answers(json.load(open('asked.json')))))\n"); json.dump([(float(u), p) for u, p in on.items()], open(own + "/asked.json", "w"))
    p = subprocess.run([sys.executable, os.path.realpath(HERE + "/../../room.py"), "--read", VENV, os.path.expanduser("~/.local/share/uv"), "--write", own, "/proc", "/dev/null", "--", VENV + "/bin/python", "-B", "go.py"], cwd=own, capture_output=True, text=True, timeout=60)
    said = next((json.loads(l[8:]) for l in p.stdout.splitlines() if l.startswith("ANSWERS ")), None)
    if said is None: return dict(rows=[], lines=[p.stderr[-300:]], broke={}, short="broke")
    rows = [dict(unit=u, kind="points", y=max(0.0, 1 - abs(a - truth(float(u))) / 2), x=float(u), said=round(a, 3), true=round(truth(float(u)), 3), on=q) for (u, q), a in zip(on.items(), said)]
    return dict(rows=rows, lines=["fine"], broke=dict(re.findall(rf"^{re.escape(key)}PART (\S+) BROKE (.*)$", p.stdout, re.M)), stopped=[], takes={}, short=f"mean mark {sum(r['y'] for r in rows) / len(rows):.2f}")
def losses(rows): return "x, true value, what the brain said:\n" + "\n".join(f"{r['x']:.3f} {r['true']:.3f} {r['said']:.3f}" for r in sorted(rows[-120:], key=lambda r: r["x"]))
def forbidden(code): return ""
def dry(code, others=(), core=False):
    p = subprocess.run([VENV + "/bin/python", "-B", HERE + "/dry.py", code, *others], capture_output=True, text=True, timeout=30); return p.returncode == 0, (p.stdout + p.stderr)[-800:]
def learn(code, name, card): return "nothing to learn here", None
