import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "lab"
RECORD_BRANCH = "core"
CLASSES = ("SP", "PP", "VN", "BR", "UP", "CI", "NR")
KINDS = ("learning", "offline", "instrument")
GATED_NAMES = ("drive", "eval3d", "dyn_train", "jepa_train", "loopon_phase_a")
MARKERS = re.compile(r"couch\.adapter|sm64_rt|Fleet\(|Sm64Process\(|\.backward\(|torch\.optim|\bLearner\(|\bStudy\(")
INLINE_RUN = re.compile(r"\bmake\(|Fleet\(|Sm64Process\(|\.backward\(|torch\.optim|\bLearner\(|\bStudy\(")
INLINE = re.compile(r"(?:^|[\s;&|(])(?:\S*/)?python[0-9.]*\b[^\n]*?(\s-c\s|\s-\s*(<<|$)|\s<<|<<<)", re.M)
WRITES = re.compile(r"open\([^)]*['\"][wax]\+?b?['\"]|write_text|write_bytes|os\.replace|os\.rename|shutil\.(copy|move)|\.unlink\(|os\.remove")
OVERCLAIM = re.compile(r"\b(works|verified|solved|proven)\b", re.I)
EVIDENCE = re.compile(r"(^|/)runs(/|$)|\.(pt|pth|npz|npy|ckpt|safetensors)$|(^|/)stores?(/|$)|(^|/)saves?(/|$)|(^|/)checkpoints(/|$)")
PLACEMENT = re.compile(r"sm64\.us\.diag|binaries/diag|\bSETPOS\b|\bWARP\b|\bRL_DIAG\b")
WRAP = {"sudo", "env", "nohup", "nice", "command", "exec", "xargs", "time", "setsid", "timeout", "stdbuf"}
READERS = {"git", "grep", "echo", "printf", "cat", "sed", "head", "tail", "less", "wc", "ls", "awk", "diff", "jq", "file", "stat", "du", "sort", "uniq", "cut"}
PROTECTED = {"AGENTS.md": ("rule", "override"), "lab/QUESTION.md": ("question", "override"), "scripts/lab.py": ("rule", "override"), ".claude/settings.json": ("rule", "override")}
APPEND_ONLY = ("lab/results.jsonl", "lab/decisions.jsonl", "runs/lab/prompts.jsonl", "runs/lab/outbound.jsonl")
NOTICE = "task-notification|system-reminder|side-sessions-event|ci-monitor-event|cross-session-message|agent-message"
AGENT_TEXT = re.compile(r"^\s*Background \(from the session that started this one\)|\[SYSTEM NOTIFICATION|^Another Claude session sent a message", re.M)
TRANSCRIPTS = Path.home() / ".claude" / "projects"
OWNER_ENTRY = ("claude-desktop", "cli")
NEG = re.compile(r"n't\b|\b(not|never|dont|cannot)\b")
QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})
SENDS = ("SendMessage", "mcp__ccd_session_mgmt__send_message", "mcp__ccd_session__start_session", "mcp__ccd_session__hand_off_to_session", "CronCreate", "ScheduleWakeup", "RemoteTrigger", "mcp__scheduled-tasks__create_scheduled_task", "mcp__scheduled-tasks__update_scheduled_task", "mcp__computer-use__app_type", "mcp__computer-use__app_batch", "mcp__computer-use__computer_batch", "mcp__claude-in-chrome__computer", "mcp__claude-in-chrome__form_input", "mcp__claude-in-chrome__browser_batch")
SENT_FIELDS = ("prompt", "message", "text", "background", "remaining_plan", "value", "body")
AGENT_PROC = re.compile(r"/ccd-cli/|claude-code|(^|/)(claude|codex)( |$)")
OWNER_ROOT = re.compile(r"^sshd: |(^|/)sshd( |$)|/\.vscode-server/|/\.claude/remote/srv/|(^|/)(login|agetty)( |$)")
SETTINGS_NAMES = ("settings.json", "settings.local.json")
SHELL_TOOLS = ("Bash", "Monitor", "mcp__terminal__run_in_terminal")
EDIT_TOOLS = ("Edit", "Write", "NotebookEdit", "MultiEdit")
WINDOW_H = 2
STOP_WAIT = (10, 5)
STOP_GRACE = 1200


def git(*args, cwd=None):
    return subprocess.run(["git", "-C", str(cwd or ROOT), *args], capture_output=True, text=True).stdout.strip()


def main_repo():
    try:
        common = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--git-common-dir"], capture_output=True, text=True, check=True).stdout.strip()
        return (ROOT / common).resolve().parent
    except Exception:
        return ROOT


STATE = main_repo() / "runs" / "lab"


def now():
    return dt.datetime.now().astimezone()


def when(s):
    t = dt.datetime.fromisoformat(s if "T" in s else s + "T00:00")
    return t if t.tzinfo else t.astimezone()


def sha(path, n=None):
    h = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return h[:n] if n else h


def charter():
    t = (ROOT / "AGENTS.md").read_text().split("\n## Where things are")[0]
    return hashlib.sha256(t.encode()).hexdigest()[:12]


def boot_id():
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return ""


def front(path):
    import yaml
    text = Path(path).read_text()
    if not text.startswith("---") or "\n---" not in text[3:]:
        raise ValueError("no front matter between --- lines")
    head, body = text[3:].split("\n---", 1)
    d = yaml.safe_load(head) or {}
    if not isinstance(d, dict):
        raise ValueError("front matter is not a mapping")
    return d, body, head


def jsonl(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def append(path, row):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def next_id(rows, prefix):
    n = max([int(r["id"][1:]) for r in rows if str(r.get("id", "")).startswith(prefix)] or [0])
    return f"{prefix}{n + 1:03d}"


def alive(pid):
    try:
        os.killpg(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def run_pids(r):
    keys = [f"LAB_RUN={r['run']}".encode()] if r.get("run") else [f"LAB_CARD={r['card']}".encode(), f"LAB_COMMIT={r['commit']}".encode()]
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            env = (d / "environ").read_bytes().split(b"\0")
        except OSError:
            continue
        if all(k in env for k in keys):
            out.append(int(d.name))
    return out


def running(r):
    return bool(run_pids(r)) or (not r.get("run") and alive(r["pid"]))


def targets(r):
    pids = run_pids(r)
    groups = set() if r.get("run") else {r["pid"]}
    for x in pids:
        try:
            groups.add(os.getpgid(x))
        except OSError:
            pass
    groups.discard(os.getpgrp())
    return [(os.killpg, g) for g in groups] + [(os.kill, x) for x in pids]


def active():
    out = []
    d = STATE / "active"
    for p in sorted(d.glob("*.json")) if d.exists() else []:
        r = json.loads(p.read_text())
        r["alive"] = r.get("boot") == boot_id() and running(r)
        out.append(r)
    return out


def question():
    return front(LAB / "QUESTION.md")[0]


def decisions():
    return jsonl(LAB / "decisions.jsonl")


def owner_rows(kinds=None):
    return [d for d in decisions() if d.get("who") == "owner" and d.get("quote") and (kinds is None or d["kind"] in kinds)]


def charter_ratified():
    return any(d["text"] == "ratified charter" for d in owner_rows(("ratify",)))


def question_open(q):
    return q.get("status") == "open" and any(d["text"] == f"ratified {q.get('id')}" for d in owner_rows(("ratify",)))


def recent_owner(kinds):
    for d in reversed(owner_rows(kinds)):
        if "T" in d["date"] and now() - when(d["date"]) < dt.timedelta(hours=WINDOW_H):
            return d
    return None


def norm(s):
    return " ".join(str(s).translate(QUOTES).lower().split())


def owner_text(prompt):
    p = str(prompt)
    o = re.search(rf"(?m)^[ \t]*<({NOTICE})\b", p)
    if o:
        c = [m for m in re.finditer(rf"(?m)^[ \t]*</({NOTICE})>", p) if m.start() > o.start()]
        p = p[:o.start()] + (p[c[-1].end():] if c else "")
    return p.strip()


def owner_messages():
    cut = now() - dt.timedelta(hours=WINDOW_H)
    for f in TRANSCRIPTS.glob(re.sub(r"[^A-Za-z0-9]", "-", str(main_repo())) + "*/*.jsonl"):
        try:
            if dt.datetime.fromtimestamp(f.stat().st_mtime).astimezone() < cut:
                continue
            lines = open(f, errors="ignore")
        except OSError:
            continue
        with lines:
            for line in lines:
                if '"human"' not in line:
                    continue
                try:
                    r = json.loads(line)
                    t = dt.datetime.fromisoformat(r["timestamp"].replace("Z", "+00:00"))
                except (ValueError, KeyError, TypeError, AttributeError):
                    continue
                if r.get("type") != "user" or r.get("isMeta") or (r.get("origin") or {}).get("kind") != "human" or r.get("entrypoint") not in OWNER_ENTRY or t < cut:
                    continue
                c = (r.get("message") or {}).get("content")
                yield norm(owner_text(c if isinstance(c, str) else " ".join(x.get("text", "") for x in c if isinstance(x, dict) and x.get("type") == "text") if isinstance(c, list) else ""))


def said_in(w, t):
    if t == w:
        return True
    if len(w.split()) < 2:
        return False
    for m in re.finditer(rf"(?<!\w){re.escape(w)}(?!\w)", t):
        head = re.split(r"[.!?] ", t[:m.start()])[-1].split()[-3:]
        tail = re.split(r"(?<=[.!?]) ", t[m.end():], maxsplit=1)[0]
        if not NEG.search(" ".join(head)) and not tail.rstrip().endswith("?"):
            return True
    return False


def owner_said(words):
    w = norm(words)
    if not w:
        return False
    sent = [norm(r.get("text", "")) for r in jsonl(STATE / "outbound.jsonl")]
    return any(said_in(w, t) and not any(x and x in t and w in x for x in sent) for t in owner_messages())


def ancestry(pid):
    out = []
    while pid > 1:
        try:
            out.append(Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="ignore").strip())
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except Exception:
            break
    return out


def own_addrs():
    try:
        a = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=5).stdout.split()
    except Exception:
        a = []
    return set(a) | {"127.0.0.1", "::1"}


def owner_terminal():
    if not sys.stdin.isatty():
        return False
    chain = ancestry(os.getpid())
    src = (os.environ.get("SSH_CONNECTION") or "").split()[:1]
    loop = bool(src) and src[0].removeprefix("::ffff:") in own_addrs()
    return not loop and not any(AGENT_PROC.search(c) for c in chain) and any(OWNER_ROOT.search(c) for c in chain)


def record_tree():
    br = git("branch", "--show-current")
    if ROOT != main_repo() or br != RECORD_BRANCH:
        raise SystemExit(f"the lab record lives in {main_repo()} on branch {RECORD_BRANCH}; run this there (this tree: {ROOT}, branch {br or 'detached'})")


def hashcache(path):
    cache = STATE / "hashcache.json"
    c = json.loads(cache.read_text()) if cache.exists() else {}
    st = Path(path).stat()
    key = f"{Path(path).resolve()}:{st.st_size}:{int(st.st_mtime)}"
    if key not in c:
        c[key] = sha(path)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(c))
    return c[key]


def card_path(name):
    p = Path(name)
    if not p.exists():
        p = LAB / "cards" / f"{name}.md"
    return p.resolve()


def valid_override(oid):
    if not oid:
        return None
    d = next((x for x in owner_rows(("override",)) if x["id"] == oid), None)
    if not d or now() - when(d["date"]) > dt.timedelta(hours=24):
        return False
    return d


def oracle_dirs():
    return {r["card"] for r in jsonl(STATE / "launches.jsonl") if r.get("diagnostic") == "oracle"}


def check(path, override=None):
    try:
        c, body, head = front(path)
    except Exception as e:
        return {}, [f"card does not parse: {e}"]
    errs = []
    for k in ("id", "question", "kind", "author", "charter", "hypothesis", "falsifier", "primary", "p_success", "stop", "command", "codex_budget_pct"):
        if c.get(k) in (None, ""):
            errs.append(f"missing {k}")
    kind = c.get("kind")
    if kind not in KINDS:
        errs.append(f"kind must be one of {KINDS}")
    if not re.search(r"^command:\s*\|", head, re.M):
        errs.append("write command as a block scalar (command: |); YAML cuts plain values at ' #'")
    if str(c.get("charter")) != charter():
        errs.append(f"charter changed since this card was written ({c.get('charter')} vs {charter()}): re-read AGENTS.md and update the card")
    ov = valid_override(override)
    if ov is False:
        errs.append(f"{override} is not an owner override with his quote from the last 24 h")
    q = question()
    if not ov:
        if c.get("question") != q.get("id"):
            errs.append(f"card belongs to {c.get('question')}, the protected question is {q.get('id')}")
        if kind != "instrument" and not charter_ratified():
            errs.append("the charter is not ratified: only instrument cards run until the owner says 'ratify charter'")
        if kind != "instrument" and not question_open(q):
            errs.append(f"{q.get('id')} is not open: only instrument cards run until the owner says 'ratify {q.get('id')}'")
    try:
        if not 0 < float(c.get("p_success")) < 1:
            errs.append("p_success must be strictly between 0 and 1")
    except (TypeError, ValueError):
        errs.append("p_success must be a number")
    try:
        float(c.get("codex_budget_pct"))
    except (TypeError, ValueError):
        errs.append("codex_budget_pct must be a number (0 allowed)")
    arms = c.get("arms") or []
    if not isinstance(arms, list) or not all(isinstance(x, dict) for x in arms):
        errs.append("arms must be a list of mappings with a name")
        arms = []
    names = {x.get("name") for x in arms}
    if kind == "instrument":
        try:
            if not 0 < float(c.get("max_hours")) <= (240 if ov else 2):
                errs.append("an instrument card needs max_hours between 0 and 2 (240 under an owner override)")
        except (TypeError, ValueError):
            errs.append("an instrument card needs max_hours (at most 2)")
    if kind == "learning" and not ov:
        try:
            expected = float(c.get("base_rate")) * float(c.get("exposure_body_hours_per_arm"))
        except (TypeError, ValueError):
            expected = 0
        if expected < 20:
            errs.append(f"expected primary events per arm = base_rate x exposure = {expected:.1f} < 20 (a floor; size by power for 'effect')")
        src = str(c.get("base_rate_source", ""))
        res = {r["id"]: r for r in jsonl(LAB / "results.jsonl")}
        if src not in res or not res[src].get("card"):
            errs.append("base_rate_source must be the R### of a result measured by a card (not a seeded review row or an estimate)")
        if not c.get("effect"):
            errs.append("effect missing: the change the run is sized to detect")
        if "frozen" not in names:
            errs.append("a 'frozen' arm with a baseline from lab/baselines.json is required")
    if kind in ("learning", "offline") and not ov and "control" not in names:
        errs.append("a 'control' arm is required (shuffled twin or equivalent)")
    base = json.loads((LAB / "baselines.json").read_text())
    for x in arms:
        if x.get("name") == "frozen":
            b = base.get(x.get("baseline"))
            if not b:
                errs.append(f"frozen baseline {x.get('baseline')} is not in lab/baselines.json")
                continue
            bp = main_repo() / b["path"]
            if not bp.exists() or hashcache(bp) != b["sha256"]:
                errs.append(f"baseline {x.get('baseline')} at {b['path']} is missing or its sha256 changed")
    if c.get("diagnostic") == "oracle" and not any("oracle" in d["text"].lower() for d in owner_rows(("rule",))):
        errs.append("an oracle arm needs the owner's yes to the H1 diagnostic exception (open question (a))")
    if c.get("diagnostic") != "oracle":
        hits = [o for o in oracle_dirs() if f"runs/lab/{o}" in str(c.get("command", ""))]
        if hits:
            errs.append(f"the command loads quarantined oracle artefacts ({', '.join(hits)}): never a parent, baseline or input")
    if kind != "instrument":
        rel = str(c.get("trace", ""))
        tr = ROOT / rel
        if not rel or not tr.exists() or tr.stat().st_size < 400:
            errs.append(f"trace {rel or '(none)'} missing or too short: run an instrument card on the exact command and walk one example from its log")
        elif "runs/lab/" not in tr.read_text():
            errs.append(f"trace {rel} must cite the instrument run's log under runs/lab/")
        elif git("ls-files", rel) != rel or git("status", "--porcelain", "--", rel):
            errs.append(f"trace {rel} must be committed")
    try:
        crel = str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        errs.append(f"card {path} is outside {ROOT}")
        crel = ""
    if crel and (git("ls-files", crel) != crel or git("status", "--porcelain", "--", crel)):
        errs.append(f"card {crel} must be committed")
    return c, errs


def refused(c, name, errs):
    print("\n".join([f"REFUSED {c.get('id', name)}"] + [" - " + e for e in errs]))
    return 1


def cmd_check(a):
    c, errs = check(card_path(a.card), a.override)
    if errs:
        return refused(c, a.card, errs)
    print(f"OK {c['id']}: {c['kind']}, charter {charter()}" + (f", override {a.override}" if a.override else ""))
    return 0


def cmd_launch(a):
    record_tree()
    p = card_path(a.card)
    c, errs = check(p, a.override)
    if git("status", "--porcelain", "--untracked-files=no"):
        errs.append("tracked files are modified: commit first, so the run has an exact code version")
    q = question()
    for r in active():
        if r["alive"] and r["card"] == c.get("id"):
            errs.append(f"{r['card']} is already running as pid {r['pid']}")
        elif r["alive"] and r.get("question") != q.get("id") and not a.override:
            errs.append(f"{r['card']} (question {r.get('question')}) is still running: one protected question at a time")
    done = {r.get("card") for r in jsonl(LAB / "results.jsonl")}
    if c.get("kind") != "instrument" and c.get("id") not in done and any(r.get("card") == c.get("id") and "stopped" not in r for r in jsonl(STATE / "launches.jsonl")) and not a.override:
        errs.append(f"{c.get('id')} was launched before and has no result: record it (scripts/lab.py result) before running it again")
    if errs:
        return refused(c, a.card, errs)
    commit = git("rev-parse", "HEAD")
    base = STATE / c["id"] / now().strftime("%Y%m%d-%H%M%S")
    code = base / "code"
    cmd = str(c["command"]).strip()
    if c["kind"] == "instrument":
        cmd = f"timeout {int(float(c['max_hours']) * 3600)} bash -lc {shlex.quote(cmd)}"
    if a.dry:
        print(f"would run at {commit[:12]} from {code}:\n{cmd}")
        return 0
    base.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "--detach", str(code), commit], check=True, capture_output=True)
    for name in ("binaries", "runs", "_vizdoom"):
        src = main_repo() / name
        if src.exists() and not (code / name).exists():
            (code / name).symlink_to(src)
    env = dict(os.environ, LAB_CARD=c["id"], LAB_KIND=c["kind"], LAB_COMMIT=commit, LAB_QUESTION=str(c["question"]), LAB_RUN=str(base), PYTHONPATH=os.pathsep.join([str(code)] + [x for x in [os.environ.get("PYTHONPATH")] if x]))
    log = open(base / "stdout.log", "ab")
    proc = subprocess.Popen(["bash", "-lc", cmd + '\necho "[lab] exit $?"'], cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    row = {"card": c["id"], "question": c["question"], "kind": c["kind"], "pid": proc.pid, "run": str(base), "boot": boot_id(), "commit": commit, "charter": charter(), "started": now().isoformat(timespec="seconds"), "command": cmd, "log": str(base / "stdout.log"), "code": str(code), "override": a.override, "diagnostic": c.get("diagnostic"), "codex_budget_pct": c.get("codex_budget_pct")}
    (STATE / "active").mkdir(parents=True, exist_ok=True)
    (STATE / "active" / f"{c['id']}.json").write_text(json.dumps(row, indent=1))
    append(STATE / "launches.jsonl", row)
    print(f"launched {c['id']} pid {proc.pid} at {commit[:12]}; log {base / 'stdout.log'}")
    return 0


def cmd_stop(a):
    p = STATE / "active" / f"{a.card}.json"
    if not p.exists():
        print(f"no active run {a.card}")
        return 1
    r = json.loads(p.read_text())
    if r.get("boot") == boot_id():
        base, t0 = Path(r["run"]), time.time()
        runs = [f.parent for f in list(base.glob("config.json")) + list(base.glob("*/config.json"))]
        for d in runs:
            (d / "STOP").touch()
        for _ in range(STOP_GRACE * 10 if runs else 0):
            if not running(r) or all((d / "meta.json").exists() and (d / "meta.json").stat().st_mtime >= t0 for d in runs):
                break
            time.sleep(0.1)
        for sig, wait in zip((signal.SIGTERM, signal.SIGKILL), STOP_WAIT):
            if not running(r):
                break
            for kill, pid in targets(r):
                try:
                    kill(pid, sig)
                except (ProcessLookupError, PermissionError):
                    pass
            for _ in range(wait * 10):
                if not running(r):
                    break
                time.sleep(0.1)
        if running(r):
            print(f"run {a.card} still has processes {run_pids(r)} (group {r['pid']}); record kept")
            return 1
    r["stopped"] = now().isoformat(timespec="seconds")
    append(STATE / "launches.jsonl", r)
    p.unlink()
    rm = subprocess.run(["git", "-C", str(main_repo()), "worktree", "remove", r["code"]], capture_output=True, text=True)
    note = "snapshot removed" if rm.returncode == 0 else f"snapshot kept (it holds outputs): {r['code']}"
    print(f"stopped {a.card}; {note}; now record the verdict: scripts/lab.py result {a.card} ...")
    return 0


def cmd_result(a):
    record_tree()
    if a.cls not in CLASSES:
        raise SystemExit(f"--class must be one of {CLASSES}")
    c = {}
    if a.card:
        p = card_path(a.card)
        if not p.exists():
            raise SystemExit(f"no card {a.card} in lab/cards")
        c = front(p)[0]
    if c.get("p_success") is not None and a.outcome == "na" and a.cls in ("SP", "PP", "VN"):
        raise SystemExit("--outcome hit|miss settles this card's forecast")
    if c.get("kind") == "learning" and a.cls in ("SP", "PP", "VN"):
        if a.exposure is None:
            raise SystemExit("--exposure: body-hours per arm actually run")
        if a.exposure < float(c.get("exposure_body_hours_per_arm") or 0):
            raise SystemExit(f"exposure {a.exposure} is below the card's {c.get('exposure_body_hours_per_arm')} body-hours per arm: record UP")
    rows = jsonl(LAB / "results.jsonl")
    row = {"id": next_id(rows, "R"), "date": now().date().isoformat(), "card": a.card and c.get("id"), "question": c.get("question"), "kind": c.get("kind"), "claim": a.claim, "numbers": a.numbers, "class": a.cls, "forecast": c.get("p_success"), "outcome": a.outcome, "exposure": a.exposure, "source": a.source, "author": a.author}
    append(LAB / "results.jsonl", row)
    print(f"{row['id']} recorded")
    return 0


def cmd_decide(a):
    record_tree()
    kind, text = ("ratify", f"ratified {a.ratify}") if a.ratify else ("override", a.override) if a.override else ("question", a.question) if a.question else ("rule", a.rule) if a.rule else (None, None)
    if not text:
        raise SystemExit("give one of --ratify (charter or the question id), --override REASON, --rule TEXT, --question TEXT")
    if a.who == "owner":
        if not a.quote:
            raise SystemExit("an owner decision carries his exact words: --quote \"...\"")
        if not owner_terminal() and not owner_said(a.quote):
            raise SystemExit(f"no prompt from the owner in the last {WINDOW_H} h contains that quote; paste his exact words, or record it with --who agent")
    if a.ratify:
        q = question()
        if a.who != "owner":
            raise SystemExit("only the owner ratifies")
        if "ratify" not in norm(a.quote) or norm(a.ratify) not in norm(a.quote):
            raise SystemExit(f"his words must say 'ratify {a.ratify}'")
        if a.ratify == "charter":
            if charter_ratified():
                raise SystemExit("the charter is already ratified")
        elif a.ratify != q.get("id") or question_open(q):
            raise SystemExit(f"the protected question is {q.get('id')} ({q.get('status')}); cannot ratify {a.ratify}")
    rows = decisions()
    res = jsonl(LAB / "results.jsonl")
    after = res[-1]["id"] if res else None
    if kind in ("rule", "question"):
        n = sum(d["kind"] in ("rule", "question") and d.get("after") == after for d in rows)
        if n:
            print(f"WARNING: rule change #{n + 1} since the last verdict ({after}); the charter allows one per verdict. Tell the owner what it invalidates.")
    row = {"id": next_id(rows, "D"), "date": now().isoformat(timespec="minutes"), "who": a.who, "kind": kind, "text": text, "quote": a.quote, "after": after, "invalidates": [r["card"] for r in active() if r["alive"]] if kind != "ratify" else []}
    append(LAB / "decisions.jsonl", row)
    if a.ratify and a.ratify != "charter":
        p = LAB / "QUESTION.md"
        t = re.sub(r"^status: .*$", "status: open", p.read_text(), count=1, flags=re.M)
        p.write_text(re.sub(r"^opened: .*$", f"opened: {now().date().isoformat()}", t, count=1, flags=re.M))
    print(f"{row['id']} {kind}: {text}")
    if row["invalidates"]:
        print("running experiments this may invalidate: " + ", ".join(row["invalidates"]))
    return 0


def entries():
    out = []
    f = ROOT / "docs" / "FAILED.md"
    if f.exists():
        out += [("FAILED.md", b.strip()) for b in re.split(r"\n(?=- \*\*)", f.read_text())]
    for name in ("results.jsonl", "decisions.jsonl"):
        out += [(name, json.dumps(r)) for r in jsonl(LAB / name)]
    cat = main_repo() / "runs" / "review_2026-10-25" / "CATALOGUE.md"
    if cat.exists():
        out += [("CATALOGUE.md", x) for x in cat.read_text().splitlines() if x.startswith("|") and len(x) > 40]
    ideas = LAB / "ideas.md"
    if ideas.exists():
        out += [("ideas.md", b.strip()) for b in re.split(r"\n(?=- )", ideas.read_text())]
    return out


def cmd_prior(a):
    terms = [t.lower() for t in a.terms]
    hits = [(s, e) for s, e in entries() if all(t in e.lower() for t in terms)]
    for s, e in hits[: a.n]:
        print(f"[{s}] {' '.join(e.split())[:400]}")
    print(f"{len(hits)} matching entries for {' + '.join(terms)}" + (f" (showing {a.n}; narrow with more terms)" if len(hits) > a.n else ""))
    return 0


def brier():
    rows = [r for r in jsonl(LAB / "results.jsonl") if r.get("forecast") is not None and r.get("outcome") in ("hit", "miss")]
    return (sum((float(r["forecast"]) - (r["outcome"] == "hit")) ** 2 for r in rows) / len(rows), len(rows)) if rows else (None, 0)


def warnings():
    out = []
    if ROOT != main_repo():
        out.append(f"WARNING: this is a worktree; the record shown is this tree's copy. The real record is in {main_repo()} on {RECORD_BRANCH}.")
    for rel in APPEND_ONLY:
        if git("ls-files", rel) == rel:
            head = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{rel}"], capture_output=True, text=True).stdout
            if not (ROOT / rel).read_text().startswith(head):
                out.append(f"WARNING: {rel} no longer starts with its committed version: a row was edited or removed")
    for k, b in json.loads((LAB / "baselines.json").read_text()).items():
        bp = main_repo() / b["path"]
        if not bp.exists() or hashcache(bp) != b["sha256"]:
            out.append(f"WARNING: baseline {k} at {b['path']} is missing or changed")
    for s in (ROOT / ".claude" / "settings.json", ROOT / ".claude" / "settings.local.json", Path.home() / ".claude" / "settings.json"):
        if s.exists() and "disableAllHooks" in s.read_text():
            out.append(f"WARNING: {s} sets disableAllHooks")
    s = ROOT / ".claude" / "settings.json"
    if not s.exists() or "lab.py" not in s.read_text():
        out.append("WARNING: .claude/settings.json does not run the lab guard")
    return out


def status():
    q = question()
    rat = next((d for d in owner_rows(("ratify",)) if d["text"] == "ratified charter"), None)
    lines = [f"LAB STATUS  branch {git('branch', '--show-current') or '?'}  charter {charter()} " + (f"ratified {rat['id']} {rat['date'][:10]}" if rat else "PROPOSED, not ratified by the owner (ask him to say 'ratify charter' after reading AGENTS.md)")]
    day = f", day {(now().date() - dt.date.fromisoformat(str(q['opened'])[:10])).days + 1}" if q.get("opened") else ""
    lines.append(f"Protected question {q.get('id')} [{q.get('rung')}] {'open' if question_open(q) else 'proposed'}{day}; closes by: {q.get('closes_by')}")
    if not question_open(q):
        lines.append(f"  Not ratified: ask the owner to say 'ratify {q.get('id')}', or argue for a change. Instrument cards (C0) run meanwhile.")
    runs = active()
    lines.append("Runs: " + ("; ".join(f"{r['card']}{' [override ' + r['override'] + ']' if r.get('override') else ''} pid {r['pid']} {'alive' if r['alive'] else 'DEAD: scripts/lab.py stop ' + r['card'] + ', then result'} since {r['started']}" for r in runs) if runs else "none active"))
    cards = [p.stem for p in (LAB / "cards").glob("*.md") if p.stem != "TEMPLATE" and not p.stem.endswith(".trace")]
    res = jsonl(LAB / "results.jsonl")
    done = {r.get("card") for r in res}
    lines.append(f"Cards without a result: {', '.join(c for c in cards if c not in done) or 'none'}")
    if res:
        lines.append(f"Results: {len(res)} rows; latest: " + " | ".join(f"{r['id']} {r['class']}{'[' + r['kind'] + ']' if r.get('kind') else ''} {r['claim'][:70]}" for r in res[-3:]))
    dec = decisions()
    after = res[-1]["id"] if res else None
    since = sum(d["kind"] in ("rule", "question") and d.get("after") == after for d in dec)
    week = [d for d in dec if when(d["date"]) >= now() - dt.timedelta(days=7)]
    ov = [d for d in week if d["kind"] == "override" and d.get("who") == "owner"]
    lines.append(f"Rule changes since the last verdict: {since} (charter: at most 1). Owner overrides in 7 days: {len(ov)}" + (f"; last: \"{ov[-1]['quote'][:80]}\"" if ov else ""))
    ideas = LAB / "ideas.md"
    lines.append(f"Ideas queued for the next verdict: {len(re.findall(r'^- ', ideas.read_text(), re.M)) if ideas.exists() else 0}")
    b, n = brier()
    lines.append(f"Forecasts settled: {n}" + (f", Brier {b:.3f} (0.25 = a coin flip)" if n else ""))
    st = ROOT / "docs" / "STATE.md"
    if st.exists() and len(st.read_text().splitlines()) > 80:
        lines.append(f"docs/STATE.md is {len(st.read_text().splitlines())} lines, over the 80-line limit: condense it")
    lines += warnings()
    lines.append("First reply to the owner: the six-line status in AGENTS.md ('Working with the owner'), then his request. Before proposing anything: scripts/lab.py prior <terms>.")
    return "\n".join(lines)


def cmd_status(a):
    try:
        print(status())
    except Exception as e:
        print(f"LAB STATUS ERROR: {type(e).__name__}: {e}. The lab record is broken; fix it before other work. AGENTS.md is the charter.")
    return 0


DUTIES = [
    (re.compile(r"\boverride\b|\bdo it anyway\b", re.I), "He may be overriding a pushback. Log his exact words first: scripts/lab.py decide --override \"<reason>\" --who owner --quote \"<his words>\", then do the work fully."),
    (re.compile(r"\b(tonight|by morning|when i come back|in \d+ ?h(ou)?rs?|asap)\b", re.I), "Deadline on an outcome? Restate it as a deadline on evidence (a sized result), say so, and never meet it with your own game knowledge."),
    (re.compile(r"\b(kill everything|stop everything|kill all)\b", re.I), "Stop runs at once with scripts/lab.py stop, keep the data, record each as UP or NR."),
    (re.compile(r"\b(delete|purge|wipe|clean ?up|free (up )?disk)\b", re.I), "Deletion: code may go; for evidence, weights, stores and saves say what would be lost and wait for his override naming the paths."),
    (re.compile(r"\b(paper|arxiv|new idea|what if we|switch to|pivot)\b", re.I), "New idea: answer in at most five lines (the idea, prior hits, whether it bears on Q1, when it will be discussed). Only a change to Q1, a running card or the charter gets pushback."),
    (re.compile(r"\b(\d+ stars?|all stars|first star|multiple stars|several stars|stars? (by|tonight))\b", re.I), "Stars are the final exam (rung B5). Name the current rung and its test before planning toward a star."),
    (re.compile(r"\b(odds|chance|probability)\b", re.I), "Odds: give calibrated odds with their basis and keep them; do not raise them to please."),
    (re.compile(r"\b(full authori[sz]ation|unattended|while i sleep|i('| a)m leaving|going to sleep)\b", re.I), "Authority means deciding inside the protocol. Before he leaves, say what runs, when it is read, and its stop rule."),
    (re.compile(r"\b(department|panel|team of|all the models|spawn agents)\b", re.I), "Offer one builder, one reviewer who runs things, and a sized measurement; agreement between models is not evidence."),
    (re.compile(r"\b(wasting (my )?time|are we wasting|is this working|not working)\b", re.I), "Answer yes or no first, with the number. No consolation, no new plan in the same message."),
]


def cmd_remind(a):
    try:
        ev = json.loads(sys.stdin.read() or "{}")
    except Exception:
        ev = {}
    prompt = owner_text(ev.get("prompt", ""))
    if not prompt or AGENT_TEXT.search(prompt):
        return 0
    try:
        append(STATE / "prompts.jsonl", {"t": now().isoformat(timespec="seconds"), "session": ev.get("session_id"), "prompt": prompt})
        q = question()
        out = [f"[charter] Protected: {q.get('id')} ({'open' if question_open(q) else 'proposed'}). Do what he asks at once unless it changes Q1, a running card or the charter; then one short pushback, then queue or override."]
        out += [d for r, d in DUTIES if r.search(prompt)]
        print("\n".join(out))
    except Exception as e:
        print(f"[charter] LAB RECORD BROKEN ({type(e).__name__}: {e}); fix it before other work.")
    return 0


def segments(cmd, cwd):
    for seg in re.split(r"[;&|\n()`]+", cmd):
        toks = [x.strip("'\"") for x in seg.strip().split()]
        while toks and (toks[0] in WRAP or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", toks[0]) or re.fullmatch(r"-\S+|\d+[smhd]?", toks[0])):
            toks = toks[1:]
        if toks[:1] == ["cd"] and len(toks) > 1:
            d = Path(toks[1]).expanduser()
            cwd = str(d if d.is_absolute() else Path(cwd) / d)
        yield toks, cwd


def deletes(toks):
    if not toks:
        return []
    if toks[0] in ("rm", "shred", "truncate", "unlink", "mv") or (toks[0] == "find" and ("-delete" in toks or "rm" in toks)):
        args = [x for x in toks[1:] if not x.startswith("-") and x not in ("{}", "\\;", ";", "+", "-exec", "rm")]
        return args[:-1] if toks[0] == "mv" else args
    return []


def script_paths(cmd):
    out = [m.group(2) for m in re.finditer(r"(?:^|[\s;&|(])(?:\S*/)?python[0-9.]*((?:\s+-[^\s]+)*)\s+((?:\S+/)?[\w./-]+\.py)", cmd)]
    out += [m.group(1).replace(".", "/") + ".py" for m in re.finditer(r"(?:^|[\s;&|(])(?:\S*/)?python[0-9.]*(?:\s+-[^\s]+)*\s+-m\s+([\w.]+)", cmd)]
    return out


def gated_script(p):
    if p.name == "lab.py":
        return False
    if p.stem in GATED_NAMES and p.parent.name == "scripts":
        return True
    try:
        return p.exists() and p.suffix == ".py" and bool(MARKERS.search(p.read_text(errors="ignore")))
    except Exception:
        return False


def shell_files(cmd, cwd):
    out = []
    for m in re.finditer(r"(?:^|[\s;&|(])(?:bash|sh|source|\.)\s+([\w./~-]+\.sh)|(?:^|[\s;&|(])(\./[\w./-]+\.sh)", cmd):
        f = Path((m.group(1) or m.group(2))).expanduser()
        p = f if f.is_absolute() else Path(cwd) / f
        if p.exists():
            out.append(p.read_text(errors="ignore"))
    return out


def protected_kinds(path, cwd):
    p = Path(path).expanduser()
    p = (p if p.is_absolute() else Path(cwd) / p).resolve()
    if p.name in SETTINGS_NAMES and ".claude" in p.parts:
        return ("rule", "override")
    for base in (ROOT, main_repo()):
        try:
            rel = str(p.relative_to(base))
        except ValueError:
            continue
        if rel in PROTECTED:
            return PROTECTED[rel]
        if rel in APPEND_ONLY:
            return ("override",)
    return None


def moved_or_removed(toks):
    if toks[:2] in (["git", "rm"], ["git", "mv"]):
        args = [x for x in toks[2:] if not x.startswith("-")]
        return args[:-1] if toks[1] == "mv" else args
    return deletes(toks)


def overridden_path(path):
    d = recent_owner(("override",))
    return bool(d) and path in d.get("quote", "")


def sent_texts(x, key=None):
    if isinstance(x, dict):
        return [s for k, v in x.items() for s in sent_texts(v, k)]
    if isinstance(x, list):
        return [s for v in x for s in sent_texts(v, key)]
    return [x] if key in SENT_FIELDS and isinstance(x, str) and x.strip() else []


def guard_bash(cmd, cwd, tool="Bash"):
    if tool == "mcp__terminal__run_in_terminal":
        return "Agents do not type into the owner's terminal: commands run there count as his. Run it with Bash."
    if re.fullmatch(r"\s*(\S*/)?python[0-9.]*\s+\S*scripts/lab\.py\b[^;&|`$()<>\n]*", cmd):
        return None
    if re.search(r"lab\.py['\"]?[\s,]+['\"]?decide\b", cmd):
        return "Run scripts/lab.py decide as a plain command of its own (python scripts/lab.py decide ...), not wrapped, chained or scripted."
    if re.search(r"\bLAB_(CARD|KIND|COMMIT|QUESTION|RUN)=", cmd):
        return "LAB_CARD and friends are set only by scripts/lab.py launch. After an owner override use scripts/lab.py launch <card> --override D###."
    for toks, d in segments(cmd, cwd):
        words = [x.replace("'", "").replace('"', "") for x in toks]
        i = next((k for k, x in enumerate(words) if not (Path(x).name in WRAP | {"bash", "sh", "zsh", "dash"} or x.startswith("-") or re.fullmatch(r"\d+[smhd]?|[A-Za-z_]\w*=.*", x))), len(words))
        prog, rest = (words[i], words[i + 1:]) if i < len(words) else ("", [])
        if (Path(prog).name == "claude" or "/ccd-cli/" in prog) and not (rest and set(rest) <= {"--version", "-v", "--help", "-h"}):
            return "Starting or resuming a Claude session from a shell sends agent text in as a user prompt, which could pass for the owner's words."
        if (words[:1] == ["tmux"] and {"send-keys", "send", "paste-buffer", "pasteb"} & set(words)) or (words[:1] == ["screen"] and "stuff" in words):
            return "Typing into another terminal or session would pass for the owner's own words."
        if toks[:2] == ["git", "stash"] and (len(toks) < 3 or toks[2] not in ("list", "show")):
            return "git stash is not allowed (another agent may be editing this tree). Commit to a branch instead. git stash list and show are fine."
        if (toks[:1] == ["pkill"] and any(re.fullmatch(r"-\w*f\w*", x) for x in toks[1:])) or toks[:1] == ["killall"]:
            return "Kill only processes you started, by PID or with scripts/lab.py stop. pkill -f and killall are not allowed."
        if toks[:2] == ["git", "clean"] and any(re.fullmatch(r"-[a-zA-Z]*[xX][a-zA-Z]*", x) for x in toks[2:]):
            return "git clean -x deletes ignored files, including runs/ evidence. Not allowed."
        for x in moved_or_removed(toks):
            kinds = protected_kinds(x, d)
            if kinds and not recent_owner(kinds):
                return f"Moving or deleting {x} needs the owner's decision logged with his quote: it holds the charter, the guard, the hooks or the record."
        risky = [x for x in deletes(toks) if not str(Path(d) / x).startswith("/tmp/") and (EVIDENCE.search(x) or EVIDENCE.search(str(Path(d) / x))) and not overridden_path(x)]
        if risky:
            return f"Deleting or moving evidence or learned state ({', '.join(risky[:3])}) needs the owner's override naming the paths (charter protocol 7). For a finished launch snapshot use scripts/lab.py stop."
        if toks[:2] == ["git", "commit"] and OVERCLAIM.search(" ".join(toks)) and not re.search(r"\bR\d{3}\b", cmd):
            return f"The commit message says '{OVERCLAIM.search(' '.join(toks)).group(0)}' without a result id (R###). Record the evidence with scripts/lab.py result first, or describe what changed."
        if toks and toks[0] not in READERS and PLACEMENT.search(" ".join(toks)) and not recent_owner(("override",)):
            return "Placement (the diag binary, WARP or SETPOS) is excluded by H4 and needs the owner's override."
    if INLINE.search(cmd) and re.search(r"rmtree|os\.remove|os\.unlink|\.unlink\(|os\.rmdir", cmd) and re.search(r"runs/|\.pt\b|stores?/", cmd):
        return "Inline python that deletes under runs/ or learned state is not allowed (charter protocol 7)."
    for f in APPEND_ONLY:
        if re.search(rf"(>|tee\s+(-a\s+)?|sed\s+-i[^;&|\n]*)\s*(?!/tmp/)\S*{re.escape(f)}", cmd):
            return f"{f} is written only by scripts/lab.py (result / decide), so ids and forecasts stay consistent."
    for f, kinds in PROTECTED.items():
        if re.search(rf"(>\s*|tee\s+(-a\s+)?|sed\s+-i[^;&|\n]*|mv\s+\S+\s+|cp\s+\S+\s+)(?!/tmp/)\S*{re.escape(f)}\b", cmd) and not recent_owner(kinds):
            return f"{f} changes only after the owner's decision is logged with his quote (scripts/lab.py decide --rule/--question/--override ... --who owner --quote ...)."
    if INLINE.search(cmd) and WRITES.search(cmd):
        for f in list(PROTECTED) + list(APPEND_ONLY):
            if re.search(rf"{re.escape(f)}\b", cmd) and (f in APPEND_ONLY or not recent_owner(PROTECTED[f])):
                return f"Inline python that writes {f} is not allowed: it changes only through scripts/lab.py or after the owner's logged decision."
    for t, c0 in [(cmd, cwd)] + [(s, cwd) for s in shell_files(cmd, cwd)]:
        for toks, d in segments(t, c0):
            if not toks or toks[0] in READERS:
                continue
            for rel in script_paths(" ".join(toks)):
                p = Path(rel).expanduser()
                p = p if p.is_absolute() else Path(d) / p
                if (gated_script(p) or (not p.exists() and MARKERS.search(t))) and not re.search(r"\s(-h|--help)\b", " ".join(toks)):
                    return f"{rel} plays the game or trains a network: start it with scripts/lab.py launch <card> (template lab/cards/TEMPLATE.md; an instrument card for checks and films)."
        if INLINE.search(t) and INLINE_RUN.search(t):
            return "Inline python that starts the game or trains a network must run from a script through scripts/lab.py launch <card>."
    return None


def guard_edit(path):
    p = Path(path).expanduser().resolve()
    if p.name in ("settings.json", "settings.local.json") and ".claude" in p.parts:
        return None if recent_owner(("rule", "override")) else f"{p} controls the hooks: it changes only after the owner's decision is logged with his quote."
    for base in (ROOT, main_repo()):
        try:
            rel = str(p.relative_to(base))
        except ValueError:
            continue
        if rel in APPEND_ONLY:
            return f"{rel} is written only by scripts/lab.py (result / decide)."
        if rel in PROTECTED and not recent_owner(PROTECTED[rel]):
            return f"{rel} changes only after the owner's decision is logged with his quote (scripts/lab.py decide ... --who owner --quote ...)."
    return None


def cmd_guard(a):
    tool = ""
    try:
        ev = json.loads(sys.stdin.read() or "{}")
        tool, ti = ev.get("tool_name", ""), ev.get("tool_input", {}) or {}
        cwd = ti.get("cwd") or ev.get("cwd") or os.getcwd()
        if tool in SENDS:
            for s in sent_texts(ti):
                append(STATE / "outbound.jsonl", {"t": now().isoformat(timespec="seconds"), "tool": tool, "text": s})
        why = guard_bash(ti.get("command", ""), cwd, tool) if tool in SHELL_TOOLS else guard_edit(ti.get("file_path") or ti.get("notebook_path") or "") if tool in EDIT_TOOLS else None
    except Exception as e:
        if tool in SENDS:
            print(f"Blocked by the charter guard (scripts/lab.py): this message could not be logged as agent text ({type(e).__name__}: {e}).", file=sys.stderr)
            return 2
        print(f"lab guard error (allowed): {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    if why:
        print(f"Blocked by the charter guard (scripts/lab.py): {why}", file=sys.stderr)
        return 2
    return 0


def cmd_charter(a):
    print(charter())
    return 0


def main():
    ap = argparse.ArgumentParser(prog="lab.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("status", "remind", "guard", "charter"):
        sub.add_parser(name)
    p = sub.add_parser("check")
    p.add_argument("card")
    p.add_argument("--override")
    p = sub.add_parser("launch")
    p.add_argument("card")
    p.add_argument("--override")
    p.add_argument("--dry", action="store_true")
    p = sub.add_parser("stop")
    p.add_argument("card")
    p = sub.add_parser("result")
    p.add_argument("card", nargs="?", default=None)
    p.add_argument("--class", dest="cls", required=True)
    p.add_argument("--claim", required=True)
    p.add_argument("--numbers", required=True)
    p.add_argument("--outcome", choices=("hit", "miss", "na"), default="na")
    p.add_argument("--exposure", type=float)
    p.add_argument("--source", required=True)
    p.add_argument("--author", default="agent")
    p = sub.add_parser("decide")
    p.add_argument("--ratify")
    p.add_argument("--override")
    p.add_argument("--rule")
    p.add_argument("--question")
    p.add_argument("--who", choices=("owner", "agent"), required=True)
    p.add_argument("--quote")
    p = sub.add_parser("prior")
    p.add_argument("terms", nargs="+")
    p.add_argument("-n", type=int, default=15)
    a = ap.parse_args()
    return {"status": cmd_status, "remind": cmd_remind, "guard": cmd_guard, "charter": cmd_charter, "check": cmd_check, "launch": cmd_launch, "stop": cmd_stop, "result": cmd_result, "decide": cmd_decide, "prior": cmd_prior}[a.cmd](a)


if __name__ == "__main__":
    try:
        rc = main()
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
        rc = e.code if isinstance(e.code, int) and e.code != 2 else 1
    sys.exit(rc or 0)
