"""Read-only view of the local research supervisor and its public evidence."""

import hashlib
import json
import mimetypes
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time
from collections import deque
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from lab_metrics import read_metrics

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "runs/lab/autonomy"
WORK = Path.home() / ".codex/worktrees/research-loop/agent"
WEB = ROOT / "scripts/dashboard"
PORT = 8765
ID = re.compile(r"cycle-\d{8}-\d{6}")
ROLES = ("google", "claude", "experiment", "audit", "director")
MEDIA = {".jpg", ".jpeg", ".png", ".webp", ".mp4", ".webm"}
LOCK = threading.Lock()


def read(path, size=60000):
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            return ""
        with path.open("rb") as f:
            return f.read(size).decode("utf8", "replace").strip()
    except OSError:
        return ""


def data(path):
    try:
        obj = json.loads(read(path))
        return obj if isinstance(obj, dict) else {}
    except ValueError:
        return {}


def stamp(path):
    try:
        return path.stat().st_mtime
    except OSError:
        return 0


def external(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=-3, timeout=4).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def public(text):
    text = re.sub(r"/home/[^/\s]+/\.codex/worktrees/[^/\s]+/agent/", "", text)
    text = re.sub(r"(?i)(bearer\s+|(?:token|secret|password|api[_-]?key)\s*[=:]\s*)\S+", r"\1[redacted]", text)
    text = re.sub(r"\b(?:sk-|ghp_|github_pat_|AIza)[A-Za-z0-9_-]{18,}", "[redacted]", text)
    return text.replace(str(WORK) + "/", "").replace(str(ROOT) + "/", "")


class Feed:
    """Index new public messages, ignoring tool arguments, outputs and all reasoning."""

    def __init__(self):
        self.offset = 0
        self.inode = None
        self.messages = deque(maxlen=60)
        self.images = set()
        self.pending = set()
        self.completed = set()

    def poll(self, path):
        if not path.is_file() or path.is_symlink():
            return
        with path.open("rb") as f:
            stat = os.fstat(f.fileno())
            if self.inode != stat.st_ino or stat.st_size < self.offset:
                self.__init__()
                self.inode = stat.st_ino
            f.seek(self.offset)
            while True:
                line = f.readline(65536)
                if not line:
                    break
                if not line.endswith(b"\n"):
                    while len(line) == 65536 and not line.endswith(b"\n"):
                        line = f.readline(65536)
                    if not line.endswith(b"\n"):
                        break
                    self.offset = f.tell()
                    continue
                self.offset = f.tell()
                if b"item." not in line:
                    continue
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                it = e.get("item", {})
                done = e.get("type") == "item.completed"
                if it.get("type") == "agent_message" and done and it.get("phase") == "commentary":
                    self.messages.append(public(it["text"][:1600]))
                if it.get("type") == "mcp_tool_call" and it.get("server") == "lab":
                    if it.get("tool") == "image":
                        self.images.add(it["id"])
                    elif it.get("tool") == "command":
                        if done:
                            self.pending.discard(it["id"])
                            self.completed.add(it["id"])
                        else:
                            self.pending.add(it["id"])


@lru_cache(maxsize=24)
def feed(path):
    return Feed()


def progress(folder, state, running):
    events = {}
    for line in read(folder / "events.jsonl", 16000).splitlines():
        try:
            item = json.loads(line)
            events[item["role"]] = item
        except (KeyError, ValueError, TypeError):
            continue
    roles = {}
    current = state.get("stage")
    roster = state.get("roster")
    for name in ROLES if roster is None else roster:
        if name not in ROLES:
            continue
        peer = name in ROLES[:2]
        trace = folder / f"{name}.jsonl"
        log = feed(trace)
        log.poll(trace)
        path = folder / (name + (".txt" if peer else ".md"))
        output = public(read(path, 20000))
        event = events.get(name, {})
        phase = event.get("status", "queued")
        note = state.get("peers", {}).get(name, "")
        if event.get("status") == "failed":
            phase = "failed"
        elif note.startswith("skipped"):
            phase = "skipped"
        elif output:
            phase = "completed"
        elif running and (name == current or (peer and current == "peer review" and not event)):
            phase = "running"
        if phase == "queued" and current == "hold" and name == state.get("failed_at"):
            phase = "interrupted"
        if phase == "running" and not running:
            phase = "interrupted"
        roles[name] = dict(
            status=phase,
            note=note,
            output=output,
            updates=list(log.messages),
            last=max(stamp(trace), stamp(path), event.get("at", 0)),
            commands=len(log.pending) if phase == "running" else 0,
            completed_commands=len(log.completed),
            images=len(log.images),
            usage=data(folder / f"{name}.usage.json").get("output_tokens"),
        )
        if roster is not None:
            for key in ("title", "model"):
                roles[name][key] = public(str(roster[name][key]))[:160]
    return roles


def lead_reviews(folder):
    notes = []
    for p in [folder / "prelock.md", *folder.glob("review-[0-9][0-9].md")]:
        body = public(read(p, 8000))
        if body:
            notes.append(dict(name=p.name, body=body, time=stamp(p)))
    return sorted(notes, key=lambda x: (x["time"], x["name"]))


def service():
    params = ["ActiveState", "SubState", "Result", "NextElapseUSecMonotonic", "MainPID", "LastTriggerUSec"]
    raw = external(
        [
            "systemctl",
            "--user",
            "show",
            "agent-research.service",
            "agent-research.timer",
            "--property=" + ",".join(params),
        ]
    )
    parts = [dict(x.split("=", 1) for x in p.splitlines() if "=" in x) for p in raw.split("\n\n")]
    srv, timer = parts[0], parts[-1] if len(parts) > 1 else {}
    schedule = external(["systemctl", "--user", "list-timers", "agent-research.timer", "--output=json"])
    try:
        next_at = json.loads(schedule)[0]["next"] / 1e6
    except (TypeError, ValueError, IndexError, KeyError):
        next_at = None
    return dict(
        next_check=next_at,
        active=srv.get("SubState", "unknown"),
        timer=timer.get("SubState", "unknown"),
        result=srv.get("Result", "unknown"),
        pid=srv.get("MainPID"),
        trigger=timer.get("LastTriggerUSec"),
    )


@lru_cache(maxsize=1)
def topology():
    cores = {}
    for path in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/topology")):
        package = read(path / "physical_package_id")
        core = read(path / "core_id")
        cpu = int(path.parent.name[3:])
        key = (int(package), int(core)) if package and core else (0, cpu)
        cores.setdefault(key, []).append(cpu)
    return [sorted(cores[key]) for key in sorted(cores)]


def utilization(before, after, threads):
    busy, total = 0, 0
    for cpu in threads:
        if cpu not in before or cpu not in after:
            continue
        duration = after[cpu][0] - before[cpu][0]
        idle = after[cpu][1] - before[cpu][1]
        if duration > 0:
            total += duration
            busy += max(0, min(duration, duration - idle))
    return round(100 * busy / total, 4) if total else None


def service_cpu():
    group = Path("/sys/fs/cgroup/user.slice") / f"user-{os.getuid()}.slice" / f"user@{os.getuid()}.service"
    if (LAB / "briefing/teams").is_file():
        records = sorted(group.glob("app.slice/agent-family-*.service/cpu.stat"))
        records.extend(sorted(group.glob("app.slice/agent-stars-*.service/cpu.stat")))
    else:
        records = [group / "runs.slice/agent-research.service/cpu.stat"]
    if not records:
        return None
    try:
        members = tuple(path.stat().st_ino for path in records)
        micros = sum(
            int(dict(line.split() for line in path.read_text().splitlines())["usage_usec"]) for path in records
        )
        return (members, micros / 1e6)
    except (OSError, ValueError, KeyError):
        return None


class Host:
    def __init__(self):
        self.lock = threading.Lock()
        self.last = 0
        self.previous = {}
        self.previous_service = None
        self.result = {}

    def sample(self):
        with self.lock:
            current = time.monotonic()
            if current - self.last < 0.8 and self.result:
                return self.result
            counter = {}
            with open("/proc/stat") as f:
                for line in f:
                    if not line.startswith("cpu"):
                        break
                    name, *fields = line.split()
                    if name != "cpu":
                        times = list(map(int, fields[:8]))
                        counter[int(name[3:])] = (sum(times), times[3] + times[4])
            ram = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    key, amount, *_ = line.split()
                    if key in {"MemTotal:", "MemAvailable:"}:
                        ram[key] = int(amount) * 1024
            groups = [ids for ids in topology() if any(i in counter for i in ids)]
            service = service_cpu()
            active = None
            if service and self.previous_service and service[0] == self.previous_service[0]:
                delta = service[1] - self.previous_service[1]
                if delta >= 0:
                    active = round(delta / (current - self.last), 4)
            self.previous_service = service
            self.result = dict(
                cpu_seconds=round(service[1], 3) if service else None,
                research_cpus=active,
                sampled=time.time(),
                total=ram["MemTotal:"],
                available=ram["MemAvailable:"],
                cpu=utilization(self.previous, counter, counter),
                threads=len(counter),
                cores=[dict(ids=ids, load=utilization(self.previous, counter, ids)) for ids in groups],
            )
            self.previous = counter
            self.last = current
            return self.result


HOST = Host()


@lru_cache(maxsize=1)
def devices(period):
    lines = external(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,nounits,noheader",
        ]
    )
    results = []
    for line in lines.splitlines():
        try:
            i, name, used, total, load = line.split(", ")
            results.append(
                dict(
                    index=int(i),
                    name=name.removeprefix("NVIDIA ").removesuffix(" Blackwell"),
                    used=int(used),
                    total=int(total),
                    load=int(load),
                )
            )
        except ValueError:
            continue
    return results


def gallery(evidence):
    items = []
    if not evidence.is_dir() or evidence.is_symlink():
        return items
    for parent, dirs, files in os.walk(evidence, followlinks=False):
        dirs[:] = [d for d in dirs if d not in {"sims", "__pycache__", ".git"}]
        for f in files:
            p = Path(parent) / f
            if p.suffix.lower() not in MEDIA:
                continue
            try:
                st = p.lstat()
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or not st.st_size:
                continue
            rel = p.relative_to(evidence).as_posix()
            if not re.fullmatch(r"[a-zA-Z0-9_. /+-]+", rel):
                continue
            ident = hashlib.sha256(f"{rel}-{st.st_mtime_ns}".encode()).hexdigest()[:20]
            items.append(
                dict(name=rel, id=ident, time=st.st_mtime, size=st.st_size, video=p.suffix.lower() in {".mp4", ".webm"})
            )
    return sorted(items, key=lambda m: -m["time"])[:500]


def briefing():
    root = LAB / "briefing"
    return [] if root.is_symlink() else gallery(root / "evidence")


def paired_outcomes(base):
    """Expose only aggregate counts from the independently reviewed practice comparison."""
    source = base / "incident/study3-clip/shared-trigger.json"
    if source.resolve() != source:
        return None
    try:
        pooled = data(source)["pooled"]
        assigned, paired, seeds = (pooled[k] for k in ("pairs_assigned", "triggered_pairs", "distinct_seeds"))
        if not all(type(n) is int and 0 < n <= assigned for n in (assigned, paired, seeds)):
            return None
        rows = []
        for ticks in ("300", "600"):
            for arm in ("strong_single", "learned_recovery"):
                record = pooled[ticks][arm]
                gains, retained = record["coin_gain"], record["coin_gain_without_loss"]
                if type(gains) is not int or type(retained) is not int or not 0 <= retained <= gains <= paired:
                    return None
                rows.append(dict(seconds=int(ticks) // 10, arm=arm, gains=gains, retained=retained))
        return dict(assigned=assigned, paired=paired, seeds=seeds, rows=rows)
    except (KeyError, TypeError):
        return None


def reviewed_summary(base, source, entry):
    if not isinstance(entry, dict) or not isinstance(entry.get("summary"), str):
        return ""
    try:
        if (
            not source.is_relative_to(base)
            or source.resolve() != source
            or not source.is_file()
            or source.stat().st_size > 1000000
        ):
            return ""
        if hashlib.sha256(source.read_bytes()).hexdigest() == entry.get("sha256"):
            return public(entry["summary"][:340])
    except (OSError, RuntimeError):
        pass
    return ""


@lru_cache(maxsize=1)
def research_teams(period):
    import lab_shift as shift
    import star_campaign

    marker = LAB / "briefing/teams"
    if not marker.is_file() or marker.is_symlink() or marker.parent.is_symlink() or shift.BASE.resolve() != shift.BASE:
        return None
    teams = shift.roster()
    teams.sort(key=lambda r: (r["status"] != "running", -r["last"]))
    summaries = data(marker.parent / "summaries.json")
    for team in teams:
        name = team["name"]
        if team["status"] == "finished" and name in summaries:
            team["summary"] = reviewed_summary(shift.BASE, shift.BASE / name / "evidence/findings.md", summaries[name])
    reviews = []
    for i in range(7):
        folder = shift.BASE / (f"check{i}" if i else "kickoff")
        if folder.is_symlink():
            continue
        note = public(read(folder / "review.md", 2500))
        if note:
            routes = data(folder / "routes.json")
            for request, delivery in zip(routes.get("requested", []), routes.get("deliveries", []), strict=False):
                via = ", ".join(request["read"]) or "independent first judgment"
                note += public(
                    f"\n\n### {delivery['recipient']} · {delivery['status']}\n\n{request['question']}\n\n"
                    f"{request['test']}\n\nInitial context · {via}"
                )
            reviews.append(
                dict(
                    number=i,
                    body=note,
                    summary=reviewed_summary(shift.BASE, folder / "review.md", summaries.get(folder.name)),
                    model=data(folder / "lead.usage.json").get("model", ""),
                    time=stamp(folder / "review.md"),
                )
            )
    next_at = next((t for t in shift.SLOTS if t > time.time()), None)
    if (
        external(["systemctl", "--user", "is-active", "agent-family-review.timer"]) != "active"
        or (shift.BASE / "STOP").exists()
    ):
        next_at = None
    checking = external(["systemctl", "--user", "is-active", "agent-family-review.service"]) in ("active", "activating")
    return dict(
        teams=teams,
        reviews=reviews,
        next=next_at,
        checking=checking,
        total=len(shift.SLOTS),
        comparison=paired_outcomes(shift.BASE),
        campaign=star_campaign.snapshot() if LAB == star_campaign.cycle.LAB else None,
    )


def practice_status():
    """Read only counts from the explicitly selected independent training run."""
    board = LAB / "briefing"
    if board.is_symlink():
        return None
    meta = data(board / "study.json")
    path = str(meta.get("run", ""))
    unit = str(meta.get("unit", ""))
    if not (re.fullmatch(r"situated/[0-9]{8}/[a-z0-9-]+", path) and re.fullmatch(r"sm64-[a-z0-9-]+\.service", unit)):
        return None
    root = LAB.parent / path
    if root.resolve() != root or not root.is_dir():
        return None
    active = external(["systemctl", "--user", "is-active", unit]) == "active"
    stop = data(root / "stop.json")
    starts = ticks = verified = gains = rounds = calls = nominations = 0
    last = stamp(root / "initial.json")
    for folder in root.glob("episode[0-9][0-9][0-9]"):
        if folder.is_symlink():
            continue
        evidence = data(folder / "evidence.json")
        audit = data(folder / "verification.json")
        run = data(folder / "run.json")
        n, t = run.get("starts"), run.get("ticks")
        if type(n) is int and type(t) is int and min(n, t) >= 0:
            starts += n
            ticks += n * t
            if audit.get("verified") is True and audit.get("policy_pads") == n * t:
                verified += n
        if isinstance(evidence.get("gains"), list):
            gains += len(evidence["gains"])
        last = max(last, stamp(folder / "run.json"), stamp(folder / "evidence.json"))
    for folder in root.glob("round[0-9][0-9]"):
        review = folder / "review"
        if folder.is_symlink() or review.is_symlink():
            continue
        rounds += bool(data(folder / "result.json"))
        calls += bool(data(review / "attempt.json"))
        choices = data(review / "hypotheses.json").get("candidates")
        if isinstance(choices, list):
            nominations += len(choices)
        last = max(last, stamp(folder / "result.json"), stamp(review / "attempt.json"))
    status = "Training" if active else "Stopped"
    if stop.get("reason") == "candidate":
        status = "Candidate under review"
    elif stop:
        status = "Run ended"
    elif active and calls > rounds:
        status = "Reviewing play and updating weights"
    return dict(
        status=status,
        starts=starts,
        ticks=ticks,
        verified=verified,
        rounds=rounds,
        calls=calls,
        nominations=nominations,
        candidates=gains,
        last=max(last, stamp(root / "stop.json")),
    )


def protocol_status(path):
    lock = read(path.parent / "protocol.sha256", 4096).split()
    if path.is_symlink() or not path.is_file():
        return "missing"
    if not lock or not re.fullmatch("[a-f0-9]{64}", lock[0]) or path.stat().st_size > 1_000_000:
        return "unverified"
    return "matched" if hashlib.sha256(path.read_bytes()).hexdigest() == lock[0] else "changed"


def index():
    result = []
    for d in sorted(LAB.glob("cycle-*"), reverse=True):
        if not ID.fullmatch(d.name) or d.is_symlink():
            continue
        s = data(d / "state.json")
        if s.get("start"):
            keys = ("start", "stage", "assignment", "audit", "gain", "funding", "commit", "updated")
            if s.get("stage") == "hold":
                s["updated"] = max(s.get("updated", s["start"]), stamp(d / "events.jsonl"))
            result.append(dict(id=d.name, **{k: s.get(k) for k in keys}))
    return result


def original(state):
    rev = state.get("base", "")
    if re.fullmatch("[0-9a-f]{40}", rev):
        return base_assignment(rev)
    return ""


@lru_cache(maxsize=80)
def base_assignment(rev):
    text = external(["git", "-C", str(WORK), "show", rev + ":RESEARCH.md"])
    return text.partition("## Current assignment\n")[2].split("\n## ")[0].strip()[:14000]


@lru_cache(maxsize=80)
def decision_id(rev):
    if not re.fullmatch("[0-9a-f]{40}", rev):
        return ""
    result = external(["git", "-C", str(WORK), "show", rev + ":lab/decisions.jsonl"])
    try:
        return json.loads(result.splitlines()[-1])["id"]
    except (ValueError, KeyError, IndexError):
        return ""


def judge_counts(evidence):
    path = evidence / "screen/blind/scores.json"
    if path.resolve() != path:
        return None
    try:
        rows = json.loads(read(path, 256000))
        if (
            not isinstance(rows, list)
            or not rows
            or not all(isinstance(r, dict) and "arrived" in r and "success" in r for r in rows)
        ):
            return None
        return dict(
            n=len(rows),
            arrived=sum(r["arrived"] == "yes" for r in rows),
            positive=sum(r["success"] is True for r in rows),
        )
    except (ValueError, OSError):
        return None


@lru_cache(maxsize=80)
def result_at(rev):
    if not rev or not re.fullmatch("[0-9a-f]{40}", rev):
        return {}
    items = external(["git", "-C", str(WORK), "show", rev + ":lab/results.jsonl"]).splitlines()
    try:
        record = json.loads(items[-1])
        return {"id": record["id"], "summary": public(str(record.get("result", record.get("claim", "")))[:5000])}
    except (IndexError, KeyError, ValueError):
        return {}


def snapshot(which=None):
    cycles = index()
    for c in cycles[:30]:
        entry = result_at(c.get("commit"))
        if entry:
            c["outcome"] = entry["id"] + " · " + entry["summary"][:240]
    common = dict(
        history=cycles,
        now=time.time(),
        free=round(shutil.disk_usage(ROOT).free / 1e9),
        gpus=devices(int(time.time() // 24)),
    )
    if which is None and (research := research_teams(int(time.time() // 15))):
        return common | dict(
            id="research",
            current=True,
            research=research,
            independent=public(read(LAB / "briefing/independent.md", 7000)),
            briefing=briefing(),
            media=[],
            program=public(read(LAB / "program.md", 8000)),
            program_time=stamp(LAB / "program.md"),
            practice=practice_status(),
        )
    live = data(LAB / "status.json")
    system = service()
    system["paused"] = (LAB / "PAUSE").exists()
    system["reason"] = live.get("reason", "")
    common["service"] = system
    if not cycles:
        return common
    selected = which or cycles[0]["id"]
    if selected not in {t["id"] for t in cycles}:
        raise KeyError
    folder = LAB / selected
    current = which is None
    state = data(folder / "state.json")
    active = current and system["active"] == "running" and state.get("stage") not in {"complete", "hold"}
    evidence = folder / "evidence"
    if evidence.is_symlink():
        raise KeyError
    roles = progress(folder, state, active)
    notes = lead_reviews(folder)
    if state["stage"] == "hold":
        state["updated"] = max(state.get("updated", state["start"]), stamp(folder / "events.jsonl"))
    protocol = protocol_status(evidence / "protocol.md")
    report = evidence / "report.md"
    metrics = read_metrics(evidence)
    warnings = list(metrics.get("warnings", []))
    if (metrics["body_hours"] or 0) > 12.800001:
        warnings.append("Recorded trial time exceeds the 12.8 body-hour ceiling.")
    if state["stage"] == "complete" and not state.get("commit"):
        warnings.append("The cycle has no recorded commit.")
    if state.get("audit_fallback"):
        reason = public(str(state["audit_fallback"]))[:320]
        warnings.append(f"Astra took over the independent audit. {reason}")
    if state.get("audit") and not roles.get("audit", {}).get("output"):
        warnings.append("No independent review document found.")
    if state.get("stage") in ("audit", "director", "validation", "complete") and protocol == "missing":
        warnings.append("Missing protocol at review.")
    if current and system["result"] not in ("success", "unknown"):
        warnings.append("Supervisor service reports " + system["result"] + ".")
    if current and system["active"] == "running" and state.get("stage") != "complete":
        question = original(state)[:250]
        if question and question != state.get("assignment"):
            warnings.append("The assignment differs from the base revision. Check the decision lineage.")
    last = max([x["last"] for x in roles.values()] + [stamp(report), state["updated"]])
    if protocol == "changed":
        warnings.append("Protocol differs from its recorded hash. Check the lock before interpreting results.")
    if state.get("stage") == "hold":
        warnings.append("Supervisor hold. " + public(str(state.get("error", "Review the director's decision.")))[:320])
    if current and not active and state["stage"] not in {"complete", "hold"}:
        warnings.append("The service is not running and this cycle has no final decision.")
    if active and time.time() - last > 900:
        warnings.append("No new activity in 15 minutes. Check for a long-running comparison or a stalled worker.")
    if active and state["stage"] in {"audit", "director", "validation"} and not read(report):
        warnings.append("Review started without a readable experiment report.")
    if active and state["stage"] == "experiment" and time.time() - state["updated"] > 900 and protocol == "missing":
        warnings.append("Experiment active for more than 15 minutes without a visible protocol.")
    if current and (system["timer"] not in ("waiting", "running") or system["paused"]):
        warnings.append("New automatic starts are paused or the timer is unavailable.")
    if state.get("audit") in ("HOLD", "INCONCLUSIVE"):
        warnings.append("Independent review returned " + state["audit"] + ". Do not count this as a demonstrated gain.")
    brief = original(state) or state.get("assignment", "")
    return common | dict(
        id=selected,
        decision=decision_id(state.get("base", "")),
        current=current,
        active=active,
        stage=state["stage"],
        start=state["start"],
        updated=state.get("updated"),
        last=last,
        roles=roles,
        lead_reviews=notes,
        program=public(read(LAB / "program.md", 8000)) if current else "",
        program_time=stamp(LAB / "program.md") if current else 0,
        briefing=briefing() if current else [],
        practice=practice_status() if current else None,
        research=None,
        protocol=protocol,
        brief=public(brief),
        audit=state.get("audit"),
        gain=state.get("gain"),
        funding=state.get("funding"),
        commit=state.get("commit"),
        base=state.get("base"),
        gemini=state.get("google", {}),
        allowance=state.get("after_audit", state.get("after_experiment", state.get("allowance", {}))),
        plan=public(read(evidence / "protocol.md")),
        report=public(read(report)),
        supplemental=public(read(folder / "postlock.md")),
        report_time=stamp(report),
        metrics=metrics,
        judge=judge_counts(evidence),
        finding=result_at(state.get("commit")),
        next_brief=public(base_assignment(state["commit"]))
        if state["stage"] == "complete" and re.fullmatch("[0-9a-f]{40}", state.get("commit") or "")
        else "",
        alerts=warnings,
        media=gallery(evidence),
    )


def media_file(folder, item):
    root = os.open(folder, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        *dirs, file = Path(item["name"]).parts
        for name in dirs:
            new = os.open(name, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY, dir_fd=root)
            os.close(root)
            root = new
        fd = os.open(file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=root)
    finally:
        os.close(root)
    f = os.fdopen(fd, "rb")
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size != item["size"]:
        f.close()
        raise OSError
    return f


@lru_cache(maxsize=1)
def tailnet(period):
    result = external(["tailscale", "status", "--json"])
    if not result:
        return None, set()
    meta = json.loads(result)
    me = meta["Self"]
    ip = next((s for s in me.get("TailscaleIPs", []) if "." in s), None)
    peers = {
        ip
        for p in meta.get("Peer", {}).values()
        if p.get("UserID") == me.get("UserID") and me.get("UserID") and not p.get("Tags")
        for ip in p.get("TailscaleIPs", [])
    }
    return ip, peers


class LocalHTTP(ThreadingHTTPServer):
    def server_bind(self):
        host = self.server_address[0]
        if host != "127.0.0.1":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, b"tailscale0\0")
        super().server_bind()

    def verify_request(self, request, client_address):
        request.settimeout(12)
        if self.server_address[0] == "127.0.0.1":
            return client_address[0] == "127.0.0.1"
        try:
            return client_address[0] in tailnet(int(time.time() // 60))[1]
        except (ValueError, TypeError, KeyError):
            return False


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def headers_for(self, mime, length, partial=None):
        self.send_response(206 if partial else 200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(length))
        self.send_header(
            "Cache-Control", "private, max-age=300" if mime.startswith(("image/", "video/")) else "private, no-store"
        )
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'none'",
        )
        self.send_header("Accept-Ranges", "bytes" if partial or mime.startswith("video/") else "none")
        if partial:
            self.send_header("Content-Range", partial)
        self.end_headers()

    def media(self, name, ident):
        folder = LAB / name
        if folder.is_symlink() or (folder / "evidence").is_symlink():
            raise KeyError
        evidence = folder / "evidence"
        match = next((x for x in gallery(evidence) if x["id"] == ident), None)
        if not match:
            raise KeyError
        size = match["size"]
        with media_file(evidence, match) as f:
            length = size
            partial = None
            region = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
            if region:
                start = int(region[1])
                end = min(int(region[2]) if region[2] else size - 1, size - 1)
                if start > end:
                    return self.send_error(416)
                f.seek(start)
                length = end - start + 1
                partial = f"bytes {start}-{end}/{size}"
            self.headers_for(mimetypes.guess_type(match["name"])[0], length, partial)
            if self.command == "HEAD":
                return
            while length:
                buf = f.read(min(128 * 1024, length))
                if not buf:
                    break
                self.wfile.write(buf)
                length -= len(buf)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        base, port = self.server.server_address
        hosts = [f"{base}:{port}"]
        if base == "127.0.0.1":
            hosts.append(f"localhost:{port}")
        if (
            self.headers.get("Host") not in hosts
            or self.headers.get("Sec-Fetch-Site") in {"cross-site", "same-site"}
            and self.headers.get("Sec-Fetch-Mode") != "navigate"
        ):
            return self.send_error(403)
        try:
            path = urlsplit(self.path).path
            if path in {"/", "/style.css", "/app.js"}:
                p = WEB / ("index.html" if path == "/" else path[1:])
                body = p.read_bytes()
                mime = mimetypes.guess_type(p.name)[0] + "; charset=utf-8"
            elif path == "/host":
                body = json.dumps(HOST.sample()).encode()
                mime = "application/json"
            elif path == "/api" or path.startswith("/api/"):
                with LOCK:
                    body = json.dumps(snapshot(path[5:] or None), allow_nan=False).encode()
                mime = "application/json"
            elif m := re.fullmatch(r"/media/(cycle-[0-9]{8}-[0-9]{6})/([0-9a-f]{20})", path):
                return self.media(*m.groups())
            elif m := re.fullmatch(r"/briefing/([0-9a-f]{20})", path):
                return self.media("briefing", m[1])
            else:
                return self.send_error(404)
            self.headers_for(mime, len(body))
            if self.command != "HEAD":
                self.wfile.write(body)
        except (ConnectionError, TimeoutError):
            return
        except (OSError, ValueError, KeyError):
            self.send_error(404)


if __name__ == "__main__":
    HOST.sample()
    loopback = LocalHTTP(("127.0.0.1", PORT), Handler)
    if "--tailnet" in sys.argv:
        ip, peers = tailnet(int(time.time() // 60))
        if not ip:
            sys.exit("Waiting for Tailscale")
        owner = LocalHTTP((ip, PORT), Handler)
        threading.Thread(target=owner.serve_forever, daemon=True).start()
    loopback.serve_forever()
