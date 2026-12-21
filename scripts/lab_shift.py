"""Archive readers for the completed six-hour travel study."""

import hashlib
import json
from pathlib import Path

import lab_cycle as cycle
import lab_dashboard as dash

ROOT = cycle.ROOT
BASE = ROOT / "runs/lab/situated/20261220/travel"
ARCHIVE = cycle.LAB / "supervision/20261220-team/brain"
SEATS = ("joint", "rival", "peer", "study", "effect")
UNITS = {
    "field": "Continuous play",
    "motor": "Rival motor",
    "belief": "Useful state",
    "crosscheck": "Counterfactual audit",
    "perception": "Visual error detection",
    "strategy": "Choosing experiments",
    "joint4": "Recovery with matched controls",
    "rival4": "Causal recovery audit",
    "peer4": "Learning after arrival",
    "study4": "Transfer across situations",
    "effect4": "Does a change last after returning?",
    "rival5": "Independent outcome audit",
    "study5": "Reproduce the feedback signal",
    "peer5": "Test the next decision",
    "effect5": "Verify recovery on video",
}
TOGETHER = ["field", "motor", "belief", "crosscheck", "perception", "strategy"]
CONSULTANTS = {
    "acquisition": ("peer4", "claude-fable-5-2", "Fable 5.2"),
    "methods": ("rival4", "claude-opus-5-5", "Opus 5.5"),
    "transfer": ("study4", "claude-opus-5-5", "Opus 5.5"),
}
REVIEW_COUNT = 6
EFFECT5_SEAL = "c98f0c05b0f12d979aba4485a16ab57c416a5ea6dab16863fd2857b453420b3b"


def source(name):
    if name in ("perception", "strategy"):
        return ARCHIVE / name, f"agent-neon-{name}-20261220.service"
    return BASE / name, f"agent-family-{name}-20261220.service"


def reviewed_stop():
    """One explicitly reviewed interruption. No other failed service can inherit this exception."""
    seal = BASE / "incident/seal.sha256"
    try:
        if cycle.digest_file(seal) != "077b112eefd4f94f593a00f9571b532ff4f22e53faf7c70c40edefa7738e9235":
            return False
        if (
            cycle.digest_file(BASE / "incident/decision.md")
            != "619679db1e5e21767117b3f5a5926a8f7a074431b58f72540fa7e78682753d15"
        ):
            return False
        for line in seal.read_text().splitlines():
            digest, path = line.split("  ", 1)
            if cycle.digest_file(BASE / path) != digest:
                return False
        return True
    except (RuntimeError, OSError, ValueError):
        return False


def effect5_closeout():
    """The interrupted audit can be archived, but never used as a completed handoff."""
    folder = BASE / "effect5"
    seal = BASE / "incident/effect5-review/hashes.json"
    brief = "incident/effect5-review/brief.md"
    try:
        for name in ("experiment.md", "experiment.usage.json", "evidence/findings.md", "evidence/request.md"):
            try:
                (folder / name).lstat()
            except FileNotFoundError:
                continue
            return ""
        if seal.resolve() != seal or not seal.is_file():
            return ""
        raw = seal.read_bytes()
        if hashlib.sha256(raw).hexdigest() != EFFECT5_SEAL:
            return ""
        hashes = json.loads(raw)
        for path, digest in hashes.items():
            if cycle.digest_file(BASE / path) != digest:
                return ""
        content = (BASE / brief).read_bytes()
        return content.decode().strip() if hashlib.sha256(content).hexdigest() == hashes[brief] else ""
    except (KeyError, RuntimeError, OSError, ValueError):
        return ""


def locked(evidence):
    if evidence.is_symlink():
        return True
    patterns = ("*lock*.json", "*lock*.sha256", "lock_sha256.txt", "protocol.sha256")
    return any(
        next(folder.glob(pattern), None) is not None
        for folder in (evidence, *(p for p in evidence.glob("*") if p.is_dir() and not p.is_symlink()))
        for pattern in patterns
    )


def practice_ledger(evidence):
    if evidence.is_symlink():
        return None
    path = evidence / "ledger.json"
    ledger = dash.data(path)
    runs = ledger.get("runs")
    if not isinstance(runs, list) or not runs:
        return None
    keys = ("starts", "ticks", "all_start_sustained_6th_stars")
    if not all(isinstance(r, dict) and all(type(r.get(k)) is int and r[k] >= 0 for k in keys) for r in runs):
        return None
    starts, ticks, gains = (sum(r[k] for r in runs) for k in keys)
    if starts != ledger.get("total_starts") or ticks != ledger.get("total_ticks") or gains > starts:
        return None
    return dict(
        starts=starts, ticks=ticks, hours=ticks / 36000, candidates=gains, batches=len(runs), time=dash.stamp(path)
    )


def brief(name):
    folder, unit = source(name)
    if not folder.is_dir() or folder.is_symlink():
        return None
    stream = folder / "experiment.jsonl"
    public = dash.Feed()
    public.poll(stream)
    done = name != "effect5" and bool(
        dash.read(folder / "experiment.md") and dash.data(folder / "experiment.usage.json")
    )
    activity = dash.external(["systemctl", "--user", "show", "--property=ActiveState", "--value", unit])
    live = activity == "active"
    evidence = folder / "evidence"
    current = name.endswith(("4", "5")) and name[:-1] in SEATS
    finding = dash.read(evidence / "findings.md", 60000 if current else 2500) if not evidence.is_symlink() else ""
    if not finding and done:
        finding = dash.read(folder / "experiment.md", 2300)
    messages = list(public.messages)
    closed = name == "field" and not done and not live and reviewed_stop()
    if closed:
        finding = dash.read(BASE / "incident/closeout.md", 1500)
    if name == "effect5" and activity in {"inactive", "failed"}:
        finding = effect5_closeout()
        closed = bool(finding)
    request = dash.read(evidence / "request.md", 8000 if current else 700) if not evidence.is_symlink() else ""
    prediction = ""
    if not evidence.is_symlink() and current and not name.startswith("joint"):
        prediction = (
            dash.read(evidence / "prediction.md", 16000)
            or dash.read(evidence / "independent_prediction.md", 16000)
            or dash.read(evidence / "design.md", 16000)
        )
    if not done and not live and not closed:
        finding = "Worker stopped without a verified handoff. Establish why before any dependent work."
    if closed or (not done and not live):
        messages = []
    ledger = practice_ledger(evidence) if name == "joint4" else None
    play = ""
    if ledger:
        play = (
            f"Practice · {ledger['starts']} starts · {ledger['hours']:.2f} body-hours · "
            f"{ledger['candidates']} possible sixth stars"
        )
    return dict(
        name=name,
        title=UNITS.get(
            name, ("Joint experiment " if name.startswith("joint") else "Investigation " + name[:-1] + " ") + name[-1]
        ),
        status="reviewed stop" if closed else "finished" if done else "running" if live else "check needed",
        commands=len(public.completed),
        images=len(public.images),
        last=max(
            dash.stamp(stream),
            dash.stamp(folder / "experiment.md"),
            dash.stamp(evidence / "ledger.json") if play else 0,
        ),
        play=play,
        ledger=ledger,
        update=messages[-1] if messages else "",
        finding=dash.public(finding),
        prediction=dash.public(prediction),
        unit=unit,
        request=dash.public(request),
        locked=locked(evidence),
    )


def roster():
    names = TOGETHER + [f"{r}{i}" for i in range(1, 6) for r in SEATS]
    rows = [r for name in names if (r := brief(name))]
    for row in rows:
        row["consultation"] = consultation(row["name"])
    return rows


def consultation(recipient):
    """Bind a report to its assigned team. Never display requests, logs or unverified responses."""
    board = BASE / "council"
    if board.is_symlink():
        return None
    for kind, (target, model, label) in CONSULTANTS.items():
        if recipient != target or not (board / f"{kind}.request").is_file():
            continue
        receipt = dash.data(board / f"{kind}.usage.json")
        body = dash.public(dash.read(board / f"{kind}.md", 18000))
        if (
            body
            and receipt.get("model") == model
            and receipt.get("subscription") in ("max", "ultra")
            and receipt.get("status") == "allowed"
            and receipt.get("isUsingOverage") is False
        ):
            status = "review ready"
            if any(f"/council/{kind}.md" in dash.read(note) for note in (BASE / target).glob("review-[0-9][0-9].md")):
                status = "review posted"
            return dict(model=label, status=status, body=body)
        unit = f"agent-claude-{kind}-20261220.service"
        alive = dash.external(["systemctl", "--user", "is-active", unit]) == "active"
        return dict(model=label, status="queued or running" if alive else "check needed", body="")


def reclaim_copies(free_bytes, live):
    """Only temporary duplicates of our three already archived video arrays are eligible."""
    if free_bytes >= 100 * 10**9:
        return []

    def version(path):
        s = path.stat()
        return (s.st_size, s.st_dev, s.st_ino, s.st_mtime_ns, s.st_ctime_ns, s.st_nlink)

    removed = []
    for i, name in enumerate(("feedback-egfmvr", "feedback-YgiT0o", "feedback-zqkGqq")):
        rel = Path(f"batch{i}/batch/frames.npy.zst")
        original = live / rel
        copy = live / "temporary-originals" / name / rel
        if any(f.resolve() != f or not f.is_file() or f.stat().st_nlink != 1 for f in (copy, original)):
            continue
        before = [version(f) for f in (copy, original)]
        if before[0][0] == 0 or before[0][0] != before[1][0]:
            continue
        digest = cycle.digest_file(original)
        if digest == cycle.digest_file(copy) and before == [version(f) for f in (copy, original)]:
            copy.unlink()
            removed.append(dict(copy=str(copy), kept=str(original), sha256=digest, bytes=before[0][0]))
    return removed
