"""Read small practice receipts for the dashboard. Full image and wire checks belong to the auditor."""

import hashlib
import json
import os
import re
import stat
from pathlib import Path


def _require(ok):
    if not ok:
        raise ValueError("invalid evidence")


def _size(path):
    meta = path.lstat()
    _require(stat.S_ISREG(meta.st_mode) and meta.st_nlink == 1 and path.resolve() == path)
    return meta.st_size


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _record(path):
    _require(0 < _size(path) <= 512 * 1024)
    raw = path.read_bytes()
    record = json.loads(raw)
    _require(isinstance(record, dict))
    return record, _digest(raw)


def _written(path):
    return 0 < _size(path) <= 512 * 1024 and bool(path.read_bytes().strip())


def _batch(path):
    run, digest = _record(path / "run.json")
    v, receipt = _record(path / "verification.json")
    n, t = run["starts"], run["ticks"]
    _require(all(type(x) is int and x > 0 for x in (n, t, run["horizon"])) and t == run["horizon"])
    _require(run["record_inputs"] is True and run["streaming_start"] is True and "initial_save" not in run)
    _require(v["verified"] is True and v["streaming_start"] is True and v["sha256"]["run.json"] == digest)
    _require(run["body_hours"] == v["body_hours"] == n * t / 36000)
    for key, expected in (
        ("starts", n),
        ("ticks", t),
        ("policy_pads", n * t),
        ("wire_sends", n * (t + 1)),
        ("wire_replies", n * (t + 1)),
    ):
        _require(type(v[key]) is int and v[key] == expected)
    for key in ("inputs_sha256", "rgb_sha256"):
        _require(
            isinstance(v[key], list) and len(v[key]) == n and all(re.fullmatch("[0-9a-f]{64}", item) for item in v[key])
        )
    for name in ("wire.npz", "actions.npz"):
        _require(re.fullmatch("[0-9a-f]{64}", v["sha256"][name]))
    for name in ("wire.npz", "actions.npz", "rgb.npy", "inputs.npy"):
        _require(_size(path / name) > 0)
    if "campaign_batch" in run:
        _require(
            run["campaign_batch"] == str(path)
            and isinstance(run["final_save_sha256"], list)
            and len(run["final_save_sha256"]) == n
        )
        for i, sha in enumerate(run["final_save_sha256"]):
            battery = path / "sims" / f"sim{i}" / "sm64_save_file.bin"
            if sha is not None:
                _require(_size(battery) == 512 and _digest(battery.read_bytes()) == sha)
            else:
                _require(not battery.exists() and not battery.is_symlink())
    else:
        _require("final_save_sha256" not in run and run["blank"] is True)
    if run["blank"] is True:
        _require("parent" not in run and "initial_save_sha256" not in run)
    else:
        _require(
            run["blank"] is False
            and isinstance(run["parent"], dict)
            and run["parent"]["sha256"] == run["initial_save_sha256"]
        )
    return run, receipt


def _linked(batch, records):
    seen = set()
    while True:
        if batch in seen or batch not in records:
            return False
        seen.add(batch)
        run, _ = records[batch]
        if run["blank"]:
            return True
        link = run["parent"]
        parent = link.get("batch")
        if not isinstance(parent, str) or parent not in records:
            return False
        prev, receipt = records[parent]
        saves = prev.get("final_save_sha256", [])
        i = link.get("slot")
        if type(i) is not int or not 0 <= i < len(saves) or not saves[i]:
            return False
        if link.get("receipt_sha256") != receipt or link["sha256"] != saves[i]:
            return False
        batch = parent


def _audit_receipt(audit):
    usage, _ = _record(audit / "experiment.usage.json")
    _require(usage["provider"] == "google" and usage["model"] == "gemini-4-neon-xhigh")
    _require(all(type(usage["tools"][k]) is int and usage["tools"][k] > 0 for k in ("image", "read_file", "command")))
    _require(_written(audit / "experiment.md") and _written(audit / "evidence/findings.md"))


def _rejection(base, number, audit, records, candidates):
    """A negative review resolves exactly one claim, never a star count across rounds."""
    decision, _ = _record(audit / "evidence/rejection.json")
    origin = decision["sourceRound"]
    _require(decision["decision"] == "rejected" and type(origin) is int and 0 < origin <= number)
    field = base / f"round-{origin:04d}" / "field/evidence"
    name = decision["sourceBatch"]
    _require(isinstance(name, str) and not Path(name).is_absolute() and ".." not in Path(name).parts)
    source = str(field / name)
    run, receipt = records[source]
    _require(run.get("campaign_batch") == source and receipt == decision["verificationSha256"])
    status, digest = _record(field / "status.json")
    _require(status["candidateStars"] == candidates[origin] > 0 and digest == decision["statusSha256"])
    _require(status.get("sourceBatch", name) == name)
    _require(_digest((field / "candidate.md").read_bytes()) == decision["candidateSha256"])
    _require(_digest((audit / "evidence/findings.md").read_bytes()) == decision["findingsSha256"])
    return origin


def _review(base, number, audit, records, candidates):
    status, digest = _record(audit / "evidence/status.json")
    origin, stars = status["sourceRound"], status["reviewedStars"]
    _require(type(origin) is int and 0 < origin <= number)
    _require(type(stars) is int and 0 < stars <= candidates[origin] and type(status["completed"]) is bool)
    field = base / f"round-{origin:04d}" / "field/evidence"

    def locate(key):
        name = status[key]
        _require(isinstance(name, str) and not Path(name).is_absolute() and ".." not in Path(name).parts)
        return str((base if re.match(r"round-\d+/field/evidence/", name) else field) / name)

    source, reboot = locate("sourceBatch"), locate("rebootBatch")
    _require(Path(source).is_relative_to(field) and source in records)
    _require(origin <= int(Path(reboot).relative_to(base).parts[0][6:]) <= number)
    _require(records[reboot][0]["parent"]["batch"] == source)
    return origin, stars, status["completed"], digest


def counts(base: Path):
    base = base.absolute()
    result = dict(
        starts=0,
        ticks=0,
        hours=0.0,
        batches=0,
        candidateStars=None,
        pendingStars=None,
        verifiedStars=0,
        finished=False,
        issues=[],
    )
    issues = result["issues"]
    if not base.is_dir() or base.resolve() != base:
        return result
    errors = (OSError, RuntimeError, ValueError, TypeError, KeyError, OverflowError)
    rounds = sorted(
        (int(p.name[6:]), p)
        for p in base.glob("round-*")
        if re.fullmatch(r"round-\d{4,}", p.name) and not p.is_symlink()
    )
    records = {}
    candidates = {}
    for number, folder in rounds:
        field = folder / "field/evidence"
        if not field.is_dir() or field.resolve() != field:
            continue
        for root, dirs, files in os.walk(field):
            dirs[:] = [d for d in dirs if d != "sims" and not (Path(root) / d).is_symlink()]
            if "run.json" in files:
                try:
                    records[root] = _batch(Path(root))
                except errors:
                    issues.append(f"Round {number} has a partial or invalid practice receipt")
        if (field / "status.json").exists():
            try:
                value = _record(field / "status.json")[0]["candidateStars"]
                _require(type(value) is int and 0 <= value <= 120 and _written(field / "candidate.md"))
                candidates[number] = value
            except errors:
                issues.append(f"Round {number} has an incomplete candidate report")
    linked = {key: value for key, value in records.items() if _linked(key, records)}
    if len(linked) != len(records):
        issues.append("Unverified save lineage excluded")
    records = linked
    for run, _ in records.values():
        result["batches"] += 1
        result["starts"] += run["starts"]
        result["ticks"] += run["starts"] * run["ticks"]
    result["hours"] = result["ticks"] / 36000
    pending, reviewed, rejected = {}, set(), set()
    for number, folder in rounds:
        if number in candidates and any(Path(p).is_relative_to(folder) for p in records):
            result["candidateStars"] = candidates[number]
            pending[number] = candidates[number]
        audit = folder / "audit"
        positive = (audit / "evidence/status.json").exists()
        negative = (audit / "evidence/rejection.json").exists()
        if not positive and not negative:
            continue
        try:
            _require(positive != negative)
            _audit_receipt(audit)
            if negative:
                origin = _rejection(base, number, audit, records, candidates)
                _require(origin not in reviewed)
                rejected.add(origin)
                continue
            origin, stars, complete, digest = _review(base, number, audit, records, candidates)
            _require(origin not in rejected)
            if stars < result["verifiedStars"]:
                issues.append(f"Round {number} reports a lower reviewed star count")
                continue
            reviewed.add(origin)
            result["verifiedStars"] = stars
            result["finished"] = False
            if complete and (base / "approval.json").exists():
                approval, _ = _record(base / "approval.json")
                result["finished"] = (
                    approval["completed"] is True
                    and type(approval["round"]) is int
                    and approval["round"] == number
                    and approval["auditSha256"] == digest
                )
        except errors:
            issues.append(f"Round {number} lacks a verified audit handoff")
    result["pendingStars"] = max(
        (n for origin, n in pending.items() if origin not in rejected and n > result["verifiedStars"]), default=None
    )
    result["finished"] = result["finished"] and not issues and result["pendingStars"] is None
    return result
