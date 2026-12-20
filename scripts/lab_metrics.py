"""Recorded activity. Replay checks, trial integrity and gameplay gains are separate claims."""

import hashlib
import json
import math
import os
import re
import stat
from pathlib import Path

STAGES = ("screen", "omission", "frozen", "retention")
FILES = {"config.json", "meta.json", "starts.json", "costs.json", "load.json", "fleet.json", "verified.json"}
SKIP = ("sims", "telem", "source", "rehearsal", "fixture", "synthetic", "preflight", "backup", "lock_v")
DIR = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
BAD = (OSError, ValueError, RecursionError)


def _count(x):
    return type(x) is int and 0 <= x <= 10**9


def _raw(fd, name, limit=65536):
    with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd), "rb") as f:
        s = os.fstat(f.fileno())
        if not stat.S_ISREG(s.st_mode) or not 0 < s.st_size <= limit:
            raise ValueError
        return f.read(limit)


def _object(raw):
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError
    return data


def _walk(root):
    # Open every component relative to its parent. Neither a linked root nor a swapped child can escape.
    fd = os.open(".", DIR)
    try:
        for part in root.parts:
            child = os.open(part, DIR, dir_fd=fd)
            os.close(fd)
            fd = child
        yield from _descend(fd, Path())
    except OSError:
        return
    finally:
        os.close(fd)


def _descend(fd, rel):
    dirs, names = [], set()
    with os.scandir(fd) as entries:
        for entry in entries:
            if entry.is_file(follow_symlinks=False):
                names.add(entry.name)
            elif entry.is_dir(follow_symlinks=False) and not entry.name.lower().startswith(SKIP):
                dirs.append(entry.name)
    yield rel, names, fd
    if len(rel.parts) >= 5:
        return
    for name in sorted(dirs):
        try:
            child = os.open(name, DIR, dir_fd=fd)
            try:
                yield from _descend(child, rel / name)
            finally:
                os.close(child)
        except OSError:
            continue


def _stage(rel):
    for part in reversed(rel.parts):
        if part in STAGES:
            return part
        if part.startswith(("exam_ret", "exam_reearn", "retention_", "reearn_")):
            return "retention"
        if (
            part in ("real", "exam", "target")
            or part.startswith("exam_")
            or (part.startswith("exam") and part[4:].isdigit())
        ):
            return "frozen"
        if part == "practice" or part.startswith("practice_"):
            return "screen"
    return None


def _locked_plan(fd, names, warnings):
    if not {"blocks.json", "inputs.sha256"} <= names:
        return {}
    try:
        raw = _raw(fd, "blocks.json", 131072)
        digest = hashlib.sha256(raw).hexdigest()
        manifest = _raw(fd, "inputs.sha256")
        if manifest.lstrip().startswith(b"{"):
            entry = _object(manifest).get("blocks.json")
            matched = isinstance(entry, dict) and entry.get("sha256") == digest
        else:
            if b"blocks.json" not in manifest:
                return {}
            matched = any(
                line.startswith(digest + "  ") and Path(line[66:]).name == "blocks.json"
                for line in manifest.decode().splitlines()
            )
        if not matched:
            warnings.append("No matching input hash for blocks.json")
            return {}
        blocks = _object(raw).get("blocks")
    except BAD:
        warnings.append("Unreadable block assignment or input hashes")
        return {}
    plan = {}
    if isinstance(blocks, dict):
        for key, slots in blocks.items():
            if (
                not isinstance(slots, list)
                or not slots
                or not all(isinstance(s, dict) and s.get("stage") == key and _count(s.get("seed_id")) for s in slots)
            ):
                continue
            stage = _stage(Path(key)) or "screen"
            if all(str(s.get("phase", "")).startswith(("exam_ret", "exam_reearn")) for s in slots):
                stage = "retention"
            plan[Path(key)] = stage, len(slots)
    if isinstance(blocks, dict) and "spec.json" in names and manifest.lstrip().startswith(b"{"):
        # Dynamic practice batches reserve capacity before individual slots are chosen.
        try:
            spec = _raw(fd, "spec.json")
            entry = _object(manifest).get("spec.json")
            if isinstance(entry, dict) and entry.get("sha256") == hashlib.sha256(spec).hexdigest():
                study = _object(spec).get("study")
                batches = _object(raw).get("practice_stages")
                if isinstance(study, dict) and isinstance(batches, list):
                    size = study.get("practice_batch_size")
                    if _count(size) and size and study.get("practice_starts") == size * len(batches):
                        for name in batches:
                            if isinstance(name, str):
                                plan.setdefault(Path(name), ("screen", size))
        except BAD:
            warnings.append("Unreadable study plan")
    return plan


def _replayed(v, n, done):
    if not v or any(k.endswith("mismatches") and x != 0 for k, x in v.items()):
        return False
    if v.get("replay_exact") is False or v.get("ticks", done) != done or v.get("slots", v.get("starts", n)) != n:
        return False
    replay = v.get("replay", v)
    if not isinstance(replay, dict) or replay.get("mismatches", 0) != 0:
        return False
    if replay.get("replayed_pads", replay.get("replayed")) == n * done:
        return True
    if v.get("pads") == n * done and (v.get("replay_exact") is True or v.get("parity") is True):
        return True
    if v.get("replay_mismatches") != 0:
        return False
    return (v.get("ticks") == done and ("slots" in v or "starts" in v)) or (
        v.get("checked_sends") == v.get("checked_replies") == n * done and v.get("wire_mismatches") == 0
    )


def _record(data, n, ticks, legacy):
    if legacy:
        meta = data.get("meta.json", {})
        done = meta.get("ticks")
        rt = meta.get("rt")
        if _count(done) and isinstance(rt, dict) and rt.get("tick_hz") == 10 and rt.get("decisions") == n * done:
            return done
        return None
    cost = data.get("costs.json", {})
    done = cost.get("completed", cost.get("completed_ticks"))
    hours = cost.get("hours", cost.get("simulated_body_hours"))
    if not _count(done) or type(hours) not in (int, float) or not 0 <= hours <= 10**9:
        return None
    if not math.isclose(hours, n * done / 36000, abs_tol=1e-6):
        return None
    if not ("starts" in cost or "launched" in cost):
        return None
    for field, expected in (
        ("starts", n),
        ("launched", n),
        ("booted", n),
        ("completed_ticks", done),
        ("horizon_ticks", ticks),
        ("reply_ticks", done),
        ("reply_frames", n * done),
        ("completed_starts", n if done == ticks else 0),
        ("partial_starts", 0 if done == ticks else n),
    ):
        if field in cost and (not _count(cost[field]) or cost[field] != expected):
            return None
    return done


def _paired(cost, fleet, n, done, ticks):
    requested = cost.get("requested_ticks", done)
    if not _count(requested) or not done <= requested <= ticks:
        return False
    return (
        fleet.get("tick_hz") == 10
        and fleet.get("decisions") == n * requested
        and cost.get("requested_pads", n * requested) == n * requested
        and all(
            _count(cost[f]) and done <= cost[f] <= requested
            for f in ("submitted_ticks", "sent_ticks", "video_rows")
            if f in cost
        )
        and cost.get("sent_pads", n * done) == n * cost.get("sent_ticks", done)
    )


def _usage(record):
    n, ticks, hours = (record.get(k) for k in ("starts", "ticks", "body_hours"))
    if not (_count(n) and n and _count(ticks) and ticks):
        return None
    if type(hours) in (float, int) and 0 < hours <= 10**9 and math.isclose(hours, n * ticks / 36000):
        return n, ticks
    return None


def _spend(fd, warnings):
    ledger = {}
    try:
        for line in _raw(fd, "spend.jsonl").splitlines():
            entry = _object(line)
            key = entry.get("stage")
            if not isinstance(key, str) or not key.startswith(("phase", "exam_")):
                continue
            usage = _usage(entry)
            if key in ledger or not usage or entry.get("realtime") is not key.startswith("exam_"):
                warnings.append("Duplicate or inconsistent spend entry")
                ledger[key] = None
            else:
                ledger[key] = usage
    except BAD:
        warnings.append("Incomplete or unreadable spend.jsonl")
    return ledger


def _practice_key(rel):
    if len(rel.parts) != 2:
        return None
    phase, name = rel.parts
    if phase == "phase1" and re.fullmatch(r"explore_b\d+", name):
        return "phase1a_" + name
    if phase == "phase1" and re.fullmatch(r"counterfactual_rank\d+", name):
        return "phase1b_cf_" + name.removeprefix("counterfactual_")
    if phase == "phase2" and re.fullmatch(r"topup|val_\w+|r\d+_(pert|branch)_c\d+", name):
        return "phase2_" + name
    return None


def _native(summary, seeds, ticks):
    records = summary.get("rows")
    return (
        summary.get("qualified") is True
        and summary.get("starts") == len(seeds)
        and summary.get("ticks") == ticks
        and summary.get("late_decisions") == summary.get("held_intervals") == 0
        and isinstance(records, list)
        and len(records) == len(seeds)
        and all(
            isinstance(r, dict)
            and r.get("slot") == i
            and r.get("seed") == seeds[i]
            and r.get("native_verified") is True
            for i, r in enumerate(records)
        )
    )


def read_metrics(evidence: Path) -> dict:
    rows = {
        k: dict(planned=None, launched=None, completed=None, verified=None, body_hours=None, sources=[]) for k in STAGES
    }
    warnings, sources = [], []
    ticks_by_stage = {}
    offline = None
    calls = answers = 0
    planned = {}
    ledger = {}
    spending = False
    for rel, names, fd in _walk(evidence):
        data = {}
        for name in sorted(FILES.intersection(names)):
            try:
                data[name] = _object(_raw(fd, name))
            except BAD:
                warnings.append(f"Unreadable {rel / name}")
        if not rel.parts:
            spending = "spend.jsonl" in names
            if spending:
                ledger = _spend(fd, warnings)
                sources.append("spend.jsonl")
            v = data.get("verified.json", {})
            if all(
                _count(v.get(k)) and v[k] == 0 for k in ("starts", "simulated_body_hours", "paced_body_hours")
            ) and _count(v.get("archived")):
                offline = v["archived"]
                sources.append("verified.json")
            else:
                planned = _locked_plan(fd, names, warnings)
        if rel == Path("score") and "results.json" in names:
            try:
                clauses = _object(_raw(fd, "results.json")).get("clauses")
                if isinstance(clauses, dict) and clauses.get("integrity_clean") is False:
                    warnings.append(
                        "Trial integrity failed in score/results.json. Replay checks only establish activity."
                    )
                    sources.append("score/results.json")
            except BAD:
                pass

        if data.get("load.json", {}).get("model") or "vlm_logs" in rel.parts:
            for name in sorted(names):
                if not name.endswith((".request.json", ".answer.json")):
                    continue
                try:
                    record = _object(_raw(fd, name))
                except BAD:
                    warnings.append(f"Unreadable {rel / name}")
                    continue
                if not data.get("load.json", {}).get("model") and not (
                    record.get("call_name") == name.rsplit(".", 2)[0]
                    and record.get("model")
                    and (name.endswith(".answer.json") or (record.get("snapshot") and record.get("device")))
                ):
                    continue
                calls += name.endswith(".request.json")
                answers += name.endswith(".answer.json")
                sources.append(str(rel / name))

        key = _practice_key(rel)
        if key and "run.json" in names:
            try:
                run = _object(_raw(fd, "run.json"))
            except BAD:
                run = {}
            usage = _usage(run)
            if not usage or run.get("streaming_start") is not True or "actions.npz" not in names:
                warnings.append(f"Unconfirmed practice activity in {rel}")
                continue
            n, done = usage
            row = rows["screen"]
            row["launched"] = (row["launched"] or 0) + n
            ticks_by_stage["screen"] = ticks_by_stage.get("screen", 0) + n * done
            sources.append(str(rel / "run.json"))
            row["sources"].append(str(rel / "run.json"))
            if ledger.pop(key, None) == usage:
                row["completed"] = (row["completed"] or 0) + n
            else:
                warnings.append(
                    f"{rel} recorded {n} starts at {done} ticks without matching spend. Completion unknown."
                )
            continue
        if not rel.parts or not names.intersection(("starts.json", "config.json", "costs.json", "meta.json")):
            continue
        if len(rel.parts) > 1 and (rel.parts[0] not in (*STAGES, "real", "exam", "practice") and rel.name != "batch"):
            continue
        start = "starts.json" if "starts.json" in names else "config.json"
        cfg, cost, fleet = data.get(start, {}), data.get("costs.json", {}), data.get("fleet.json", {})
        legacy = cfg.get("rt") is True and cfg.get("frozen") is True
        end = "meta.json" if legacy else "costs.json"
        stage = planned[rel][0] if rel in planned else _stage(rel)
        if (
            not stage
            and len(rel.parts) == 1
            and (
                start == "starts.json"
                and rel.name in ("reference", "first", "second", "additional")
                or cfg.get("paced") is False
                and cfg.get("stage") == rel.name
                or rel.name in ("A", "B", "C")
                and fleet
            )
        ):
            stage = "screen"
        if not stage:
            continue
        seeds = cfg.get("sim_seeds", cfg.get("seeds"))
        n = cfg.get("envs") if legacy else len(seeds) if isinstance(seeds, list) else None
        ticks = cfg.get("ticks")
        if not (_count(n) and n and _count(ticks) and ticks):
            warnings.append(f"Missing assignment details in {rel}")
            continue
        row = rows[stage]
        if rel in planned and planned[rel][1] != n:
            warnings.append(f"Assignment size changed in {rel}")
            continue
        planned.pop(rel, None)
        row["planned"] = (row["planned"] or 0) + n
        row["sources"].append(str(rel / start))
        done = _record(data, n, ticks, legacy)
        paired = not legacy and (stage in ("frozen", "retention") or "live_history" in cfg or bool(fleet))
        if paired and done is not None and not _paired(cost, fleet, n, done, ticks):
            done = None
        if any(obj.get("stage", rel.name) != rel.name for obj in (cfg, cost)):
            done = None
        if "paced" in cfg and cfg["paced"] is not cost.get("paced", cfg["paced"]):
            done = None
        if done is None or done > ticks or (not done and not (cost.get("launch") or cost.get("booted"))):
            warnings.append(f"Awaiting consistent counts for {rel}")
            continue
        evidence_files = [str(rel / end)]
        if paired:
            evidence_files.append(str(rel / "fleet.json"))
            if fleet.get("late_decisions") or fleet.get("held_intervals"):
                warnings.append(f"Late or held intervals in {rel}")
            if spending and rel.parent == Path("exam") and ledger.pop("exam_" + rel.name, None) != (n, done):
                warnings.append(f"Missing or inconsistent spend in {rel}")
            if "verify_summary.json" in names and isinstance(seeds, list) and len(seeds) == n:
                try:
                    summary = _object(_raw(fd, "verify_summary.json"))
                except BAD:
                    summary = {}
                if done == ticks and _native(summary, seeds, ticks):
                    row["native_verified"] = row.get("native_verified", 0) + n
                    evidence_files.append(str(rel / "verify_summary.json"))
                else:
                    warnings.append(f"Native delivery not confirmed in {rel}")
        row["launched"] = (row["launched"] or 0) + n
        row["completed"] = (row["completed"] or 0) + (n if done == ticks else 0)
        ticks_by_stage[stage] = ticks_by_stage.get(stage, 0) + n * done
        if done < ticks:
            warnings.append(f"Incomplete run in {rel}")
        elif _replayed(data.get("verified.json"), n, done) and data["verified.json"].get("stage", rel.name) == rel.name:
            row["verified"] = (row["verified"] or 0) + n
            evidence_files.append(str(rel / "verified.json"))
        elif "verified.json" in data:
            warnings.append(f"Replay not confirmed in {rel}")
        row["sources"].extend(evidence_files)
        sources.extend([str(rel / start), *evidence_files])
    if ledger:
        warnings.append(f"{len(ledger)} spend entries lack matching run records and are excluded from totals.")
    for stage, n in planned.values():
        row = rows[stage]
        row["planned"] = (row["planned"] or 0) + n
        if "blocks.json" not in row["sources"]:
            row["sources"].extend(["blocks.json", "inputs.sha256"])
    for stage, ticks in ticks_by_stage.items():
        rows[stage]["body_hours"] = ticks / 36000
    return dict(
        **rows,
        archive_only=offline if not ticks_by_stage else None,
        body_hours=sum(ticks_by_stage.values()) / 36000 if ticks_by_stage else 0 if offline is not None else None,
        local_calls=calls or None,
        local_answers=answers or None,
        sources=sources,
        warnings=warnings,
    )
