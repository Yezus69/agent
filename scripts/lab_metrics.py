"""Read recorded activity only. An assignment or a preallocated video is not a launch."""

import json
import math
import os
import stat
from pathlib import Path

STAGES = ("screen", "omission", "frozen", "retention")
FILES = {"config.json", "meta.json", "starts.json", "costs.json", "load.json"}


def _count(x):
    return type(x) is int and 0 <= x <= 10**9


def _read(fd, name):
    with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd), "rb") as f:
        s = os.fstat(f.fileno())
        if not stat.S_ISREG(s.st_mode) or not 0 < s.st_size <= 65536:
            raise ValueError
        data = json.loads(f.read(65536))
        if not isinstance(data, dict):
            raise ValueError
        return data


def _walk(root):
    if any(p.is_symlink() for p in (root, *root.parents)):
        return
    try:
        yield from os.fwalk(root, follow_symlinks=False)
    except OSError:
        return


def read_metrics(evidence: Path) -> dict:
    rows = {k: dict(planned=None, launched=None, completed=None, body_hours=None, sources=[]) for k in STAGES}
    warnings, sources = [], []
    offline = None
    calls = answers = 0
    for base, dirs, names, fd in _walk(evidence):
        rel = Path(base).relative_to(evidence)
        dirs[:] = sorted(d for d in dirs if d not in ("sims", "telem") and len(rel.parts) < 5)
        stage = next((k for k in reversed(STAGES) if k in rel.parts), None)
        if not stage and {"real", "exam"}.intersection(rel.parts):
            stage = "frozen"
        data = {}
        for name in sorted(FILES.intersection(names)):
            try:
                data[name] = _read(fd, name)
            except (OSError, ValueError, RecursionError):
                warnings.append(f"Unreadable {rel / name}")

        if not rel.parts and "verified.json" in names:
            try:
                v = _read(fd, "verified.json")
                if all(
                    _count(v.get(k)) and v[k] == 0 for k in ("starts", "simulated_body_hours", "paced_body_hours")
                ) and _count(v.get("archived")):
                    offline = v["archived"]
                    sources.append("verified.json")
            except (OSError, ValueError, RecursionError):
                warnings.append("Unreadable verified.json")

        if data.get("load.json", {}).get("model"):
            for name in sorted(names):
                if not name.endswith((".request.json", ".answer.json")):
                    continue
                try:
                    s = os.stat(name, dir_fd=fd, follow_symlinks=False)
                except OSError:
                    continue
                if s.st_size and stat.S_ISREG(s.st_mode):
                    calls += name.endswith(".request.json")
                    answers += name.endswith(".answer.json")
                    sources.append(str(rel / name))
        if stage is None:
            continue
        row = rows[stage]
        if stage in ("frozen", "retention"):
            start, end = "config.json", "meta.json"
            cfg, meta = data.get(start, {}), data.get(end, {})
            if cfg.get("rt") is not True or cfg.get("frozen") is not True:
                continue
            n, ticks = cfg.get("envs"), cfg.get("ticks")
            rt = meta.get("rt")
            if not isinstance(rt, dict):
                rt = {}
            done = meta.get("ticks")
            valid = _count(n) and _count(done) and rt.get("tick_hz") == 10 and rt.get("decisions") == n * done
        else:
            start, end = "starts.json", "costs.json"
            cfg, cost = data.get(start, {}), data.get(end, {})
            seeds = cfg.get("sim_seeds", cfg.get("seeds"))
            n = len(seeds) if isinstance(seeds, list) else None
            ticks, done = cfg.get("ticks"), cost.get("completed", cost.get("completed_ticks"))
            starts = cost.get("starts", cost.get("launched"))
            hours = cost.get("hours", cost.get("simulated_body_hours"))
            valid = (
                _count(starts)
                and starts == n
                and _count(done)
                and type(hours) in (int, float)
                and 0 <= hours <= 10**9
                and math.isclose(hours, n * done / 36000, abs_tol=1e-6)
            )

        if not (_count(n) and n and _count(ticks) and ticks):
            if start in names or end in names:
                warnings.append(f"Missing assignment details in {rel}")
            continue
        row["planned"] = (row["planned"] or 0) + n
        row["sources"].append(str(rel / start))
        if not valid or done > ticks or not done:
            warnings.append(f"Awaiting verified counts for {rel}")
            continue
        row["sources"].append(str(rel / end))
        sources.extend((str(rel / start), str(rel / end)))
        row["launched"] = (row["launched"] or 0) + n
        row["completed"] = (row["completed"] or 0) + (n if done == ticks else 0)
        row["body_hours"] = (row["body_hours"] or 0) + n * done / 36000
        if done < ticks:
            warnings.append(f"Incomplete run in {rel}")
    hours = [s["body_hours"] for s in rows.values() if s["body_hours"] is not None]
    return dict(
        **rows,
        archive_only=offline if not hours else None,
        body_hours=sum(hours) if hours else 0 if offline is not None else None,
        local_calls=calls or None,
        local_answers=answers or None,
        sources=sources,
        warnings=warnings,
    )
