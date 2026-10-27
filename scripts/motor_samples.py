import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from couch.agent.body import dec_dtype
from scripts.motor_sense import exact_frames, view


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-body", type=int, default=48)
    p.add_argument("--seed", type=int, default=641031)
    p.add_argument("--exclude", type=Path, action="append", default=[])
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((a.run / "store/meta.json").read_text())
    n, factors = meta["n"], meta["factors"]
    if meta["stride"] != 1:
        raise ValueError("motor samples require every observation")
    source = a.run / "body/decisions.bin"
    decisions = np.memmap(source, dec_dtype(len(factors)), "r")
    steps = {r["id"]: r for r in map(json.loads, (a.run / "body/steps.jsonl").read_text().splitlines())}
    ticks = view(a.run / "store", "tick", np.int64, (), n)
    pads = view(a.run / "store", "pad", np.int8, (len(factors),), n)
    flags = view(a.run / "store", "flag", np.uint8, (), n)
    exclude = set()
    for path in a.exclude:
        rows = json.loads(path.read_text())
        if isinstance(rows, dict):
            rows = rows["selected"]
        exclude.update((r["body"], r["t"]) for r in rows)
    pool = [int(i) for i in np.flatnonzero(decisions["xp"] & (decisions["body"] < 4))
            if 2 <= decisions[i]["t"] < min(len(ticks), len(pads), len(flags)) - 10 and
            (int(decisions[i]["body"]), int(decisions[i]["t"])) not in exclude]
    horizons = [0, 3, 10]
    requested = {(int(decisions[i]["body"]), int(decisions[i]["t"]) + h) for i in pool for h in horizons}
    images = exact_frames(a.run, requested)
    pool = [i for i in pool if all((int(decisions[i]["body"]), int(decisions[i]["t"]) + h) in images and
                                  images[int(decisions[i]["body"]), int(decisions[i]["t"]) + h].size == (320, 240) for h in horizons)]
    rng, ids = np.random.default_rng(a.seed), []
    for b in range(4):
        available = [i for i in pool if decisions[i]["body"] == b]
        if len(available) < a.per_body:
            raise ValueError(f"body {b} has only {len(available)} exact clips")
        ids.extend(rng.choice(available, a.per_body, replace=False).tolist())
    rows = decisions[ids].copy()
    t, b = rows["t"].astype(np.int64), rows["body"].astype(np.int64)
    at = t[:, None] + np.arange(11)
    if not np.array_equal(ticks[at, b[:, None]], at):
        raise ValueError("observation/action tick mismatch")
    actual = np.asarray(pads[at[:, :10], b[:, None]]).copy()
    matched = (actual[:, 1:] == rows["futs"][np.arange(len(rows)), rows["pick"], :9]).all((1, 2))
    np.savez_compressed(a.out / "sensor.npz", row=np.asarray(ids), t=t, body=b, step=rows["step"],
                        target=np.array([steps.get(int(s), {}).get("target", "") for s in rows["step"]]),
                        horizons=horizons, h0=rows["h0"], planned=rows["futs"], submitted=rows["exe"],
                        actual=actual, flags=np.asarray(flags[at, b[:, None]]), matched=matched, prop=rows["prop"], pick=rows["pick"])
    report = {"run": str(a.run), "selected": [], "count": len(rows), "seed": a.seed, "factors": factors, "horizons": horizons,
              "by_body": {str(bb): int((b == bb).sum()) for bb in np.unique(b)}, "matched_first9": int(matched.sum()),
              "source_decisions_sha256": hashlib.file_digest(source.open("rb"), "sha256").hexdigest(),
              "duration": "Source is paced lock-step: each executed store pad governs3 native game frames,0.1 simulation seconds. Actual first pad is the staged pad represented in h0; selected prefixes start at t+1.",
              "exclusion_clips": len(exclude), "selection": "randomized own decisions, balanced by body; exact full-image availability only; no outcome/telemetry selection"}
    (a.out / "sensor.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
