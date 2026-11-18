import argparse
import json
from pathlib import Path

import numpy as np

import summit


def intervals(mask):
    change = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(change[::2], change[1::2])


def increments(depth, restart):
    reward = np.zeros_like(depth, dtype=np.int32)
    ticks, bodies = depth.shape
    for b in range(bodies):
        bounds = np.r_[0, np.flatnonzero(restart[1:, b]) + 1, ticks]
        for start, end in zip(bounds, bounds[1:]):
            d = depth[start:end, b]
            known = np.flatnonzero(d >= 0)
            if len(known):
                record = np.maximum.accumulate(np.maximum(d, 0))
                reward[start:end, b] = np.diff(record, prepend=0)
                reward[start + known[0], b] = 0
    return reward


def wall_visits(level, pos, reward, valid, life, actor, cutoff):
    result = []
    for b in range(level.shape[1]):
        for i, j in summit.visits(level[:, b]):
            if j - i < 20:
                continue
            xyz = pos[i:j, b]
            x, y, z = xyz.T
            wall = (x > -3900) & (x < -600) & (y < 900) & (z < -2600) & valid[i:j, b]
            for s, e in intervals(wall):
                cuts = np.r_[s, np.flatnonzero(np.diff(life[i + s : i + e, b])) + s + 1, e]
                for a, c in zip(cuts, cuts[1:]):
                    if c - a < 10:
                        continue
                    pay = reward[i + a : i + c, b]
                    far = np.flatnonzero(z[a:c] <= -3600)
                    cross = int(far[0]) if len(far) else -1
                    result.append(
                        dict(
                            actor=actor,
                            body=b,
                            tick=int(i + a),
                            window=int(i + a >= cutoff),
                            bodies=level.shape[1],
                            length=len(pay),
                            cross=cross,
                            pay=int(pay.sum()),
                            before=int(pay[:cross].sum()) if cross >= 0 else int(pay.sum()),
                            on=int(pay[cross]) if cross >= 0 else 0,
                            after=int(pay[cross + 1 :].sum()) if cross >= 0 else 0,
                            prefixes={str(n): int(pay[:n].sum()) for n in (10, 30, 60) if n <= len(pay)},
                        )
                    )
    return result


def describe(rows):
    def group(rs):
        r = np.array([a["pay"] for a in rs])
        ticks = sum(a["length"] for a in rs)
        return dict(
            visits=len(rs),
            ticks=ticks,
            hops=int(r.sum()),
            zero=int((r == 0).sum()),
            per_visit=float(r.mean()) if len(r) else None,
            per_minute=float(r.sum() * 600 / ticks) if ticks else None,
            median_ticks=float(np.median([a["length"] for a in rs])) if rs else None,
            before_cross=sum(a["before"] for a in rs),
            on_cross=sum(a["on"] for a in rs),
            after_cross=sum(a["after"] for a in rs),
        )

    def both(rs):
        return {
            k: group([a for a in rs if (a["cross"] >= 0) == passed])
            for k, passed in [("pass", True), ("return", False)]
        }

    out = {"all": both(rows), "approach": both([a for a in rows if a["cross"] != 0])}
    for n in (10, 30, 60):
        for key, start in [("approach", 1), ("uncrossed_at_10", 10)]:
            rs = [
                a | {"pay": a["prefixes"][str(n)], "length": n}
                for a in rows
                if a["length"] >= n and (a["cross"] < 0 or a["cross"] >= start)
            ]
            out[f"{key}_first{n}"] = {
                k: {x: v for x, v in g.items() if x not in ("before_cross", "on_cross", "after_cross")}
                for k, g in both(rs).items()
            }
    ids = sorted(set(a["actor"] for a in rows))
    if ids:
        rng = np.random.default_rng(20261118)
        boot = np.zeros((2000, 2, 3), np.float64)
        for actor in ids:
            actor_rows = [a for a in rows if a["actor"] == actor]
            block = np.zeros((actor_rows[0]["bodies"], 2, 3), np.float64)
            for a in actor_rows:
                block[a["body"], int(a["cross"] < 0)] += [1, a["length"], a["pay"]]
            draw = rng.integers(len(block), size=(len(boot), len(block)))
            boot += block[draw].sum(1)

        def ci(x):
            v = x[np.isfinite(x)]
            return np.percentile(v, [2.5, 97.5]).tolist() if len(v) else []

        with np.errstate(divide="ignore", invalid="ignore"):
            for label, col, scale in [("visit", 0, 1), ("minute", 1, 600)]:
                rate = scale * boot[:, :, 2] / boot[:, :, col]
                out["ci_" + label] = {"delta": ci(rate[:, 0] - rate[:, 1]), "ratio": ci(rate[:, 0] / rate[:, 1])}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = []
    for score in sorted(args.scores.glob("*.npz")):
        actor = score.stem
        if not (args.run / actor / "telem").is_dir():
            continue
        with np.load(score) as z:
            depth, first, life = z["depth"], z["first"], z["lid"]
            lit = z["lit"] & z["present"][:, None]
            pay = increments(depth, first)
            if not np.array_equal(pay, z["pay"]):
                raise ValueError(f"increment mismatch on {actor}")
        tel = summit.load(args.run / actor)

        def pre(k):
            x = tel[k]
            return np.concatenate((np.zeros_like(x[:1]), x))[: len(depth)]

        log = map(json.loads, (args.run / actor / "log.jsonl").read_text().splitlines())
        cut = next((r["tick"] for r in log if r["minutes"] >= 10), len(depth))
        rows.extend(wall_visits(pre("level"), pre("pos"), pay, lit, life, actor, cut))
    if not rows:
        raise ValueError("no matched visits")
    result = {
        k: describe(rs)
        for k, rs in [
            ("all", rows),
            ("early", [r for r in rows if not r["window"]]),
            ("late", [r for r in rows if r["window"]]),
        ]
    }
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    else:
        print(json.dumps(result))


if __name__ == "__main__":
    main()
