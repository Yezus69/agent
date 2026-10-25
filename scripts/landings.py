import argparse
import collections
import glob
import io
import json
import re
from pathlib import Path

import numpy as np

SRC = Path("/home/yezus/agent/extern/sm64-port/levels")
LEVELS = {6: "castle_inside", 9: "bob", 16: "castle_grounds", 26: "castle_courtyard"}
AIR, GROUP, KNOCK = 0x080, 0x1C0, 0x20000
FALLS = (0x0100088C, 0x010008A1, 0x0300088E, 0x010008A2)
LEDGE = (0x0800034B, 0x0000054C, 0x0000054D, 0x0000054F)
RISE, HOLD, FLAT, WALK, EDGE, ON, LIFT, TRANSIT, STEP = 60.0, 5, 0.94, 0.8, 30.0, 5.0, 2.0, 60, 8.0
STAKE, STAKE_R, STAKE_Y, NEAR = (260.0, 1920.0), 150.0, 900.0, 300.0
RULES = {"attempt": "airborne onset from land: a tick in the airborne action group after a stationary or moving tick; falls (freefall, butt-slide air) and knockbacks (invulnerable) are not attempts",
         "landing": f"the first stationary or moving tick within {TRANSIT} ticks, passing only airborne ticks and ledge grabs or climbs; water, poles, cutscenes, deaths, level changes and blank frames end the attempt without a landing",
         "success": f"landing at least {RISE:g} u above the take-off floor (Mario's y on the last tick before the onset), then stationary or moving on {HOLD} consecutive ticks (0.5 s at 10 Hz) at least {RISE:g} u above it",
         "surface": f"object if Mario stands more than {ON:g} u above the level's static floor; else a step if the floor's normal y >= {FLAT} and the static floor profile from take-off to landing rises at least {EDGE:g} u within {STEP:g} u between two floors with normal y >= {WALK}; anything else is ground (a slope, or floor reached without such an edge)",
         "lift": f"a take-off from an object moving more than {LIFT:g} u per tick vertically cannot succeed onto an object (a hop on a lift); lifts ridden without a jump have no attempt",
         "stake": f"attempts taking off within {NEAR:g} u of the Chain Chomp stake (level 9) are reported apart and left out of the rate; landings within {STAKE_R:g} u of it above y {STAKE_Y:g} are stake landings"}


class Mesh:
    def __init__(self, tris):
        tris = np.asarray(tris, float).reshape(-1, 3, 3)
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        n = np.cross(b - a, c - b)
        n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
        k = n[:, 1] > 0.01
        self.a, self.b, self.c, self.n = a[k], b[k], c[k], n[k]
        self.off = -(self.n * self.a).sum(1)

    @classmethod
    def level(cls, lv):
        tris = []
        for p in sorted(glob.glob(str(SRC / LEVELS[lv] / "areas" / "*" / "collision.inc.c"))):
            for block in re.split(r"const Collision \w+\[\] = \{", Path(p).read_text())[1:]:
                v = np.array(re.findall(r"COL_VERTEX\(\s*(-?\d+),\s*(-?\d+),\s*(-?\d+)\)", block), float)
                t = np.array(re.findall(r"COL_TRI(?:_SPECIAL)?\(\s*(\d+),\s*(\d+),\s*(\d+)", block), int)
                if len(v) and len(t):
                    tris.append(v[t])
        return cls(np.concatenate(tris))

    def floor(self, x, z, y):
        x, z, y = (np.atleast_1d(np.asarray(v, float)) for v in (x, z, y))
        top, ny = np.full(len(x), -np.inf), np.full(len(x), np.nan)
        for s in range(0, len(x), 256):
            X, Z, Y = x[s:s + 256, None], z[s:s + 256, None], y[s:s + 256, None]
            e = [(p[None, :, 2] - Z) * (q[None, :, 0] - p[None, :, 0]) - (p[None, :, 0] - X) * (q[None, :, 2] - p[None, :, 2]) for p, q in ((self.a, self.b), (self.b, self.c), (self.c, self.a))]
            inside = ((e[0] >= 0) & (e[1] >= 0) & (e[2] >= 0)) | ((e[0] <= 0) & (e[1] <= 0) & (e[2] <= 0))
            h = -(self.n[None, :, 0] * X + self.n[None, :, 2] * Z + self.off[None]) / self.n[None, :, 1]
            h = np.where(inside & (h <= Y + 8), h, -np.inf)
            j = h.argmax(1)
            top[s:s + 256] = h[np.arange(len(j)), j]
            ny[s:s + 256] = np.where(np.isfinite(top[s:s + 256]), self.n[j, 1], np.nan)
        return top, ny


def grounded(act):
    g = act & GROUP
    return ((g == 0) | (g == 0x40)) & (act != 0)


def edge(mesh, x0, z0, x1, z1, y1):
    m = max(2, int(np.hypot(x1 - x0, z1 - z0) // STEP) + 2)
    s = np.linspace(0, 1, m)
    h, ny = mesh.floor(x0 + s * (x1 - x0), z0 + s * (z1 - z0), np.full(m, y1))
    ok = np.isfinite(h[:-1]) & np.isfinite(h[1:]) & (ny[:-1] >= WALK) & (ny[1:] >= WALK)
    h = np.where(np.isfinite(h), h, 0.0)
    return float(np.max(np.where(ok, h[1:] - h[:-1], 0.0), initial=0.0))


def jumps(level, pos, act, hp, meshes, body=0):
    act, level, hp = np.asarray(act, np.int64), np.asarray(level), np.asarray(hp, int)
    T, gr, out = len(act), grounded(act), []
    for t in (np.flatnonzero(((act[1:] & GROUP) == AIR) & gr[:-1]) + 1).tolist():
        a, lv = int(act[t]), int(level[t - 1])
        if a & KNOCK or a in FALLS or lv not in meshes:
            continue
        x0, y0, z0 = (float(v) for v in pos[t - 1])
        r = {"body": body, "tick": int(t), "level": lv, "act": hex(a), "y0": round(y0, 1), "landing": None, "success": False, "censored": False,
             "near_stake": lv == 9 and float(np.hypot(x0 - STAKE[0], z0 - STAKE[1])) < NEAR}
        k, why = None, "timeout"
        for j in range(t, min(t + TRANSIT, T)):
            if level[j] != lv or act[j] == 0 or hp[j] < 0x100:
                why = "lost"
                break
            if gr[j]:
                k, why = j, "land"
                break
            if (act[j] & GROUP) != AIR and int(act[j]) not in LEDGE:
                why = "group 0x%x" % (act[j] & GROUP)
                break
        else:
            r["censored"] = t + TRANSIT > T
        r["end"] = why
        if k is not None:
            x1, y1, z1 = (float(v) for v in pos[k])
            f1, ny1 = mesh_floor(meshes[lv], x1, z1, y1)
            f0, _ = mesh_floor(meshes[lv], x0, z0, y0)
            hold = 0
            while hold < HOLD and k + hold < T and gr[k + hold] and level[k + hold] == lv and hp[k + hold] >= 0x100 and pos[k + hold][1] >= y0 + RISE:
                hold += 1
            obj = not np.isfinite(f1) or y1 - f1 > ON
            surface = "object" if obj else "step" if ny1 >= FLAT and edge(meshes[lv], x0, z0, x1, z1, y1) >= EDGE else "ground"
            lift = (not np.isfinite(f0) or y0 - f0 > ON) and t >= 2 and gr[t - 2] and abs(float(pos[t - 1][1]) - float(pos[t - 2][1])) > LIFT
            stake = lv == 9 and float(np.hypot(x1 - STAKE[0], z1 - STAKE[1])) < STAKE_R and y1 > STAKE_Y
            r["censored"] = hold < HOLD and k + hold >= T
            r["landing"] = {"tick": int(k), "y": round(y1, 1), "rise": round(y1 - y0, 1), "hold": hold, "surface": surface, "lift_hop": bool(lift and obj), "stake": bool(stake),
                            "ledge": bool(np.isin(act[t:k], LEDGE).any())}
            r["success"] = bool(y1 - y0 >= RISE and hold >= HOLD and surface != "ground" and not (lift and obj) and not stake)
        out.append(r)
    return out


class Stream:
    def __init__(self, n, mode="on", seed=0, keep=150, every=10):
        self.n, self.mode, self.every, self.meshes = n, mode, every, {lv: Mesh.level(lv) for lv in LEVELS}
        self.buf, self.done, self.flags = collections.deque(maxlen=keep), [set() for _ in range(n)], []
        self.rng, self.count = np.random.default_rng(seed + 7), collections.Counter()

    def step(self, t, tel):
        self.buf.append((t, np.asarray(tel["level"], int), np.stack([tel["x"], tel["y"], tel["z"]], 1).astype(np.float32), np.asarray(tel["action"], np.int64), np.asarray(tel["health"], int)))
        if t % self.every or len(self.buf) < 3:
            return []
        t0, out = self.buf[0][0], []
        lv, pos, act, hp = (np.stack([b[k] for b in self.buf]) for k in (1, 2, 3, 4))
        for i in range(self.n):
            for r in jumps(lv[:, i], pos[:, i], act[:, i], hp[:, i], self.meshes, i):
                o = t0 + r["tick"]
                if r["censored"] or r["tick"] < 2 or o in self.done[i]:
                    continue
                self.done[i].add(o)
                s = bool(r["success"])
                self.count["attempts"] += 1
                self.count["successes"] += s
                if self.mode == "shuffled":
                    self.flags.append(s)
                    s = bool(self.flags[self.rng.integers(len(self.flags))])
                out.append((i, o, s))
            self.done[i] = {o for o in self.done[i] if o >= t0}
        return out


def mesh_floor(mesh, x, z, y):
    h, ny = mesh.floor(x, z, y)
    return float(h[0]), float(ny[0])


def telemetry(run):
    zs, nxt = [], None
    for f in sorted(glob.glob(str(Path(run) / "telem" / "t*.npz"))):
        k = int(Path(f).stem[1:])
        if nxt is not None and k != nxt:
            break
        with np.load(f) as z:
            zs.append({c: z[c] for c in ("level", "pos", "health", "action")})
        nxt = k + len(zs[-1]["level"])
    return {c: np.concatenate([z[c] for z in zs]) for c in zs[0]} if zs else None


def planned(run, n):
    out = [[] for _ in range(n)]
    for p, kind, body in ((Path(run) / "tries.jsonl", "try", "env"), (Path(run) / "goals.jsonl", "try", "body")):
        if p.exists():
            for line in open(p):
                r = json.loads(line)
                if r.get("kind") == kind:
                    end = r.get("end", r["tick"] + sum((r.get("params") or {}).get("ticks", [0])))
                    out[r[body]].append((r["tick"], end))
    return out


def rate(rows, B=2000, seed=0):
    rows = [r for r in rows if not r["censored"] and not r["near_stake"]]
    bodies = sorted({r["body"] for r in rows})
    s = np.array([sum(r["success"] for r in rows if r["body"] == b) for b in bodies], float)
    a = np.array([sum(r["body"] == b for r in rows) for b in bodies], float)
    if not a.sum():
        return {"attempts": 0, "successes": 0, "rate": None, "ci90": None, "bodies": 0}
    ix = np.random.default_rng(seed).integers(0, len(bodies), (B, len(bodies)))
    with np.errstate(all="ignore"):
        bs = s[ix].sum(1) / a[ix].sum(1)
    return {"attempts": int(a.sum()), "successes": int(s.sum()), "rate": round(float(s.sum() / a.sum()), 4), "ci90": [round(float(v), 4) for v in np.nanpercentile(bs, [5, 95])], "bodies": len(bodies)}


def wall(run, T, n):
    rows = [r for r in (json.loads(x) for x in open(Path(run) / "log.jsonl") if x.strip()) if r.get("minutes")]
    r = rows[-1]
    return n * r["minutes"] / 60 * T / max(r["tick"] - r.get("start_tick", 0), 1)


def score(run, hours=None):
    D = telemetry(run)
    T, n = D["level"].shape
    meshes = {lv: Mesh.level(lv) for lv in LEVELS}
    rows = [r for i in range(n) for r in jumps(D["level"][:, i], D["pos"][:, i], D["action"][:, i], D["health"][:, i], meshes, i)]
    win = planned(run, n)
    for r in rows:
        r["planned"] = any(a <= r["tick"] <= b for a, b in win[r["body"]])
    bh = wall(run, T, n) if hours == "wall" else float(hours) if hours is not None else n * T / 36000
    used = [r for r in rows if not r["censored"] and not r["near_stake"]]
    S = {"run": str(run), "rules": RULES, "ticks": int(T), "bodies": int(n), "body_hours": round(bh, 3), "all": rate(rows),
         "attempts_per_body_hour": round(len(used) / bh, 1), "successes_per_body_hour": round(sum(r["success"] for r in used) / bh, 2),
         "by_level": {str(lv): rate([r for r in rows if r["level"] == lv]) for lv in LEVELS}, "planned": rate([r for r in rows if r["planned"]]),
         "unplanned": rate([r for r in rows if not r["planned"]]), "surfaces": {s: sum(r["success"] and r["landing"]["surface"] == s for r in rows) for s in ("step", "object")},
         "ledge_successes": sum(r["success"] and r["landing"]["ledge"] for r in rows), "near_stake": sum(r["near_stake"] for r in rows),
         "stake_landings": sum(bool(r["landing"] and r["landing"]["stake"]) for r in rows), "censored": sum(r["censored"] for r in rows),
         "ends": {e: sum(r["end"] == e for r in rows) for e in sorted({r["end"] for r in rows})}}
    return S, rows


class Frames:
    def __init__(self, run):
        self.src = {}
        for f in sorted(glob.glob(str(Path(run) / "episodes" / "e*.npz"))):
            with np.load(f, allow_pickle=True) as z:
                if "film_tick" in z.files and len(z["film_tick"]):
                    self.src.setdefault(int(Path(f).name[1:3]), []).append((z["film_tick"].astype(np.int64), z["film_off"], f, "film_jpg"))
        for f in sorted(glob.glob(str(Path(run) / "clips" / "*" / "*.npz"))):
            m = re.search(r"(?:^|_)b(\d+)_a\d+\.npz$", Path(f).name)
            if m:
                with np.load(f, allow_pickle=True) as z:
                    self.src.setdefault(int(m.group(1)), []).append((z["tick"].astype(np.int64), z["off"], f, "jpg"))
        self.cache = (None, None)

    def has(self, b, ticks):
        return all(any((tk == t).any() for tk, _, _, _ in self.src.get(b, [])) for t in ticks)

    def get(self, b, t):
        from PIL import Image
        for tk, off, f, key in self.src.get(b, []):
            j = np.flatnonzero(tk == t)
            if len(j):
                if self.cache[0] != f:
                    self.cache = (f, np.load(f, allow_pickle=True)[key])
                j = int(j[0])
                return np.asarray(Image.open(io.BytesIO(self.cache[1][off[j]:off[j + 1]].tobytes())).convert("RGB"))
        return None


def sheet(run, rows, pos, path, k=24, seed=0):
    from PIL import Image, ImageDraw
    F = Frames(run)

    def ticks(r):
        t = r["tick"]
        if r["landing"]:
            j = r["landing"]["tick"]
            apex = t + int(np.argmax(pos[t:j + 1, r["body"], 1]))
            return [t - 1, apex, j, j + 5, j + 15]
        return [t - 1, t + 5, t + 10, t + 20, t + 30]

    rng, pick = np.random.default_rng(seed), []
    for want in (True, False):
        pool = [r for r in rows if r["success"] == want and not r["censored"] and not r["near_stake"] and F.has(r["body"], ticks(r))]
        pick += [(want, pool[j]) for j in sorted(rng.permutation(len(pool))[:k])]
    W, H, L = 320, 240, 14
    img = Image.new("RGB", (5 * W, len(pick) * (H + L)))
    d = ImageDraw.Draw(img)
    for i, (want, r) in enumerate(pick):
        g = r["landing"] or {}
        d.text((2, i * (H + L) + 1), f"{'SUCCESS' if want else 'failure'} body {r['body']} tick {r['tick']} level {r['level']} {r['act']} end {r['end']} rise {g.get('rise')} hold {g.get('hold')} surface {g.get('surface')} ledge {g.get('ledge')}  [take-off, apex, landing, +0.5 s, +1.5 s]", fill=(255, 255, 0) if want else (255, 255, 255))
        for c, t in enumerate(ticks(r)):
            f = F.get(r["body"], t)
            if f is not None:
                img.paste(Image.fromarray(f).resize((W, H)), (c * W, i * (H + L) + L))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    img.save(path, quality=85)
    return [(want, r["body"], r["tick"]) for want, r in pick]


def main():
    p = argparse.ArgumentParser(description="Q1's frozen evaluator (evaluation only, never read by the agent): attempts and raised landings from a run's telemetry")
    p.add_argument("run")
    p.add_argument("--out", help="directory for landings.json, landings.jsonl and the sheet (default: the run)")
    p.add_argument("--hours", help="body-hours of play: a number, or 'wall' for bodies x wall minutes from the run's log.jsonl (real-time fleet); default bodies x ticks / 36000 (lock-step at 10 Hz)")
    p.add_argument("--sheet", type=int, default=0, help="contact sheet of this many random successes and as many random failures")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    out = Path(a.out or a.run)
    out.mkdir(parents=True, exist_ok=True)
    S, rows = score(a.run, a.hours)
    with open(out / "landings.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    if a.sheet:
        S["sheet"] = {"path": str(out / "landings_sheet.jpg"), "seed": a.seed, "rows": sheet(a.run, rows, telemetry(a.run)["pos"], out / "landings_sheet.jpg", a.sheet, a.seed)}
    (out / "landings.json").write_text(json.dumps(S, indent=1))
    print(json.dumps({k: v for k, v in S.items() if k not in ("rules", "sheet")}))


if __name__ == "__main__":
    main()
