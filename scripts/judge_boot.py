import argparse
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent.judge import ANSWER, LABEL, prompt, sheet
from couch.agent.squirrel import WIN


def member(path, name):
    zf = zipfile.ZipFile(path)
    info = zf.getinfo(name + ".npy")
    assert info.compress_type == zipfile.ZIP_STORED, name
    with open(path, "rb") as fh:
        fh.seek(info.header_offset)
        head = fh.read(30)
        fh.seek(info.header_offset + 30 + int.from_bytes(head[26:28], "little") + int.from_bytes(head[28:30], "little"))
        major, _ = np.lib.format.read_magic(fh)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0)(fh)
        off = fh.tell()
    return np.memmap(path, dtype=dtype, mode="r", offset=off, shape=shape, order="F" if fortran else "C")


class Windows:
    def __init__(self, run):
        run, z = Path(run), Path(run) / "learner_replay.npz"
        self.x, self.a, self.f = (member(z, k) for k in ("x", "a", "f"))
        with np.load(z) as zz:
            self.t, self.c = int(zz["t"]), self.x.shape[0]
        cfg = json.loads(open(run / "config.json").read().split("\n}")[0] + "\n}")
        self.base = self.t - json.load(open(run / "meta.json"))["ticks"] - int(cfg["steps0"]) + 1

    def row(self, tick):
        return tick + self.base

    def ok(self, tick):
        r = self.row(tick)
        return self.t - self.c <= r - WIN + 1 and r < self.t

    def __call__(self, tick, i):
        k = np.arange(self.row(tick) - WIN + 1, self.row(tick) + 1) % self.c
        f = np.array(self.f[k, i])
        f[0] = True
        return np.array(self.x[k, i]), np.array(self.a[k, i]), f


def rarity(wins, cand, ref=20000, k=10, seed=0, dev="cuda:2"):
    import torch
    feats, by = np.zeros((len(cand), 64), np.float32), {}
    for j, (r, b, t) in enumerate(cand):
        by.setdefault(r, []).append((j, b, wins[r].row(t) % wins[r].c))
    for r, items in by.items():
        js, bs, rows = (np.array(v) for v in zip(*items))
        for s in range(0, len(js), 8192):
            feats[js[s:s + 8192]] = np.asarray(wins[r].x[rows[s:s + 8192], bs[s:s + 8192]], np.float32).mean((1, 2))
    F = torch.as_tensor(feats, device=dev)
    R = F[torch.as_tensor(np.random.default_rng(seed).choice(len(F), min(ref, len(F)), replace=False), device=dev)]
    out = np.zeros(len(F), np.float32)
    for s in range(0, len(F), 8192):
        out[s:s + 8192] = torch.cdist(F[s:s + 8192], R).topk(k + 1, largest=False).values[:, 1:].mean(1).cpu().numpy()
    return out


def main():
    from frames import Shots
    ap = argparse.ArgumentParser(description="the progress sense's first labels: pairs of the agent's own captured moments drawn at random, or a rare-looking moment (by the agent's own visual tokens) beside a random one - no telemetry - judged by the thinker with the Step 1 prompt, each moment with its observation window from the capture's saved replay")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", type=int, default=1000)
    ap.add_argument("--rare", type=int, default=0, help="instead: this many pairs of one of the rarest 1 percent of moments (mean distance of its token mean to its 10 nearest of 20,000 own moments) beside a random moment")
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--partner-ckpt", default="", help="rare mode: draw each partner from the moments this checkpoint's progress sense values highest (among 20,000 random own moments) instead of uniformly")
    ap.add_argument("--partner-top", type=float, default=0.2)
    ap.add_argument("--rare-in-top", type=float, default=0.0, help="with --partner-ckpt: take the rare moments only among the moments the sense values in this top fraction, the rarest --rare-q of them")
    ap.add_argument("--rare-q", type=float, default=0.05)
    ap.add_argument("--top-q", type=float, default=0.0, help="with --partner-ckpt and --pairs: draw both moments of every pair from the moments the sense values in this top fraction (moments may recur)")
    ap.add_argument("--used", default="", help="comma-separated boot jsonl files whose moments are not used again")
    ap.add_argument("--exclude", default="", help="comma-separated pairs.json files (terra_pairs refs) whose moments are held out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--star", default="BIG BOB-OMB ON THE SUMMIT")
    ap.add_argument("--model", default="gpt-6.1-terra")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--cap", type=int, default=80)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    runs, out = [r for r in a.runs.split(",") if r], Path(a.out)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    shots, wins = [Shots(r) for r in runs], [Windows(r) for r in runs]
    at = [{(int(b), int(t)): j for j, (t, b) in enumerate(s.idx[:, :2])} for s in shots]
    held = {(p[s]["run"], p[s]["body"], p[s]["tick"]) for f in a.exclude.split(",") if f for p in json.load(open(f)) for s in ("low", "high")}
    held |= {(r[s]["run"], r[s]["body"], r[s]["tick"]) for f in a.used.split(",") if f for r in map(json.loads, open(f)) for s in ("A", "B")}
    cand = [(k, int(b), int(t)) for k, s in enumerate(shots) for t, b in s.idx[:, :2] if wins[k].ok(int(t)) and (k, int(b), int(t)) not in held and (int(b), int(t) - 20) in at[k]]
    rng = np.random.default_rng(a.seed + a.chunk)

    def frames(m):
        k, b, t = m
        return [shots[k].image(at[k][(b, t - 10 * s)]) if (b, t - 10 * s) in at[k] else np.zeros((192, 256, 3), np.uint8) for s in (2, 1, 0)]

    def lit(m):
        lum = frames(m)[-1][::4, ::4].mean()
        return 24 <= lum <= 250

    picks, rar = [], None
    if a.rare:
        rar = rarity(wins, cand)
        top = np.argsort(-rar)[:max(1, len(cand) // 100)]
        pool = np.arange(len(cand))
        if a.partner_ckpt:
            from couch.agent.squirrel import load
            ag = load(a.partner_ckpt, 1, "cuda:2", learn=False, replay=False)
            pool = np.arange(len(cand)) if a.rare_in_top else rng.choice(len(cand), min(20000, len(cand)), replace=False)
            val = np.zeros(len(pool), np.float32)
            for s in range(0, len(pool), 512):
                w = [wins[cand[j][0]](cand[j][2], cand[j][1]) for j in pool[s:s + 512]]
                val[s:s + 512] = ag.progress(ag.window_feat(*(np.stack(v) for v in zip(*w)))).cpu().numpy()
            if a.rare_in_top:
                hi = np.flatnonzero(val >= np.quantile(val, 1 - a.rare_in_top))
                top = hi[np.argsort(-rar[hi])[:max(1, int(len(hi) * a.rare_q))]]
            pool = pool[np.argsort(-val)[:int(len(pool) * a.partner_top)]]
            pool = np.setdiff1d(pool, top)
        rare = [cand[j] for j in rng.permutation(top) if lit(cand[j])][:a.rare]
        seen = set(rare)
        for m in rare:
            r = next(cand[j] for j in rng.choice(pool, size=1000) if cand[j] not in seen and lit(cand[j]))
            seen.add(r)
            picks += [m, r] if rng.random() < 0.5 else [r, m]
        rar = {cand[j]: float(rar[j]) for j in top}
    elif a.top_q:
        from couch.agent.squirrel import load
        ag = load(a.partner_ckpt, 1, "cuda:2", learn=False, replay=False)
        val = np.zeros(len(cand), np.float32)
        for s in range(0, len(cand), 512):
            w = [wins[k](t, b) for k, b, t in cand[s:s + 512]]
            val[s:s + 512] = ag.progress(ag.window_feat(*(np.stack(v) for v in zip(*w)))).cpu().numpy()
        top = [cand[j] for j in np.argsort(-val)[:int(len(cand) * a.top_q)] if lit(cand[j])]
        seen = set()
        while len(picks) < 2 * a.pairs and len(seen) < len(top) * (len(top) - 1) // 2:
            i, j = sorted(rng.choice(len(top), 2, replace=False))
            if (i, j) not in seen:
                seen.add((i, j))
                picks += [top[i], top[j]] if rng.random() < 0.5 else [top[j], top[i]]
    else:
        for j in rng.permutation(len(cand)):
            m = cand[j]
            if lit(m):
                picks.append(m)
            if len(picks) >= 2 * a.pairs:
                break
    from couch.agent.s2 import S2
    from couch.configs import load as game_config
    text = prompt(game_config("sm64")["brief"], a.star, 3)
    (out / "prompt.txt").write_text(text)
    s2 = S2(model=a.model, effort=a.effort, log=out / "s2.jsonl", max_weekly=a.cap, workers=a.workers)
    print(json.dumps({"candidates": len(cand), "held_out": len(held), "pairs": len(picks) // 2, "meter_start": s2.weekly}), flush=True)
    jobs, tag = [], "" if a.chunk == 0 else f"{a.chunk}_"
    for n in range(len(picks) // 2):
        A, B = picks[2 * n], picks[2 * n + 1]
        img = sheet(frames(A), frames(B))
        cv2.imwrite(str(out / "sheets" / f"{tag}{n:04d}.jpg"), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        jobs.append((n, A, B, s2.ask(text, [img], schema=ANSWER, key=f"{tag}{n:04d}", scale=1)))
    rows = {k: [] for k in ("xa", "aa", "fa", "xb", "ab", "fb", "y")}
    with open(out / ("boot.jsonl" if a.chunk == 0 else f"boot{a.chunk}.jsonl"), "w") as fh:
        for n, A, B, fut in jobs:
            ans = fut.result()
            more = (ans or {}).get("more")
            fh.write(json.dumps({"key": f"{tag}{n:04d}", "A": {"run": A[0], "body": A[1], "tick": A[2]}, "B": {"run": B[0], "body": B[1], "tick": B[2]}, "more": more, "why": (ans or {}).get("why")} |
                                ({"rare": "A" if A in rar else "B", "rarity": rar.get(A, rar.get(B))} if rar else {})) + "\n")
            if more in LABEL:
                for s, (k, b, t) in (("a", A), ("b", B)):
                    x, act, f = wins[k](t, b)
                    rows["x" + s].append(x)
                    rows["a" + s].append(act)
                    rows["f" + s].append(f)
                rows["y"].append(LABEL[more])
    np.savez(out / f"c{a.chunk:04d}.npz", **{k: np.stack(v).astype(np.float32) if k == "y" else np.stack(v) for k, v in rows.items()})
    y = np.array(rows["y"])
    print(json.dumps({"kept": len(y), "A": int((y == 1).sum()), "B": int((y == 0).sum()), "equal": int((y == 0.5).sum()), "meter_end": s2.meter()} | s2.stats()), flush=True)
    s2.close()


if __name__ == "__main__":
    main()
