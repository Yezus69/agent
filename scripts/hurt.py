import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent.judge import BASE, HEALTH, health_prompt, life_sheets
from couch.agent.squirrel import WIN
from couch.configs import load

LAB = Path("/home/yezus/agent/runs/lab")
RUNS = ("Q4-C1/20261030-120852/learn", "Q4-pay/20261031-035531/learn", "Q4-mem/20261031-071347/learn", "Q3-review2/20261030-095014/rev")
HELD = tuple(range(24, 32))
VAL = (20, 21, 22, 23)
UNITS = 8
BAR = {"recall": 0.85, "recall_water": 0.85, "precision": 0.85, "false_per_body_hour": 3.0, "units_ratio": (0.8, 1.2), "control_recall_gap": 0.40}
K = 12
DEV = "Label the frames you are given and answer with the requested JSON. Do not run commands and do not read or write files."


def member(path, name):
    info = zipfile.ZipFile(path).getinfo(name + ".npy")
    with open(path, "rb") as fh:
        fh.seek(info.header_offset)
        h = fh.read(30)
        fh.seek(info.header_offset + 30 + int.from_bytes(h[26:28], "little") + int.from_bytes(h[28:30], "little"))
        major, _ = np.lib.format.read_magic(fh)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0)(fh)
        off = fh.tell()
    return np.memmap(path, dtype=dtype, mode="r", shape=shape, offset=off, order="F" if fortran else "C")


class Run:
    def __init__(self, arm):
        self.arm, self.dir = arm, LAB / arm
        self.off = next(int(json.loads(x)["row_off"]) for x in open(self.dir / "judge.jsonl") if "row_off" in x)
        rp = self.dir / "learner_replay.npz"
        self.x, self.a, self.f = (member(rp, k) for k in ("x", "a", "f"))
        with np.load(rp) as z:
            self.t = int(z["t"])
        self.c = self.x.shape[0]
        self.where = {}
        for p in sorted((self.dir / "frames").glob("f*.npz")):
            with np.load(p) as z:
                for i, (t, b) in enumerate(zip(z["tick"].tolist(), z["body"].tolist(), strict=True)):
                    self.where[(t, b)] = (p, i)

    def row(self, tick):
        return tick + 1 + self.off

    def covered(self, tick):
        r = self.row(tick)
        return self.t - self.c + WIN <= r < self.t

    def frames(self, keys):
        out, cache = {}, {}
        for t, b in keys:
            p, i = self.where[(t, b)]
            if p not in cache:
                with np.load(p) as z:
                    cache = {p: (z["jpg"], z["off"])}
            jpg, off = cache[p]
            out[(t, b)] = cv2.imdecode(jpg[off[i]:off[i + 1]], cv2.IMREAD_COLOR)[..., ::-1]
        return out

    def strip(self, b, end):
        ts = [end - 10 * (K - 1 - j) for j in range(K)]
        return ts if all((t, b) in self.where and self.covered(t) for t in ts) else None


def tel_of(run):
    from credit_offline import telem_chunks
    return telem_chunks(run.dir)


def truth(tel, ticks, b):
    k0, lv, _, hp, act = tel
    k = np.asarray(ticks) - k0
    ok = (k >= 0) & (k < len(hp))
    k = np.clip(k, 0, len(hp) - 1)
    h, L, A = np.where(ok, hp[k, b], 0), np.where(ok, lv[k, b], -1), np.where(ok, act[k, b], 0)
    play = ok & (A != 0) & (h >= 0x100)
    return np.where(play, np.minimum(h >> 8, UNITS), -1), L, (A & 0x1C0) == 0xC0, ok & (A != 0)


def old_strips(dirs):
    by = {}
    for d in dirs:
        for r in map(json.loads, open(Path(d) / "labels.jsonl")):
            s = by.setdefault((r["arm"], r["body"], r["sheet"]), {"why": r.get("why", "old"), "ts": set()})
            s["ts"] |= {r["t0"], r["t1"]} if "t0" in r else {r["t"]}
    return [(v["why"], arm, b, sorted(v["ts"])) for (arm, b, _), v in by.items() if len(v["ts"]) == K]


def random_strips(runs, n, rng, bodies, taken):
    lo = {r.arm: (r.t - r.c + WIN - 1 - r.off) // 10 * 10 + 10 * K for r in runs}
    hi = {r.arm: (r.t - 2 - r.off) // 10 * 10 for r in runs}
    out, tries = [], 0
    while len(out) < n and tries < 100000:
        tries += 1
        run = runs[rng.integers(len(runs))]
        b = int(rng.choice(sorted(bodies)))
        ts = run.strip(b, int(rng.integers(lo[run.arm] // 10, hi[run.arm] // 10 + 1)) * 10)
        if ts and not any((run.arm, b, t) in taken for t in ts):
            out.append(("random", run.arm, b, ts))
            taken |= {(run.arm, b, t) for t in ts}
    return out


def ask(s2, prompt, items, runs, out, effort):
    out.mkdir(parents=True, exist_ok=True)
    (out / "sheets").mkdir(exist_ok=True)
    by = {r.arm: r for r in runs}
    jobs = []
    for why, arm, b, ts in items:
        ims = by[arm].frames([(t, b) for t in ts])
        img = life_sheets([ims[(t, b)] for t in ts], [f"{n + 1}  +{n} s" for n in range(len(ts))], cols=4, rows=3, size=(512, 384))[0]
        name = f"{arm.split('/')[0]}_b{b}_t{ts[-1]}"
        cv2.imwrite(str(out / "sheets" / f"{name}.jpg"), np.ascontiguousarray(img[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        jobs.append((why, arm, b, ts, name, s2.ask(prompt, [img], schema=HEALTH, effort=effort, key=name, scale=1, timeout=900.0)))
    rows = []
    with open(out / "labels.jsonl", "a") as fh:
        for why, arm, b, ts, name, f in jobs:
            try:
                ans = f.result() or {}
            except Exception:
                ans = {}
            got = {int(x["n"]): x for x in ans.get("frames", []) if isinstance(x, dict) and "n" in x}
            for n, t in enumerate(ts, 1):
                x = got.get(n)
                r = {"arm": arm, "body": b, "t": t, "why": why, "sheet": name, "n": n, "full": ans.get("full")}
                r |= {"units": int(x["units"])} if x and isinstance(x.get("units"), int) and -1 <= x["units"] <= UNITS else {"missing": True}
                rows.append(r)
                fh.write(json.dumps(r) + "\n")
    return rows


def score(rows, runs):
    tel = {r.arm: tel_of(r) for r in runs}
    ok = [r for r in rows if not r.get("missing")]
    got, true = [], []
    for r in ok:
        w, _, _, _ = truth(tel[r["arm"]], [r["t"]], r["body"])
        got.append(r["units"])
        true.append(int(w[0]))
    got, true = np.array(got), np.array(true)
    play = true >= 0
    return {"frames": len(rows), "answered": len(ok), "in_play": int(play.sum()), "exact_in_play": round(float((got[play] == true[play]).mean()), 4),
            "within1_in_play": round(float((np.abs(got[play] - true[play]) <= 1).mean()), 4), "no_play_called_minus1": round(float((got[~play] == -1).mean()), 4) if (~play).any() else None,
            "true_levels": np.bincount(true[play], minlength=UNITS + 1).tolist(), "terra_levels": np.bincount(got[got >= 0], minlength=UNITS + 1).tolist()}


def frames_of(rows, runs):
    by = {r.arm: r for r in runs}
    x = np.stack([np.asarray(by[q["arm"]].x[by[q["arm"]].row(q["t"]) % by[q["arm"]].c, int(q["body"])]) for q in rows])
    y = np.array([q["units"] if q["units"] >= 0 else UNITS + 1 for q in rows], np.int64)
    return x, y


def fit(a):
    import torch
    import torch.nn.functional as F

    from couch.agent.squirrel import Health
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    runs = [Run(r) for r in RUNS]
    rows = list({(r["arm"], r["body"], r["t"]): r for d in a.labels.split(",") for r in map(json.loads, open(Path(d) / "labels.jsonl"))
                 if not r.get("missing") and r["body"] not in HELD}.values())
    tr, va = [r for r in rows if r["body"] not in VAL], [r for r in rows if r["body"] in VAL]
    xt, yt = frames_of(tr, runs)
    xv, yv = frames_of(va, runs)
    if a.arm == "shuffled":
        yt = np.random.default_rng([a.seed, 7]).permutation(yt)
    torch.manual_seed(a.seed)
    head = Health(UNITS).to(dev)
    opt = torch.optim.AdamW(head.parameters(), 1e-3, weight_decay=0.05)
    cnt = np.bincount(yt, minlength=UNITS + 2).astype(float)
    w = torch.as_tensor(1.0 / np.maximum(cnt[yt], 1.0))
    g = torch.Generator().manual_seed(a.seed)
    meta = {"arm": a.arm, "units": UNITS, "train": len(yt), "val": len(yv), "train_levels": np.bincount(yt, minlength=UNITS + 2).tolist(), "labels": a.labels}
    print(json.dumps(meta), flush=True)
    log, t0 = [], time.time()
    for u in range(1, a.updates + 1):
        i = torch.multinomial(w, a.batch, replacement=True, generator=g).numpy()
        loss = F.cross_entropy(head(torch.as_tensor(xt[i], device=dev)).float(), torch.as_tensor(yt[i], device=dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if u % 500 == 0 or u == a.updates:
            head.eval()
            with torch.no_grad():
                pv = torch.cat([head(torch.as_tensor(xv[s:s + 1024], device=dev)).float().argmax(-1) for s in range(0, len(xv), 1024)]).cpu().numpy()
            head.train()
            row = {"u": u, "min": round((time.time() - t0) / 60, 2), "loss": round(float(loss), 4), "val_acc": round(float((pv == yv).mean()), 4),
                   "val_acc_hurt": round(float((pv == yv)[yv < UNITS].mean()), 4) if (yv < UNITS).any() else None}
            log.append(row)
            print(json.dumps(row), flush=True)
    head.eval()
    with torch.no_grad():
        pv = torch.cat([head(torch.as_tensor(xv[s:s + 1024], device=dev)).float().softmax(-1) for s in range(0, len(xv), 1024)]).cpu().numpy()
    conf, lv, known = pv[:, :UNITS + 1].max(-1), pv[:, :UNITS + 1].argmax(-1), (pv[:, -1] < 0.5) & (yv <= UNITS)
    gates = {}
    for g in (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999):
        m = known & (conf >= g)
        gates[g] = (round(float((lv[m] == yv[m]).mean()), 4) if m.any() else None, round(float(m.sum() / max(known.sum(), 1)), 4))
    head.gate.fill_(next((g for g, (acc, _) in gates.items() if acc is not None and acc >= a.gate_acc), 0.999))
    meta |= log[-1] | {"gate": float(head.gate), "gate_table": {str(g): v for g, v in gates.items()}, "gate_acc": a.gate_acc}
    torch.save({"health": head.state_dict(), "meta": meta}, out / "health.pt")
    json.dump({"meta": meta, "log": log}, open(out / "fit.json", "w"))


def sense(head, run, bodies, dev, chunk=512, probs=False):
    import torch
    rows, out = np.arange(run.t - run.c, run.t), []
    b = np.asarray(bodies)
    with torch.no_grad():
        for s in range(0, len(rows), chunk):
            x = torch.as_tensor(np.asarray(run.x[rows[s:s + chunk] % run.c])[:, b], device=dev)
            out.append((head(x).float().softmax(-1) if probs else head.read(x)).cpu().numpy())
    return rows, np.concatenate(out), np.asarray(run.f[rows % run.c])[:, b]


def within(sorted_ticks, lo, hi):
    j = np.searchsorted(sorted_ticks, lo)
    return (j < len(sorted_ticks)) & (sorted_ticks[np.minimum(j, len(sorted_ticks) - 1)] <= hi) if len(sorted_ticks) else np.zeros(np.shape(lo), bool)


def events(ticks, lost, tel, b):
    w, L, water, play = truth(tel, ticks, b)
    pair = np.r_[False, (w[1:] >= 0) & (w[:-1] >= 0) & (L[1:] == L[:-1])]
    drop = pair & np.r_[False, w[1:] < w[:-1]]
    death = np.r_[False, play[1:] & play[:-1] & (L[1:] == L[:-1]) & (w[:-1] >= 1) & (w[1:] < 1)]
    di, dt = np.flatnonzero(drop), np.flatnonzero(death)
    ev = di[np.r_[True, np.diff(di) > 10]] if len(di) else di
    nxt = np.r_[ev[1:], len(w)]
    true_units = np.array([int(w[e - 1] - w[min(e + 15, n - 1, len(w) - 1)]) if w[min(e + 15, n - 1, len(w) - 1)] >= 0 else int(w[e - 1] - w[e]) for e, n in zip(ev, nxt, strict=True)], int)
    on = np.flatnonzero(lost > 0)
    dec = np.flatnonzero(drop | death)
    det = within(on, ev - 2, ev + 15)
    det1 = within(on, ev - 2, ev + 10)
    wat = water[ev]
    return {"ev": len(ev), "det": int(det.sum()), "det1": int(det1.sum()), "water": int(wat.sum()), "water_det": int((det & wat).sum()),
            "units_true": int(true_units.sum()), "units_sensed": int(lost.sum()), "units_true_water": int(true_units[wat].sum()), "units_sensed_water": int(lost[water].sum()),
            "writes": len(on), "true": int(within(dec, on - 20, on + 5).sum()), "false": int((~within(dec, on - 30, on + 30)).sum()),
            "deaths": len(dt), "hours": len(ticks) / 36000, "pick": {"det": ev[det].tolist(), "miss": ev[~det].tolist(), "false": on[~within(dec, on - 30, on + 30)].tolist()}}


def summary(evs):
    s = {k: sum(e[k] for e in evs) for k in ("ev", "det", "det1", "water", "water_det", "units_true", "units_sensed", "units_true_water", "units_sensed_water", "writes", "true", "false", "deaths")}
    hours = sum(e["hours"] for e in evs)
    land, land_det = s["ev"] - s["water"], s["det"] - s["water_det"]
    return {"loss_events": s["ev"], "body_hours": round(hours, 2), "losses_per_body_hour": round(s["ev"] / hours, 2), "recall": round(s["det"] / max(s["ev"], 1), 4),
            "recall_1s": round(s["det1"] / max(s["ev"], 1), 4), "recall_land": round(land_det / max(land, 1), 4), "recall_water": round(s["water_det"] / max(s["water"], 1), 4),
            "water_events": s["water"], "precision": round(s["true"] / max(s["writes"], 1), 4), "writes": s["writes"], "false": s["false"],
            "false_per_body_hour": round(s["false"] / hours, 3), "units_true": s["units_true"], "units_sensed": s["units_sensed"],
            "units_ratio": round(s["units_sensed"] / max(s["units_true"], 1), 3), "units_ratio_water": round(s["units_sensed_water"] / max(s["units_true_water"], 1), 3), "deaths": s["deaths"]}


def film(name, picks, runs, out, rng, k=12):
    by = {r.arm: r for r in runs}
    for kind in ("det", "miss", "false"):
        items = [(arm, b, int(t)) for arm, b, d in picks for t in d[kind]]
        items = [items[j] for j in rng.permutation(len(items))[:k]]
        tiles = []
        for arm, b, i in items:
            run = by[arm]
            tick = int(run.t - run.c + i - run.off - 1)
            ts = [tick // 10 * 10 + d for d in (-10, 0, 10)]
            if not all((t, b) in run.where for t in ts):
                continue
            ims = run.frames([(t, b) for t in ts])
            strip = np.concatenate([ims[(t, b)] for t in ts], 1).copy()
            cv2.putText(strip, f"{arm.split('/')[0]} b{b} tick {tick}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
            tiles.append(strip)
        if tiles:
            cv2.imwrite(str(out / f"{name}_{kind}.jpg"), np.ascontiguousarray(np.concatenate(tiles, 0)[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def felt(lv, first):
    from couch.agent.squirrel import Pain
    pain, lost = Pain(lv.shape[1]), np.zeros(lv.shape, np.int16)
    for j in range(len(lv)):
        got, _, back = pain.step(lv[j], first[j], np.zeros(lv.shape[1], bool))
        for i in np.flatnonzero(got):
            lost[max(j - back[i], 0), i] += got[i]
    return lost


def suspects(lv, first, within=30):
    from couch.agent.squirrel import Pain
    pain, out, last = Pain(lv.shape[1]), [], {}
    for j in range(len(lv)):
        got, up, back = pain.step(lv[j], first[j], np.zeros(lv.shape[1], bool))
        for i in np.flatnonzero(got):
            last[i] = j - back[i]
        for i in np.flatnonzero(up):
            if i in last and j - last[i] <= within:
                out.append((last.pop(i), int(i)))
    return out


def pick(a):
    import torch

    from couch.agent.squirrel import Health
    dev = torch.device(a.device)
    head = Health(UNITS).to(dev).eval()
    head.put(torch.load(a.head, map_location=dev, weights_only=False)["health"])
    runs, rng = [Run(r) for r in RUNS], np.random.default_rng(a.seed)
    bodies = [b for b in range(32) if b not in HELD]
    taken = {(r["arm"], r["body"], r["t"]) for d in a.labels.split(",") for r in map(json.loads, open(Path(d) / "labels.jsonl"))}
    cands, sus = [], []
    for run in runs:
        rows, P, first = sense(head, run, bodies, dev, probs=True)
        unsure = (P[..., -1] < 0.5) & (P[..., :UNITS + 1].max(-1) < 0.9)
        for j, b in zip(*np.nonzero(unsure), strict=True):
            cands.append((run, bodies[b], (int(rows[j] - run.off - 1) + 60) // 10 * 10))
        conf, lv = P[..., :UNITS + 1].max(-1), P[..., :UNITS + 1].argmax(-1)
        lv = np.where((P[..., -1] < 0.5) & (conf >= float(head.gate)), lv, -1)
        for j, b in suspects(lv, first):
            sus.append((run, bodies[b], (int(rows[j] - run.off - 1) + 60) // 10 * 10))
    out = []
    for why, pool, k in (("suspect", sus, a.suspect), ("unsure", cands, a.unsure)):
        got = 0
        for j in rng.permutation(len(pool)):
            if got >= k:
                break
            run, b, end = pool[j]
            ts = run.strip(b, end)
            if ts and not any((run.arm, b, t) in taken for t in ts):
                out.append((why, run.arm, b, ts))
                taken |= {(run.arm, b, t) for t in ts}
                got += 1
    out += random_strips(runs, a.random, rng, set(bodies), taken)
    json.dump(out, open(a.out, "w"))
    print(json.dumps({"unsure_ticks": len(cands), "suspect_pains": len(sus), "suspect": sum(x[0] == "suspect" for x in out), "unsure": sum(x[0] == "unsure" for x in out),
                      "random": sum(x[0] == "random" for x in out)}), flush=True)


def read(a):
    import torch

    from couch.agent.squirrel import Health
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    runs = [Run(r) for r in RUNS]
    tels = {r.arm: tel_of(r) for r in runs}
    res, rng = {}, np.random.default_rng(a.seed)
    for spec in a.arms.split(","):
        name, d = spec.split("=")
        head = Health(UNITS).to(dev).eval()
        head.put(torch.load(Path(d) / "health.pt", map_location=dev, weights_only=False)["health"])
        evs, picks = [], []
        for run in runs:
            rows, lv, first = sense(head, run, HELD, dev)
            lost = felt(lv, first)
            for j, b in enumerate(HELD):
                e = events(rows - run.off - 1, lost[:, j], tels[run.arm], b)
                evs.append(e)
                picks.append((run.arm, b, e["pick"]))
        res[name] = summary(evs) | {"per_run": {run.arm: summary(evs[i * len(HELD):(i + 1) * len(HELD)]) for i, run in enumerate(runs)}}
        if name == "health":
            film(name, picks, runs, out, rng)
        print(json.dumps({name: {k: v for k, v in res[name].items() if k != "per_run"}}), flush=True)
    j, c = res.get("health"), res.get("shuffled")
    if j:
        res["passed"] = bool(j["recall"] >= BAR["recall"] and j["recall_water"] >= BAR["recall_water"] and j["precision"] >= BAR["precision"]
                             and j["false_per_body_hour"] <= BAR["false_per_body_hour"] and BAR["units_ratio"][0] <= j["units_ratio"] <= BAR["units_ratio"][1]
                             and (c is None or j["recall"] - c["recall"] >= BAR["control_recall_gap"]))
    res["bar"] = BAR
    (out / "read.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"passed": res.get("passed")}), flush=True)


def live(a):
    from credit_offline import telem_chunks
    out = {}
    for d in a.runs.split(","):
        tel = telem_chunks(d)
        k0, T, n = tel[0], tel[3].shape[0], tel[3].shape[1]
        lost = np.zeros((T, n), np.int16)
        p = Path(d) / "pain.jsonl"
        for e in map(json.loads, open(p)) if p.exists() else []:
            j = e["tick"] - 1 - k0
            if 0 <= j < T:
                lost[j, e["body"]] += e["units"]
        ticks = np.arange(k0, k0 + T)
        evs = [events(ticks, lost[:, b], tel, b) for b in range(n)]
        out[d] = summary(evs)
        print(json.dumps({d: out[d]}), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description="offline instrument: Terra reads the health display's units on consecutive full frames of the agent's own play; a head learns to read them from the frame's tokens")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("label")
    p.add_argument("--out", required=True)
    p.add_argument("--from", dest="old", default="", help="comma-separated label dirs whose strips are asked again")
    p.add_argument("--strips", default="", help="a JSON list of strips from the pick step")
    p.add_argument("--random", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--effort", default="high")
    p.add_argument("--model", default="gpt-6.1-terra")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cap", type=float, default=80)
    q = sub.add_parser("score")
    q.add_argument("--labels", required=True)
    q = sub.add_parser("fit")
    q.add_argument("--labels", required=True)
    q.add_argument("--arm", choices=("health", "shuffled"), required=True)
    q.add_argument("--updates", type=int, default=3000)
    q.add_argument("--batch", type=int, default=256)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--gate-acc", type=float, default=0.99, help="the head counts a reading only at a confidence whose validation accuracy against Terra's readings is at least this")
    q.add_argument("--device", default="cuda:0")
    q.add_argument("--out", required=True)
    q = sub.add_parser("pick")
    q.add_argument("--head", required=True)
    q.add_argument("--labels", required=True, help="comma-separated label dirs whose frames are not asked again")
    q.add_argument("--unsure", type=int, default=300, help="strips around ticks where the head hesitates between units (telemetry-free)")
    q.add_argument("--suspect", type=int, default=0, help="strips around the head's pains that heal again within 3 s - what a confident misread looks like (telemetry-free)")
    q.add_argument("--random", type=int, default=100)
    q.add_argument("--seed", type=int, default=41)
    q.add_argument("--device", default="cuda:0")
    q.add_argument("--out", required=True)
    q = sub.add_parser("read")
    q.add_argument("--arms", required=True, help="name=dir,... with health.pt in each dir")
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--device", default="cuda:0")
    q.add_argument("--out", required=True)
    q = sub.add_parser("live")
    q.add_argument("--runs", required=True, help="comma-separated live run dirs with pain.jsonl and telem/")
    q.add_argument("--out", default="")
    a = ap.parse_args()
    cfg = load("sm64")
    if a.cmd == "live":
        return live(a)
    if a.cmd == "pick":
        return pick(a)
    if a.cmd == "fit":
        return fit(a)
    if a.cmd == "read":
        return read(a)
    if a.cmd == "score":
        rows = [json.loads(x) for d in a.labels.split(",") for x in open(Path(d) / "labels.jsonl")]
        print(json.dumps(score(rows, [Run(r) for r in sorted({x["arm"] for x in rows})])))
        return
    from couch.agent.s2 import S2
    runs = [Run(r) for r in RUNS]
    items = (old_strips(a.old.split(",")) if a.old else []) + ([tuple(x) for x in json.load(open(a.strips))] if a.strips else [])
    taken = {(arm, b, t) for _, arm, b, ts in items for t in ts}
    items += random_strips(runs, a.random, np.random.default_rng(a.seed), set(range(32)) - set(HELD), taken)
    s2 = S2(model=a.model, effort=a.effort, log=Path(a.out) / "s2.jsonl", max_weekly=a.cap, base=BASE, instructions=DEV, timeout=900.0, workers=a.workers)
    print(json.dumps({"weekly_before": s2.weekly, "strips": len(items)}), flush=True)
    rows = []
    try:
        rows = ask(s2, health_prompt(cfg["brief"], cfg["avatar"], K), items, runs, Path(a.out), a.effort)
    finally:
        ok = [r for r in rows if not r.get("missing")]
        print(json.dumps({"weekly_after": s2.meter(), "frames": len(rows), "answered": len(ok), "levels": np.bincount([r["units"] + 1 for r in ok], minlength=UNITS + 2).tolist()}), flush=True)
        s2.close()


if __name__ == "__main__":
    main()
