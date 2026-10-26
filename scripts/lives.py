import argparse
import glob
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent.hud import FIELDS, SLOTS, Reader, digits, fit, sheet, split, value
from couch.agent.s2 import S2
from couch.configs import load
import senses

PER = 8


def decode(b):
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def store(run):
    n, count, tick, _, _, dark = senses.store(Path(run) / "store")
    return n, count, tick, dark


def episodes(run, i):
    for f in sorted(glob.glob(f"{run}/episodes/e{i:02d}_*.npz")):
        with np.load(f, allow_pickle=True) as z:
            yield f, {k: z[k] for k in ("tick", "jpg", "off", "film_tick", "film_jpg", "film_off") if k in z.files}


def filmed(run, n):
    return [i for i in range(n) if any(len(z.get("film_tick", ())) for _, z in episodes(run, i))]


def pool(runs, seed, n_train, n_test):
    rng, rows = np.random.default_rng(seed), {"train": [], "test": []}
    for run in runs:
        n, count, tick, dark = store(run)
        test = set(filmed(run, n))
        light = ~dark
        for i in range(n):
            ok = set(int(t) for t in tick[light[:, i], i] if t % 10 == 0)
            for f, z in episodes(run, i):
                for j, t in enumerate(z["tick"]):
                    if int(t) in ok:
                        rows["test" if i in test else "train"].append((str(run), i, int(t), f, j))
    out = {}
    for part, k in (("train", n_train), ("test", n_test)):
        r = rows[part]
        out[part] = [r[j] for j in sorted(rng.choice(len(r), min(k, len(r)), replace=False))]
    return out, {p: len(v) for p, v in rows.items()}


def jpgs(picks):
    out, cache = [], {}
    for run, i, t, f, j in picks:
        if f not in cache:
            with np.load(f, allow_pickle=True) as z:
                cache = {f: (z["jpg"], z["off"])}
        jp, off = cache[f]
        out.append(jp[off[j]:off[j + 1]].tobytes())
    return out


def label(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    picks, sizes = pool(a.runs, a.seed, a.train, a.test)
    items = [("train",) + p for p in picks["train"]] + [("test",) + p for p in picks["test"]]
    blobs = jpgs([p[1:] for p in items])
    np.savez(out / "frames.npz", jpg=np.frombuffer(b"".join(blobs), np.uint8), off=np.cumsum([0] + [len(b) for b in blobs]),
             meta=np.array(json.dumps([{"part": p, "run": r, "env": i, "tick": t} for p, r, i, t, _, _ in items])))
    rng = np.random.default_rng(a.seed + 1)
    order = list(rng.permutation(len(items)))
    again = list(rng.choice(len(items), int(round(a.double * len(items))), replace=False))
    sheets = [order[s:s + PER] for s in range(0, len(order), PER)]
    twice = [list(rng.permutation(again))[s:s + PER] for s in range(0, len(again), PER)]
    s2 = S2(model=a.model, effort=a.effort, workers=a.workers, limit=a.workers, timeout=180.0, log=str(out / "raw.jsonl"), max_weekly=99)
    w0 = s2.weekly
    if w0 is None:
        raise SystemExit("the Codex weekly meter cannot be read")
    s2.max_weekly = w0 + a.budget
    prompt = load("sm64")["hud_prompt"]
    print(json.dumps({"pool": sizes, "train": len(picks["train"]), "test": len(picks["test"]), "sheets": len(sheets), "double_sheets": len(twice), "weekly_start": w0}), flush=True)

    def ask(k, idx, rep):
        if (s2.weekly or 0) >= s2.max_weekly:
            return []
        f = s2.ask(prompt.format(n=len(idx)), [np.asarray(sheet([decode(blobs[j]) for j in idx]))], key=f"lives:{rep}:{k}")
        ans = f.result()
        rows = []
        for o in ans if isinstance(ans, list) else []:
            try:
                q = int(o.get("frame", 0)) - 1
            except (TypeError, ValueError, AttributeError):
                continue
            if 0 <= q < len(idx):
                v = o.get("lives")
                rows.append({"item": int(idx[q]), "rep": rep, "lives": v if type(v) is int and v >= 0 else None, "black": o.get("black"), "hud": o.get("hud")})
        return rows

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex, open(out / "labels.jsonl", "w") as fh:
        jobs = [(k, idx, 0) for k, idx in enumerate(sheets)] + [(k, idx, 1) for k, idx in enumerate(twice)]
        futs = [ex.submit(ask, *jobs[j]) for j in rng.permutation(len(jobs))]
        for f in futs:
            for r in f.result():
                fh.write(json.dumps(r) + "\n")
    s2.meter()
    print(json.dumps({"calls": s2.count, "fails": s2.fails, "weekly_end": s2.weekly, "minutes": round((time.time() - t0) / 60, 1)}), flush=True)
    s2.close()


def data(out):
    z = np.load(Path(out) / "frames.npz")
    meta = json.loads(str(z["meta"]))
    labs = {}
    for r in map(json.loads, open(Path(out) / "labels.jsonl")):
        labs.setdefault(r["item"], {})[r["rep"]] = r
    return z, meta, labs


def targets(vals):
    T = {k: np.full((len(vals), SLOTS[k]) if k in SLOTS else (len(vals), 4) if k == "shown" else len(vals), -1, np.int64) for k in FIELDS}
    T["lives"] = np.array([digits(v, 2) for v in vals], np.int64)
    return T


def read(head, X, dev, bs=256):
    out = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            p = split(head(torch.as_tensor(np.ascontiguousarray(X[s:s + bs]), device=dev)))
            out += [value(d) for d in p["lives"].argmax(-1).cpu().numpy()]
    return np.array(out)


def train(a):
    out, dev = Path(a.out), torch.device(a.device)
    z, meta, labs = data(out)
    have = [j for j in range(len(meta)) if 0 in labs.get(j, {})]
    tr = [j for j in have if meta[j]["part"] == "train"]
    te = [j for j in have if meta[j]["part"] == "test"]
    img = lambda js: np.stack([decode(z["jpg"][z["off"][j]:z["off"][j + 1]].tobytes()) for j in js])
    v = lambda js: [labs[j][0]["lives"] for j in js]
    sol = lambda js: np.array([-1 if x is None else x for x in v(js)])
    net = fit(img(tr), targets(v(tr)), steps=a.steps, device=dev, seed=0)
    torch.save(net | {"trained_on": f"{len(tr)} Sol labels of own frames from {sorted(set(meta[j]['run'] for j in tr))}, bodies not filmed", "fields": "lives only"}, out / "lives_head.pt")
    head = Reader(out / "lives_head.pt", dev).head
    v8 = Reader(a.reader, dev).head
    X = img(te)
    y, new, old = sol(te), read(head, X, dev), read(v8, X, dev)
    both = [j for j in have if 1 in labs[j]]
    agree = float(np.mean([labs[j][0]["lives"] == labs[j][1]["lives"] for j in both])) if both else None
    per = {int(k): {"n": int((y == k).sum()), "new": round(float((new[y == k] == k).mean()), 4), "reader_v8": round(float((old[y == k] == k).mean()), 4)} for k in np.unique(y)}
    res = {"train_labels": len(tr), "test_labels": len(te), "test_bodies": sorted({f"{Path(meta[j]['run']).parent.name}/{Path(meta[j]['run']).name}:{meta[j]['env']}" for j in te}),
           "accuracy_new": round(float((new == y).mean()), 4), "accuracy_reader_v8": round(float((old == y).mean()), 4),
           "accuracy_new_shown": round(float((new[y >= 0] == y[y >= 0]).mean()), 4), "accuracy_reader_v8_shown": round(float((old[y >= 0] == y[y >= 0]).mean()), 4),
           "by_sol_value": per, "sol_self_agreement": round(agree, 4) if agree is not None else None, "double_labelled": len(both),
           "train_values": {int(k): int(c) for k, c in zip(*np.unique(sol(tr), return_counts=True))}}
    (out / "accuracy.json").write_text(json.dumps(res, indent=1))
    rng = np.random.default_rng(0)
    pick = [te[j] for j in rng.choice(len(te), min(16, len(te)), replace=False)] + [te[j] for j in np.flatnonzero(new != y)[:8]]
    sheet([decode(z["jpg"][z["off"][j]:z["off"][j + 1]].tobytes()) for j in pick]).save(out / "test_sheet.jpg", quality=85)
    (out / "test_sheet.json").write_text(json.dumps([{"tile": k + 1, "sol": labs[j][0]["lives"], "new": int(new[te.index(j)]), "reader_v8": int(old[te.index(j)]), "body": meta[j]["env"], "tick": meta[j]["tick"]} for k, j in enumerate(pick)]))
    print(json.dumps(res), flush=True)


def rescore(a):
    out, dev = Path(a.out), torch.device(a.device)
    head = Reader(out / "lives_head.pt", dev).head
    cols = {}
    for run in a.runs:
        n, count, tick, dk = store(run)
        cols[str(run)] = {}
        for i in filmed(run, n):
            col = np.full(len(count), -1, np.int64)
            row = {int(t): r for r, t in enumerate(tick[:, i])}
            for _, z in episodes(run, i):
                ft = z.get("film_tick", np.zeros(0, int))
                for s in range(0, len(ft), 512):
                    js = [j for j in range(s, min(s + 512, len(ft))) if int(ft[j]) in row]
                    X = np.stack([decode(z["film_jpg"][z["film_off"][j]:z["film_off"][j + 1]].tobytes()) for j in js]) if js else None
                    if X is not None:
                        col[[row[int(ft[j])] for j in js]] = read(head, X, dev)
            col[dk[:, i]] = -1
            cols[str(run)][i] = col
            print(json.dumps({"run": str(run), "body": i, "rows": int(len(col)), "read": int((col >= 0).sum())}), flush=True)
    res = {}
    for name, lv in (("reader_v8", {r: {i: None for i in v} for r, v in cols.items()}), ("new", cols)):
        o, sheets = senses.score(a.runs, a.c, None, lives=lv)
        res[name] = {k: o[k] for k in ("body_hours", "death_recall_health", "death_recall_exit", "death_precision", "deaths_paid_as_arrivals", "arrival_recall", "arrival_precision")} | {
            "deaths": {k: v for k, v in o["counts"].items() if k.startswith("deaths_") or k.startswith("own_deaths")}}
        if name == "new":
            senses.film(sheets["deaths"], out / "deaths_sheet.jpg")
            if sheets.get("false_deaths"):
                senses.film(sheets["false_deaths"], out / "false_deaths_sheet.jpg")
    (out / "rescore.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


def main():
    p = argparse.ArgumentParser(description="Q2 C0'-b: a fresh lives head from Sol labels of own frames, split by body; held-out accuracy; the death rule rescored with it")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("label", "train", "rescore"):
        q = sub.add_parser(name)
        q.add_argument("runs", nargs="*")
        q.add_argument("--out", required=True)
        q.add_argument("--device", default="cuda:1")
    sub.choices["label"].add_argument("--train", type=int, default=6000)
    sub.choices["label"].add_argument("--test", type=int, default=1200)
    sub.choices["label"].add_argument("--double", type=float, default=0.08)
    sub.choices["label"].add_argument("--seed", type=int, default=0)
    sub.choices["label"].add_argument("--budget", type=float, default=1.0)
    sub.choices["label"].add_argument("--model", default="gpt-6.1-sol")
    sub.choices["label"].add_argument("--effort", default="low")
    sub.choices["label"].add_argument("--workers", type=int, default=12)
    sub.choices["train"].add_argument("--steps", type=int, default=6000)
    sub.choices["train"].add_argument("--reader", default="/home/yezus/agent/runs/k1/hud/reader_v8.pt")
    sub.choices["rescore"].add_argument("--c", type=float, default=0.1252)
    a = p.parse_args()
    {"label": label, "train": train, "rescore": rescore}[a.cmd](a)


if __name__ == "__main__":
    main()
