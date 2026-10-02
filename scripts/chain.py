import argparse
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from couch.agent.chain import Judge, Labeller, author, fit_judge, read_brief, unjpg


def write_chain(a):
    from couch.agent.s2 import S2

    brief = read_brief(a.brief)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    s2 = S2(model=a.model, log=str(Path(a.out).with_suffix(".s2.jsonl")), timeout=900)
    try:
        c = author(s2, brief, a.taken, a.notes, effort=a.effort, timeout=900)
    finally:
        s2.close()
    if c is None:
        raise SystemExit("System 2 wrote no valid chain")
    Path(a.out).write_text(json.dumps(c, indent=1))
    print(json.dumps(c, indent=1))


def coins(target):
    m = re.match(r"c(-?\d+)", str(target))
    return int(m.group(1)) if m else -1


def pick(runs, n, seed, events):
    rng = np.random.default_rng(seed)
    pool, ev = [], []
    for f in [f for r in runs for f in sorted(glob.glob(f"{r}/episodes/e*_*.npz"))]:
        z = np.load(f)
        s, t, g = z["scene"], z["tick"], z["target"]
        for i in np.flatnonzero(s == "course"):
            if i >= 2 and t[i - 2] == t[i] - 20:
                pool.append((f, int(i), int(t[i])))
                if coins(g[i]) > coins(g[i - 1]) >= 0:
                    ev.append(len(pool) - 1)
    k = min(len(ev), int(n * events))
    a = rng.choice(ev, k, replace=False).tolist() if k else []
    rest = np.setdiff1d(np.arange(len(pool)), a)
    b = rng.choice(rest, n - k, replace=False).tolist()
    print(json.dumps({"course_frames": len(pool), "coin_rises": len(ev), "events": k, "random": n - k}), flush=True)
    return [pool[i] + ("event",) for i in a] + [pool[i] + ("random",) for i in b]


def label(a):
    import torch

    from couch.agent.s2 import S2
    from couch.agent.signals import Eyes

    chain = json.loads(Path(a.chain).read_text())
    conds = [(q["text"], q["kind"]) for q in chain["conditions"] if q["kind"] != "counter"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lab = Labeller(S2(log=str(out / "s2.jsonl")), out / "store", read_brief(a.brief), rate=a.rate, wait=5.0, every=60.0)
    done = {s["src"] for s in lab.store}
    todo = [p for p in pick(a.runs, a.n, a.seed, a.events) if f"{p[0]}:{p[2]}" not in done]
    now, before = [], []
    for f in sorted({p[0] for p in todo}):
        z = np.load(f)
        jp, off = z["jpg"], z["off"]
        for p in todo:
            if p[0] == f:
                now.append(unjpg(jp[off[p[1]]:off[p[1] + 1]].tobytes()))
                before.append(unjpg(jp[off[p[1] - 2]:off[p[1] - 1]].tobytes()))
    todo = [p for f in sorted({p[0] for p in todo}) for p in todo if p[0] == f]
    eyes = Eyes(torch.device("cuda"), (240, 320), batch_size=64)
    enc = lambda X: torch.cat([eyes(np.ascontiguousarray(X[s:s + 64]))[0].cpu() for s in range(0, len(X), 64)]).numpy() if len(X) else np.zeros((0, 300, 768), np.float16)
    cur, prev = enc(np.stack(now)) if now else None, enc(np.stack(before)) if before else None
    del eyes
    torch.cuda.empty_cache()
    order, t0, last = list(range(len(todo))), time.time(), 0.0
    while order or lab.busy():
        with lab.lock:
            room = 16 - len(lab.q["random"]) - len(lab.q["event"])
        for _ in range(max(0, room)):
            if order:
                k = order.pop(0)
                f, i, tick, why = todo[k]
                lab.offer(0, tick, now[k], cur[k], prev[k], why, conds, before[k], f"{f}:{tick}")
        lab.flush = not order
        if time.time() - last > 60:
            last = time.time()
            print(json.dumps({"min": round((last - t0) / 60, 1), "left": len(order), "labelled": len(lab.store), "calls": lab.calls, "inflight": len(lab.jobs),
                              "pos": {t[:32]: lab.positives(t) for t, _ in conds}, "look_confirm": {t[:32]: lab.conf.get(t) for t, _ in conds}}), flush=True)
        time.sleep(1)
    lab.close()
    lab.s2.close()
    rep = {"labelled": len(lab.store), "minutes": round((time.time() - t0) / 60, 1), "calls": lab.calls,
           "conds": [{"text": t, "kind": kd, "pos": lab.positives(t), "neg": sum(s["lab"].get(t) == 0 for s in lab.store), "unknown": sum(s["lab"].get(t, -1) == -1 for s in lab.store),
                      "look_confirmed": lab.conf.get(t)} for t, kd in conds]}
    (out / "label_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)


def fit(a):
    import torch

    lab = Labeller(cap=10 ** 6)
    for st in a.store.split(","):
        lab.load(st)
    chain = json.loads(Path(a.chain).read_text()) if a.chain else None
    texts = [q["text"] for q in chain["conditions"] if q["kind"] != "counter"] if chain else list(lab.kinds)
    kinds = [lab.kinds.get(t, "frame") for t in texts]
    cur, prev, y, groups = lab.tensors(texts, "cuda")
    t0 = time.time()
    v = fit_judge(cur, prev, y, texts, kinds, groups, steps=a.steps, device="cuda", seed=a.seed)
    torch.cuda.synchronize()
    secs = time.time() - t0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(v, a.out)
    print(json.dumps({"samples": len(y), "secs": round(secs, 1), "held_groups": len(v["held"]), "report": v["report"]}, indent=1))


def sheet(a, per=6, w=320, h=240):
    import torch

    lab = Labeller()
    lab.load(a.store)
    v = torch.load(a.judge, map_location="cpu", weights_only=False)
    j = Judge.load(v, "cuda")
    cur, prev, y, groups = lab.tensors(j.texts, "cuda")
    with torch.no_grad():
        P = torch.cat([torch.sigmoid(j(cur[s:s + 256], prev[s:s + 256]).float()) for s in range(0, len(y), 256)]).cpu().numpy()
    held = np.isin(groups, v["held"])
    rng = np.random.default_rng(0)
    blocks = []
    for k, t in enumerate(j.texts):
        pos = np.flatnonzero(y[:, k] == 1)
        top = [q for q in np.argsort(-P[:, k]) if y[q, k] != 1][:per]
        blocks.append((f"{k + 1}. [{j.kinds[k]}] {t}   thr={j.thr[k]:.3f}   labelled +{len(pos)} -{int((y[:, k] == 0).sum())}   row 1: random labelled positives; row 2: head's top non-positives",
                       [rng.choice(pos, min(per, len(pos)), replace=False).tolist(), top], k))
    img = Image.new("RGB", (per * w, sum(18 + 2 * (h + 14) for _ in blocks)), (0, 0, 0))
    d = ImageDraw.Draw(img)
    y0 = 0
    for title, rows, k in blocks:
        d.text((4, y0 + 3), title, fill=(255, 255, 255))
        y0 += 18
        for row in rows:
            for c, q in enumerate(row):
                s = lab.store[q]
                now, before = unjpg(s["jpg"]), unjpg(s["bjpg"])
                if j.kinds[k] == "clip" and before is not None:
                    tile = Image.new("RGB", (w, h))
                    tile.paste(Image.fromarray(before).resize((w // 2, h // 2)), (0, h // 4))
                    tile.paste(Image.fromarray(now).resize((w // 2, h // 2)), (w // 2, h // 4))
                else:
                    tile = Image.fromarray(now).resize((w, h))
                img.paste(tile, (c * w, y0 + 14))
                d.text((c * w + 3, y0 + 1), f"p={P[q, k]:.2f} y={y[q, k]} {'HELD' if held[q] else 'train'} {s['why']}", fill=(255, 255, 0))
            y0 += h + 14
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    img.save(a.out)
    print(a.out)


def look(a, w=320, h=240):
    chains = [json.loads(x) for x in open(Path(a.run) / "chains.jsonl")]
    ev = []
    for f in sorted(glob.glob(f"{a.run}/episodes/e*_*.npz")):
        z = np.load(f)
        k = np.array([int(m.group(1)) if (m := re.search(r"k(\d+)$", str(g))) else 0 for g in z["target"]])
        for i in np.flatnonzero(k[1:] > k[:-1]) + 1:
            ev.append((int(k[i]), f, int(i)))
    ev.sort(key=lambda e: -e[0])
    rng = np.random.default_rng(0)
    by = {}
    for e in ev:
        by.setdefault(e[0], []).append(e)
    rows = [x for k in sorted(by, reverse=True) for x in [by[k][j] for j in rng.permutation(len(by[k]))[:a.per]]][:a.rows]
    img = Image.new("RGB", (3 * w, max(len(rows), 1) * (h + 14)), (0, 0, 0))
    d = ImageDraw.Draw(img)
    conds = chains[-1]["conditions"]
    for r, (k, f, i) in enumerate(rows):
        z = np.load(f)
        jp, off = z["jpg"], z["off"]
        for c, j in enumerate((i - 2, i - 1, i)):
            if j >= 0:
                img.paste(Image.fromarray(unjpg(jp[off[j]:off[j + 1]].tobytes())).resize((w, h)), (c * w, r * (h + 14) + 14))
        d.text((3, r * (h + 14) + 1), f"stage {k} reached: {conds[k - 1]['text'] if k - 1 < len(conds) else '?'}   {Path(f).stem} tick {int(z['tick'][i])}", fill=(255, 255, 0))
    img.save(a.out)
    print(json.dumps({"events": {int(k): len(v) for k, v in sorted(by.items())}, "shown": len(rows), "out": a.out}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("author")
    s.add_argument("--out", required=True)
    s.add_argument("--brief", default="couch/configs/sm64.yaml")
    s.add_argument("--taken", nargs="*", default=[])
    s.add_argument("--notes", default="")
    s.add_argument("--effort", default="medium")
    s.add_argument("--model", default="gpt-6-luna")
    s = sub.add_parser("label")
    s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--chain", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=800)
    s.add_argument("--events", type=float, default=0.25, help="fraction of frames taken where the agent's own coin reading rose (the runtime's event samples)")
    s.add_argument("--rate", type=int, default=120)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--brief", default="couch/configs/sm64.yaml")
    s = sub.add_parser("fit")
    s.add_argument("--store", required=True)
    s.add_argument("--chain")
    s.add_argument("--out", required=True)
    s.add_argument("--steps", type=int)
    s.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("sheet")
    s.add_argument("--store", required=True)
    s.add_argument("--judge", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("look")
    s.add_argument("--run", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--per", type=int, default=4)
    s.add_argument("--rows", type=int, default=16)
    a = ap.parse_args()
    {"author": write_chain, "label": label, "fit": fit, "sheet": sheet, "look": look}[a.cmd](a)
