import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from one import Places


def names_of(run):
    judge = {}
    for line in open(run / "judge.jsonl"):
        if line.strip():
            j = json.loads(line)
            judge[j["key"]] = j
    out = []
    for line in open(run / "s2.jsonl"):
        if not line.strip():
            continue
        r = json.loads(line)
        ans, j = r.get("answer") or {}, judge.get(r.get("key"))
        if not ans or j is None or not j.get("tk"):
            continue
        frames = sorted([f for f in ans.get("frames", []) if isinstance(f, dict) and "n" in f and "progress" in f and "place" in f], key=lambda f: f["n"])
        if len(frames) != len(j["tk"]):
            continue
        for f, tick in zip(frames, j["tk"]):
            out.append((int(j["body"]), int(tick) + int(j.get("row_off", 0)), Places.key(f["place"])))
    return out


def overlap(book, rare, cut=0.6):
    mapped = [(set(k.split()), j) for k, j in book.map.items()]
    for k in rare:
        w = set(k.split())
        best, bj = 0.0, -1
        for m, j in mapped:
            s = len(w & m) / max(len(w | m), 1)
            if s > best:
                best, bj = s, j
        if best >= cut:
            book.map[k] = bj


def main():
    ap = argparse.ArgumentParser(description="Terra's own canonical places for the place names it gave in its reviews, and place labels for recorded replays")
    ap.add_argument("--runs", nargs="+", required=True, help="run directories with judge.jsonl, s2.jsonl and learner_replay.npz")
    ap.add_argument("--out", required=True, help="directory for places.json and pl_<k>.npy (one per run, in order)")
    ap.add_argument("--first", type=int, default=1200, help="most frequent names that build the canonical list, sequentially")
    ap.add_argument("--batch", type=int, default=400)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default="gpt-6.1-terra")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--cap", type=float, default=98.0)
    a = ap.parse_args()
    from couch.agent.s2 import S2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [Path(r) for r in a.runs]
    seen = [names_of(r) for r in runs]
    count = Counter(k for rows in seen for _, _, k in rows if k)
    order = [k for k, _ in count.most_common()]
    print(json.dumps({"named_frames": sum(count.values()), "distinct": len(order), "per_run": [len(r) for r in seen]}), flush=True)
    book = Places(out)
    s2 = S2(model=a.model, effort=a.effort, log=out / "s2.jsonl", max_weekly=a.cap, timeout=600.0, workers=a.workers)
    print(json.dumps({"meter_start": s2.meter()}), flush=True)
    for b in range(0, min(a.first, len(order)), a.batch):
        names = order[b:b + a.batch]
        ans = s2.ask(book.prompt(names), [], schema=Places.SCHEMA, key=f"canon{b // a.batch}").result()
        n = book.apply(ans)
        print(json.dumps({"canon_batch": b // a.batch, "names": len(names), "mapped": n, "canon": len(book.canon)}), flush=True)
    rest = [k for k in order[a.first:] if count[k] >= 2 and k not in book.map]
    batches = [rest[b:b + a.batch] for b in range(0, len(rest), a.batch)]
    with ThreadPoolExecutor(a.workers) as pool:
        futs = [pool.submit(lambda nm, k=k: s2.ask(book.prompt(nm, fixed=True), [], schema=Places.SCHEMA, key=f"map{k:03d}").result(), nm) for k, nm in enumerate(batches)]
        answers = [f.result() for f in futs]
    canon = list(book.canon)
    for ans in answers:
        if ans:
            book.apply({"canon": canon, "map": ans.get("map") or []})
    overlap(book, [k for k in order if k not in book.map])
    book.save()
    cover = sum(count[k] for k in book.map) / max(sum(count.values()), 1)
    print(json.dumps({"canon": len(book.canon), "mapped_names": len(book.map), "frame_coverage": round(cover, 4), "meter_end": s2.meter()}), flush=True)
    s2.close()
    for k, (r, rows) in enumerate(zip(runs, seen)):
        z = np.load(r / "learner_replay.npz")
        t, c, nb = int(z["t"]), z["lid"].shape[0], z["lid"].shape[1]
        pl = np.full((c, nb), -1, np.int16)
        hit = 0
        for body, row, name in rows:
            j = book.map.get(name, -1)
            if j >= 0 and t - c <= row < t and body < nb:
                pl[row % c, body] = j
                hit += 1
        np.save(out / f"pl_{k}.npy", pl)
        print(json.dumps({"run": str(r), "labelled_rows": hit, "of_named": len(rows)}), flush=True)


if __name__ == "__main__":
    main()
