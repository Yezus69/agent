import argparse
import collections
import json
import sys
import time
from concurrent.futures import wait
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.play import frame_at
from couch.agent.player import BASE, hands_schema, parse
from couch.agent.s2 import QUIET, S2, Slots
from couch.agent.two import CALLS, EFFORT, SPACE, hint_buttons

BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")


def jl(p):
    return [json.loads(x) for x in open(p) if x.strip()] if Path(p).exists() else []


def sample(runs, n, film, seed):
    out = []
    for run in runs:
        d = Path(run) / "two"
        prompts = {r["key"]: r["text"] for r in jl(d / "prompts.jsonl")}
        asks = {(r["body"], r["t"]): r for r in jl(d / "asks.jsonl")}
        for r in jl(d / "answers.jsonl"):
            a = parse(r.get("answer"), (240, 320))
            key = f"play:{r['body']}:{r['asked']}"
            if a is None or r["body"] >= film or key not in prompts or (r["body"], r["asked"]) not in asks:
                continue
            out.append({"run": str(run), "body": r["body"], "t": r["asked"], "ticks": asks[(r["body"], r["asked"])]["ticks"], "text": prompts[key], "sol": a, "sol_secs": r["secs"]})
    rng = np.random.default_rng(seed)
    return [out[j] for j in sorted(rng.permutation(len(out))[:n])]


def frames(s):
    got = [frame_at(s["run"], s["body"], k, 0) for k in s["ticks"]]
    if any(f is None or t != k for (f, t), k in zip(got, s["ticks"])):
        return None
    return [f for f, _ in got]


def sheet(pairs, path, k=12, seed=0):
    pick = [pairs[j] for j in sorted(np.random.default_rng(seed).permutation(len(pairs))[:k])]
    tiles = []
    for p in pick:
        im = np.ascontiguousarray(p["now"][..., ::-1]).copy()
        for who, a, col in (("sol", p["sol"], (0, 0, 255)), ("other", p["other"], (255, 120, 0))):
            if a is None:
                continue
            if a["kind"] == "point":
                cv2.circle(im, (int(a["x"]), int(a["y"])), 7, col, 2)
            else:
                cv2.putText(im, f"{who} edge {a['edge']}", (4, 230 if who == "sol" else 214), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
        big = cv2.resize(im, (640, 480), interpolation=cv2.INTER_NEAREST)
        cap = np.full((44, 640, 3), 255, np.uint8)
        cv2.putText(cap, f"sol (red): {p['sol']['target'][:60]}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1)
        cv2.putText(cap, f"other (blue): {(p['other'] or {}).get('target', 'failed')[:60]}", (4, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 100, 0), 1)
        tiles.append(np.concatenate([cap, big], 0))
    rows = [np.concatenate(tiles[j:j + 2] + [np.full_like(tiles[0], 255)] * (2 - len(tiles[j:j + 2])), 1) for j in range(0, len(tiles), 2)]
    cv2.imwrite(str(path), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return [{"run": p["run"], "body": p["body"], "t": p["t"], "sol": p["sol"]["target"], "other": (p["other"] or {}).get("target")} for p in pick]


def main():
    ap = argparse.ArgumentParser(description="Replay recorded thinker prompts (the same text and the same 4 frames, from filmed bodies) to another model and compare its answers with the recorded ones")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--film", type=int, default=4, help="bodies below this index were filmed every tick, so their NOW frame is exact")
    ap.add_argument("--points", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    S = sample(a.runs, a.n * 2, a.film, a.seed)
    S = [s | {"frames": f} for s in S if (f := frames(s)) is not None][:a.n]
    s2 = S2(model=a.model, effort=EFFORT, workers=CALLS + 2, timeout=90.0, log=str(out / "s2_raw.jsonl"), max_weekly=99, base=BASE, instructions=QUIET)
    w0 = s2.weekly
    if w0 is None:
        raise SystemExit("the Codex weekly meter cannot be read")
    s2.max_weekly = w0 + a.points
    schema, slots, futs, t0 = hands_schema(hint_buttons(BUTTONS)), Slots(CALLS), [], time.time()
    for s in S:
        while (slot := slots.take()) is None:
            time.sleep(0.2)
        f = s2.ask(s["text"], s["frames"], schema=schema, effort=EFFORT, key=f"replay:{s['body']}:{s['t']}", scale=2, model=a.model, timeout=90.0)
        f.add_done_callback(lambda _, x=slot: slots.give(x))
        futs.append(f)
        time.sleep(SPACE)
    wait(futs)
    w1 = s2.meter()
    s2.close()
    raw = jl(out / "s2_raw.jsonl")
    secs = {r["key"]: r for r in raw}
    pairs, dist = [], []
    for s, f in zip(S, futs):
        try:
            other = parse(f.result(), (240, 320))
        except Exception:
            other = None
        pairs.append({"run": s["run"], "body": s["body"], "t": s["t"], "now": s["frames"][-1], "sol": s["sol"], "other": other, "secs": secs.get(f"replay:{s['body']}:{s['t']}", {}).get("secs"), "sol_secs": s["sol_secs"]})
        if other is not None and other["kind"] == "point" and s["sol"]["kind"] == "point":
            dist.append(float(np.hypot(other["x"] - s["sol"]["x"], other["y"] - s["sol"]["y"])))
    ok = [p for p in pairs if p["other"] is not None]
    pct = lambda x, q: [round(float(v), 2) for v in np.percentile(x, q)] if len(x) else None
    res = {"model": a.model, "n": len(pairs), "answered": len(ok), "failed": len(pairs) - len(ok), "statuses": dict(collections.Counter(r["status"][:24] for r in raw)),
           "secs_p50_p90": pct([p["secs"] for p in pairs if p["secs"] is not None], [50, 90]), "sol_secs_p50_p90": pct([p["sol_secs"] for p in pairs], [50, 90]),
           "point_share": round(sum(p["other"]["kind"] == "point" for p in ok) / max(len(ok), 1), 3), "sol_point_share": round(sum(p["sol"]["kind"] == "point" for p in pairs) / max(len(pairs), 1), 3),
           "same_kind": round(sum(p["other"]["kind"] == p["sol"]["kind"] for p in ok) / max(len(ok), 1), 3), "both_points": len(dist), "point_distance_px_p25_p50_p75": pct(dist, [25, 50, 75]),
           "within_24px": round(float(np.mean(np.array(dist) <= 24)), 3) if dist else None, "same_edge": sum(p["other"]["kind"] == p["sol"]["kind"] == "edge" and p["other"]["edge"] == p["sol"]["edge"] for p in ok),
           "meter": [w0, w1], "elapsed_s": round(time.time() - t0, 1)}
    res["sheet"] = sheet(ok, out / "pairs_sheet.jpg") if ok else []
    (out / "replay.json").write_text(json.dumps(res, indent=1))
    (out / "pairs.jsonl").write_text("".join(json.dumps({k: v for k, v in p.items() if k != "now"}) + "\n" for p in pairs))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
