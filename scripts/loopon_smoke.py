import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_goals as eg
from couch.agent.play import TRACE, frame_at

DOOR = np.array([0.0, -3155.0])
SRC = ["neutral", "plan", "policy", "xp", "try", "notlive"]


def jl(p):
    return [json.loads(x) for x in open(p) if x.strip()] if Path(p).exists() else []


def tile(img, lines):
    img = np.zeros((240, 320, 3), np.uint8) if img is None else cv2.resize(img, (320, 240)).copy()
    cv2.rectangle(img, (0, 0), (320, 14 * len(lines) + 4), (0, 0, 0), -1)
    for k, t in enumerate(lines):
        cv2.putText(img, t, (3, 13 + 14 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
    return img


def main():
    run, sheet_every = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 0
    logs, goals, led, plans = jl(run / "log.jsonl"), jl(run / "goals.jsonl"), jl(run / "ledger.jsonl"), jl(run / "plans.jsonl")
    tr = np.fromfile(run / "trace.bin", TRACE) if (run / "trace.bin").exists() else np.zeros(0, TRACE)
    D = eg.telemetry(run)
    n = D["n"]
    out = {"run": str(run), "ticks": int(D["T"]), "bodies": n, "minutes": logs[-1]["minutes"] if logs else None, "errors": [k for l in logs for k in l if "error" in k],
           "cap_p99_per_minute": [l.get("cap_99") for l in logs], "ftp_p99_per_minute": [l.get("ftp_p99") for l in logs], "plan_ms_p99": [l.get("plan_ms_p99") for l in logs], "replans_per_s": [l.get("replans_per_s") for l in logs]}
    out["trace"] = {"rows": int(len(tr)), "share": {SRC[k]: round(float((tr["src"] == k).mean()), 4) for k in range(6)} if len(tr) else {}, "plan_rows_with_ptick": int(((tr["src"] == 1) & (tr["ptick"] >= 0)).sum())}
    out["ledger_events"] = {}
    for e in led:
        k = f"{e['field']}:{'paid' if e['r'] else 'zero'}"
        out["ledger_events"][k] = out["ledger_events"].get(k, 0) + 1
    out["ledger_first"] = led[:6]
    if plans:
        P = np.array([[p["goal"], p["reward"], p["value"], p["spread"]] for p in plans])
        out["plans"] = {"n": len(plans), "goal_mean": round(float(P[:, 0].mean()), 4), "reward_mean": round(float(P[:, 1].mean()), 6), "value_mean": round(float(P[:, 2].mean()), 4), "value_sd": round(float(P[:, 2].std()), 4), "spread_mean": round(float(P[:, 3].mean()), 4)}
    cmd = [g for g in goals if g["kind"] == "command"]
    ends = [g for g in goals if g["kind"] == "end"]
    out["goals"] = {"commands": len(cmd), "ends": {w: sum(e["why"] == w for e in ends) for w in sorted({e["why"] for e in ends})}, "names": {nm: sum(c["name"] == nm for c in cmd) for nm in sorted({c["name"] for c in cmd})}}
    appr, deliver = [], np.zeros(n, bool)
    for c in cmd:
        e = next((x for x in ends if x["body"] == c["body"] and x["tick"] >= c["tick"]), None)
        if e is None or c["name"] != "Approach the castle door":
            continue
        b, t0, t1 = c["body"], c["tick"], min(e["tick"], D["T"] - 1)
        if D["level"][t0, b] != 16 or t1 <= t0:
            continue
        d = np.hypot(*(D["pos"][t0:t1 + 1, b][:, [0, 2]] - DOOR).T)
        appr.append({"body": b, "start": round(float(d[0]), 1), "end": round(float(d[-1]), 1), "min": round(float(d.min()), 1), "why": e["why"]})
    for b in range(n):
        lv, p = D["level"][:, b], D["pos"][:, b]
        deliver[b] = bool((((lv == 16) & (np.hypot(p[:, 0] - DOOR[0], p[:, 2] - DOOR[1]) < 650) & (p[:, 1] >= 700)) | (lv == 6)).any())
    out["door_approach"] = {"episodes": len(appr), "median_change_u": round(float(np.median([a["end"] - a["start"] for a in appr])), 1) if appr else None, "median_min_minus_start_u": round(float(np.median([a["min"] - a["start"] for a in appr])), 1) if appr else None, "rows": appr[:40]}
    out["delivery_door_band_or_castle"] = deliver.tolist()
    out["telemetry_deaths"] = int(D["dead0"].sum())
    if sheet_every:
        tiles = []
        for t in range(0, D["T"], sheet_every):
            img, tt = frame_at(run, 0, t, slack=5)
            g = [c for c in cmd if c["body"] == 0 and c["tick"] <= t]
            p = [x for x in plans if x["body"] == 0 and x["tick"] <= t][-1:] if plans else []
            src = tr[(tr["body"] == 0) & (tr["tick"] == t)]
            lines = [f"t{t} lvl{D['level'][t, 0]} door {np.hypot(*(D['pos'][t, 0][[0, 2]] - DOOR)):.0f}u", (g[-1]["name"] if g else "no goal")[:40],
                     f"pad from {SRC[int(src['src'][0])] if len(src) else '?'} stick {int(src['pad'][0][0]) if len(src) else -1} btn {''.join(str(int(x)) for x in src['pad'][0][1:]) if len(src) else ''}",
                     f"goal {p[0]['goal']:.3f} r {p[0]['reward']:.4f} V {p[0]['value']:.3f}" if p else ""]
            tiles.append(tile(img, lines))
        rows = [np.concatenate(tiles[j:j + 6] + [np.zeros((240, 320, 3), np.uint8)] * (6 - len(tiles[j:j + 6])), 1) for j in range(0, len(tiles), 6)]
        cv2.imwrite(str(run / "sheet.jpg"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
        out["sheet"] = str(run / "sheet.jpg")
    (run / "smoke.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("ledger_first",)}, indent=1)[:6000])


if __name__ == "__main__":
    main()
