import json
import sys
from pathlib import Path

import cv2
import numpy as np
from m1 import Scored

from couch.configs import load
from couch.memory.replay import LEDGER_KIND, TABLES, Replay, Table
from couch.runtime.main import main
from couch.teacher.guards import OUTCOME, SOURCE, SUCCESS

INSIDE, STAY_MIN, ENTRY_MIN, URL = 6, 15, 30, "http://127.0.0.1:8090"
CROSSING, COMPLETION = LEDGER_KIND.index("crossing"), LEDGER_KIND.index("completion")


def film(run, replay, t0, t1):
    vw = cv2.VideoWriter(str(run / "film.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for i in range(max(0, t0), min(len(replay), t1)):
        vw.write(cv2.imdecode(np.frombuffer(replay.jpeg(i), np.uint8), cv2.IMREAD_COLOR))
    vw.release()


def score(run):
    run, cfg = Path(run), load("sm64")
    hz = cfg["runtime"]["tick_hz"]
    replay = Replay.open(run / "replay", "r")
    n = len(replay)
    tab = {k: Table.open(run / "replay", k, "r").rows for k in TABLES if (run / "replay" / f"{k}.bin").exists()}
    led, att = tab.get("ledger", np.zeros(0, TABLES["ledger"])), tab.get("attempts", np.zeros(0, TABLES["attempts"]))
    tel = np.load(run / "telem.npy")
    level = tel[:, 1].astype(int)
    inside = np.flatnonzero(level == INSIDE)
    cross = led[led["kind"] == CROSSING]
    out = dict(ticks=n, minutes=n / hz / 60, entered_telemetry_t=int(inside[0]) if len(inside) else None)
    out.update(crossings=len(cross), crossing_t=int(cross["t"][0]) if len(cross) else None, verified_entry=False)
    out["instances"] = len(att)
    out["by_source"] = {s: int((att["source"] == i).sum()) for i, s in enumerate(SOURCE)}
    out["by_outcome"] = {o: int((att["outcome"] == i).sum()) for i, o in enumerate(OUTCOME)}
    out["macros_run"] = int(att["macro_run"].sum()) if len(att) else 0
    comp = led[led["kind"] == COMPLETION]
    out["completions"] = {
        s: dict(n=int((comp["success"] == i).sum()), soft=int(((comp["success"] == i) & (comp["soft"] == 1)).sum()))
        for i, s in enumerate(SUCCESS)
    }
    out["root_events"] = int((led["kind"] == LEDGER_KIND.index("root_event")).sum())
    out["life_lost"] = int((led["kind"] == LEDGER_KIND.index("life_lost")).sum())
    if len(cross):
        t, inst = int(cross["t"][0]), int(cross["instance"][0])
        row = att[att["instance"] == inst]
        out["verified_entry"] = bool(t < n and level[min(t, len(level) - 1)] == INSIDE)
        out["entry_minutes"] = t / hz / 60
        out["within_30min"] = t <= ENTRY_MIN * 60 * hz and out["verified_entry"]
        if len(row):
            sid = int(row["schema_id"][0])
            later = att[(att["schema_id"] == sid) & (att["t_start"] > t) & (att["t_start"] <= t + STAY_MIN * 60 * hz)]
            out["reproposals"] = dict(
                n=len(later),
                justified=int((later["justification"] != b"").sum()),
                unjustified=int((later["justification"] == b"").sum()),
                schema_text=row["text"][0].decode(errors="replace"),
            )
            stay = level[t : t + STAY_MIN * 60 * hz]
            out["interior_stay_frac"] = float((stay == INSIDE).mean()) if len(stay) else None
            out["no_unjustified_reproposal"] = out["reproposals"]["unjustified"] == 0
        film(run, replay, t - 300, t + 150)
    elif len(inside):
        film(run, replay, int(inside[0]) - 300, int(inside[0]) + 150)
    log = run / "teacher.log"
    if log.exists():
        rows = []
        for x in log.read_text(errors="replace").splitlines():
            try:
                rows.append(json.loads(x))
            except ValueError:
                pass
        out["teacher"] = {k: sum(r["kind"] == k for r in rows) for k in sorted({r["kind"] for r in rows})}
        out["json_validity"] = sum(r["ok"] for r in rows) / max(1, sum(not r["aborted"] for r in rows))
    (run / "m3_start.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def start(root, k, seed, minutes=ENTRY_MIN + STAY_MIN, url=URL):
    run, cfg = root / f"start{k}", load("sm64")
    hz = cfg["runtime"]["tick_hz"]
    run.mkdir(parents=True, exist_ok=True)
    game = Scored(run / "game", seed)

    def stop(a):
        cr = a.ledger.last("crossing")
        return (cr >= 0 and a.t - cr >= STAY_MIN * 60 * hz) or (cr < 0 and a.t >= ENTRY_MIN * 60 * hz)

    try:
        st = main(run, seed, minutes, url, True, True, game, stop)
    finally:
        np.save(run / "telem.npy", np.array(game.rows))
    (run / "run.json").write_text(json.dumps(st, indent=1, default=float))
    print(f"start {k}: {st}", flush=True)
    return score(run)


def gate(root, n):
    root = Path(root)
    res = [start(root, k, k + 1) for k in range(n)]
    ok = sum(bool(r.get("within_30min")) for r in res)
    rep = sum(bool(r.get("no_unjustified_reproposal", True)) for r in res if r.get("within_30min"))
    out = dict(starts=res, entries_within_30min=f"{ok}/{n}", no_reproposal=f"{rep}/{ok}", gate=ok >= 4 and rep == ok)
    (root / "m3.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "starts"}, indent=1))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "score":
        print(json.dumps(score(sys.argv[2]), indent=1, default=float))
    else:
        gate(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5)
