import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.adapter.fleet import TELEMS
from couch.adapter.sm64 import BUTTONS, Sm64
from couch.agent.mind import Mind
from couch.agent.choose import Chooser

READER = "/home/yezus/agent/runs/core/senses/reader.pt"


def vec(stick, held):
    a = np.zeros(15, np.int64)
    a[0] = stick
    for b in held:
        a[1 + BUTTONS.index(b)] = 2
    return a


class Film:
    def __init__(self, path, fps=20):
        self.w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 480))

    def add(self, rgb, info, text):
        f = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_NEAREST)
        body = info.get("body")
        if body is not None and body.seen:
            cv2.rectangle(f, (int(body.feet[0] * 2 - body.h * 0.6), int((body.feet[1] - body.h) * 2)), (int(body.feet[0] * 2 + body.h * 0.6), int(body.feet[1] * 2)), (255, 0, 255), 1)
        if "p" in info:
            p, b = info["p"], info["base"]
            cv2.drawMarker(f, (int(p[0] * 2), int(p[1] * 2)), (255, 255, 0), cv2.MARKER_CROSS, 18, 2)
            cv2.circle(f, (int(b[0] * 2), int(b[1] * 2)), 6, (0, 255, 255), 2)
        cv2.putText(f, text, (8, 472), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(f, text, (8, 472), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        self.w.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))

    def close(self):
        self.w.release()


def choice(path, rgb, info, dbg):
    f = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    mob = cv2.resize(dbg["mob"].astype(np.float32), (640, 480), interpolation=cv2.INTER_NEAREST)
    f[mob < 0.5] = 0.5 * f[mob < 0.5] + 0.5 * np.array([255, 0, 0])
    heat = cv2.resize(np.clip(dbg["want"] / 2.5, 0, 1).astype(np.float32), (640, 480), interpolation=cv2.INTER_NEAREST)
    hm = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[:, :, ::-1].astype(np.float32)
    f = np.concatenate([f, 0.35 * f + 0.65 * hm], 1).astype(np.uint8)
    i, j = dbg["pick"]
    cv2.drawMarker(f, (j * 16 + 8, i * 16 + 8), (255, 255, 0), cv2.MARKER_CROSS, 22, 2)
    for w, sc, (x0, y0, x1, y1) in dbg["said"]:
        cv2.rectangle(f, (640 + x0 * 2, y0 * 2), (640 + x1 * 2, y1 * 2), (255, 255, 255), 1)
        cv2.putText(f, f"{w} {sc}", (640 + x0 * 2 + 2, y0 * 2 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    txt = f"t{info['t']} score {info['score']:.2f} p {dbg['parts'][0]:.2f} val {dbg['parts'][1]:.2f} unc {dbg['parts'][2]:.2f} been {dbg['parts'][3]:.2f} harm {dbg['parts'][4]:.2f} rise {dbg['rise']:.1f} mob {info['mob']}"
    cv2.putText(f, txt, (6, 474), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
    cv2.putText(f, txt, (6, 474), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    cv2.imwrite(str(path), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--load", default="")
    ap.add_argument("--stop-level", type=int, default=-1)
    ap.add_argument("--no-film", action="store_true")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--no-brief", action="store_true")
    ap.add_argument("--after", type=int, default=0)
    ap.add_argument("--chooser", default="")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sim = Sm64(out / "sim", a.seed, exclusive=False, gpu=a.gpu)
    mind = Mind(a.device, ["A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "R", "START"], READER, a.seed, None if a.no_brief else Sm64.brief, a.chooser or None)
    if a.load:
        mind.load(torch.load(a.load, map_location=a.device, weights_only=False))
    film, born = None if a.no_film else Film(out / "film.mp4"), Path(a.chooser).stat().st_mtime if a.chooser else 0
    log = open(out / "log.jsonl", "w")
    (out / "choices").mkdir(exist_ok=True)
    for old in (out / "choices").glob("*.png"):
        old.unlink()
    telem, levels, t0, n_log = [], {}, time.time(), 0
    tr_x, tr_f = [], []
    ticks = int(a.minutes * 600)
    last = ""
    for t in range(ticks):
        rgb = sim.get_frame().rgb.copy()
        te = np.frombuffer(sim.telem, TELEMS[len(sim.telem)])[0]
        telem.append((t, int(te["level"]), int(te["area"]), float(te["x"]), float(te["y"]), float(te["z"]), int(te["health"]), int(te["stars"])))
        lv = int(te["level"])
        if lv not in levels:
            levels[lv] = t
            print(json.dumps({"tick": t, "play_s": t / 10, "first_time_in_level": lv}), flush=True)
        stick, held = mind.act(rgb)
        sim.set_pad(vec(stick, held))
        info = mind.info
        if a.trace:
            c = mind.ctl
            B = c.last[0] if c.last is not None else (np.nan, np.nan)
            tr_x.append((t, mind.khist[-1], B[0], B[1], float(c.dead), c.reg, float(mind.body.seen) if mind.body is not None else 0.0, float(te["y"]), {"play": 0, "poke": 1, "flee": 2, "turn": 3, "tap": 4}.get(info.get("mode"), 9), float(info.get("moved", 0.0)), *(mind.body.xy if mind.body is not None else (0.0, 0.0)), mind.body.h if mind.body is not None else 0.0, mind.peril))
            tr_f.append(c.f.cpu().numpy().astype(np.float16) if c.f is not None else np.zeros(1536, np.float16))
        for row in mind.log[n_log:]:
            log.write(json.dumps(row) + "\n")
            if "event" in row:
                print(json.dumps(row | {"level": lv}), flush=True)
        n_log = len(mind.log)
        if "status" in info:
            last = info["status"]
        if info.get("chose"):
            choice(out / "choices" / f"{t:06d}.png", rgb, info, mind.dbg)
        if film is not None:
            film.add(rgb, info, f"{t} {info.get('mode')} mob {info.get('mob', '-')} pad {info.get('pad', '-')} try {info.get('tries', '-')} last {last} {'+'.join(held)}")
        if a.stop_level >= 0 and a.stop_level in levels and t - levels[a.stop_level] >= a.after:
            break
        if t % 600 == 599:
            log.flush()
            keep(mind.decs, out, False)
            if a.chooser and Path(a.chooser).stat().st_mtime != born:
                # what all the bodies have learned since I last looked
                mind.chooser, born = Chooser(a.chooser, a.device), Path(a.chooser).stat().st_mtime
            print(json.dumps({"tick": t + 1, "ticks_per_s": round((t + 1) / (time.time() - t0), 1), "control_rows": int(mind.ctl.N), "contacts": int(mind.mem.nc), "scenes": len(mind.mem.scenes), "level": lv}), flush=True)
    if film is not None:
        film.close()
    sim.close()
    np.save(out / "telem.npy", np.array(telem))
    if a.trace:
        np.savez(out / "trace.npz", x=np.array(tr_x, np.float32), f=np.stack(tr_f), fast=mind.ctl.fast, G=mind.ctl.G)
    torch.save(mind.state(), out / "state.pt")
    keep(mind.decs, out)
    json.dump({"ticks": len(telem), "first_tick_in_level": levels, "seed": a.seed}, open(out / "summary.json", "w"))
    print(json.dumps({"ticks": len(telem), "first_tick_in_level": levels}))


def keep(ds, out, rgb=True):
    if ds:
        np.savez(out / "dec_.npz", t=np.array([d["t"] for d in ds]), t1=np.array([d.get("t1", -1) for d in ds]), cell=np.array([d["cell"] for d in ds]), x=np.stack([d["x"] for d in ds]), s=np.stack([d["s"] for d in ds]),
                 dead=np.array([d["dead"] for d in ds]), forced=np.array([d["forced"] for d in ds]), p=np.array([d["p"] for d in ds]), val=np.array([d["val"] for d in ds]), nm=np.array([d["nm"] for d in ds]),
                 status=np.array([d.get("status", "open") for d in ds]), know=np.array([d["know"] or [np.nan] * 6 for d in ds]), act=np.array([d["act"] for d in ds]))
        (out / "dec_.npz").replace(out / "dec.npz")
        if rgb:
            np.save(out / "dec_rgb.npy", np.stack([d["rgb"] for d in ds]))


if __name__ == "__main__":
    main()
