import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.crl import ENT, KIND

M = "/home/yezus/models/owlv2-base-patch16-ensemble"


def detect(net, proc, ents, frames, dev, S=640, B=96):
    tx = proc(text=[[e["phrase"] for e in ents]], return_tensors="pt").to(dev)
    mu = torch.tensor(proc.image_processor.image_mean, device=dev).view(1, 3, 1, 1)
    sd = torch.tensor(proc.image_processor.image_std, device=dev).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(frames), B):
        x = torch.from_numpy(np.stack(frames[i:i + B])).to(dev).permute(0, 3, 1, 2).half() / 255
        x = torch.nn.functional.interpolate(torch.nn.functional.pad(x, (0, 0, 0, 80), value=0.5), size=(S, S), mode="bilinear")
        with torch.no_grad():
            o = net(input_ids=tx["input_ids"].repeat(len(x), 1), attention_mask=tx["attention_mask"].repeat(len(x), 1), pixel_values=((x - mu) / sd).half(), interpolate_pos_encoding=S != 960)
        s, j = o.logits.float().sigmoid().max(1)
        bx = torch.gather(o.pred_boxes.float(), 1, j[..., None].expand(-1, -1, 4)) * 320
        out.append(torch.cat([bx, s[..., None]], -1).cpu().numpy())
    return np.concatenate(out)


def track(ticks, det, foot, ents, thr, lost=20):
    T, E = len(ticks), len(ents)
    rec = np.zeros((T, 8), ENT)
    st = [None] * E
    for t in range(T):
        if t and ticks[t] != ticks[t - 1] + 1:
            st = [None] * E
        for e, en in enumerate(ents):
            x, y, w, h, s = det[t, e]
            if en["kind"] == "avatar":
                fx, fy, fv = foot[t, :3]
                if not (fv > 0.5 and s >= thr and abs(x - fx) < 40 and abs(y - fy) < 50):
                    x, y, w, h, s = (fx, fy - 15, 20.0, 30.0, 0.5) if fv > 0.5 else (0, 0, 0, 0, 0)
                    if fv <= 0.5:
                        s = -1
            p = st[e]
            if s >= thr or (en["kind"] == "avatar" and s >= 0):
                if p is None:
                    p = {"x": x, "y": y, "w": w, "h": h, "vx": 0.0, "vy": 0.0, "t0": t, "seen": t, "c": s}
                else:
                    dt = t - p["seen"]
                    p["vx"], p["vy"] = 0.5 * p["vx"] + 0.5 * (x - p["x"]) / dt, 0.5 * p["vy"] + 0.5 * (y - p["y"]) / dt
                    p |= {"x": x, "y": y, "w": w, "h": h, "seen": t, "c": s}
                st[e], vis = p, 1
            elif p is not None and t - p["seen"] <= lost:
                p["x"], p["y"], p["c"], vis = p["x"] + p["vx"], p["y"] + p["vy"], p["c"] * 0.9, 0
            else:
                st[e] = None
                continue
            rec[t, e] = (en["id"], KIND[en["kind"]], p["x"], p["y"], p["w"], p["h"], p["vx"], p["vy"], min(t - p["t0"], 65535), p["c"], vis, 0)
    return rec


def view(run, out, bodies):
    n = json.load(open(run / "store/meta.json"))["n"]
    got = {b: np.load(out / f"b{b:02d}.npz") for b in bodies}
    r0 = max(0, min(int(z["rows"].min()) for z in got.values()) - 200)
    dst = out / "view/store"
    dst.mkdir(parents=True, exist_ok=True)
    for c, (dt, sh) in {"tok": (np.int8, (15, 20, 64)), "foot": (np.float16, (5,)), "pad": (np.int8, (9,)), "y": (np.float16, (4, 2)), "flag": (np.uint8, ()), "tick": (np.int64, ()), "ev": (np.uint8, ()), "ms": (np.uint8, ()), "count": (np.int16, (4,)), "meter": (np.uint8, ())}.items():
        if not (run / f"store/{c}.bin").exists():
            continue
        x = np.memmap(run / f"store/{c}.bin", dt, "r").reshape(-1, n, *sh)
        np.ascontiguousarray(x[r0:, bodies]).tofile(dst / f"{c}.bin")
    R = len(np.memmap(dst / "tick.bin", np.int64, "r")) // len(bodies)
    ent = np.zeros((R, len(bodies), 8), ENT)
    for j, b in enumerate(bodies):
        z = got[b]
        k = (z["rows"] >= r0) & (z["rows"] - r0 < R)
        ent[z["rows"][k] - r0, j] = z["rec"][k]
    ent.tofile(dst / "ent.bin")
    json.dump({"n": len(bodies), "factors": json.load(open(run / "store/meta.json"))["factors"], "stride": 1}, open(dst / "meta.json", "w"))
    json.dump({"run": str(run), "r0": r0, "bodies": bodies}, open(out / "view/source.json", "w"))
    print("view", r0, R, {b: int(((ent[:, j]["cls"] == 2) & (ent[:, j]["vis"] > 0)).any(-1).sum()) for j, b in enumerate(bodies)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--entities", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bodies", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--thr", type=float, default=0.35)
    ap.add_argument("--view", type=int, default=0)
    ap.add_argument("--lo", type=int, default=0)
    ap.add_argument("--hi", type=int, default=2 ** 62)
    a = ap.parse_args()
    if a.view:
        return view(Path(a.run), Path(a.out), [int(x) for x in a.bodies.split(",")])
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ents = json.load(open(a.entities))["entities"]
    n = json.load(open(run / "store/meta.json"))["n"]
    tick = np.fromfile(run / "store/tick.bin", np.int64).reshape(-1, n)[:, 0]
    foot = np.fromfile(run / "store/foot.bin", np.float16).reshape(-1, n, 5)
    proc = Owlv2Processor.from_pretrained(M)
    net = Owlv2ForObjectDetection.from_pretrained(M, torch_dtype=torch.float16).to(a.dev).eval()
    for b in [int(x) for x in a.bodies.split(",")]:
        ft, det = [], []
        for f in sorted((run / "episodes").glob(f"e{b:02d}_*.npz")):
            z = np.load(f)
            ks = [k for k, t in enumerate(z["film_tick"]) if a.lo <= t < a.hi]
            if not ks:
                continue
            ft += [int(z["film_tick"][k]) for k in ks]
            det.append(detect(net, proc, ents, [cv2.imdecode(np.frombuffer(z["film_jpg"][z["film_off"][k]:z["film_off"][k + 1]].tobytes(), np.uint8), 1)[..., ::-1].copy() for k in ks], a.dev))
        ft, det = np.array(ft, np.int64), np.concatenate(det)
        o = np.argsort(ft, kind="stable")
        ft, det = ft[o], det[o]
        rows = np.searchsorted(tick, ft)
        ok = (rows < len(tick)) & (tick[np.minimum(rows, len(tick) - 1)] == ft)
        ft, rows, det = ft[ok], rows[ok], det[ok]
        rec = track(ft, det, np.nan_to_num(foot[rows, b].astype(np.float32)), ents, a.thr)
        np.savez(out / f"b{b:02d}.npz", rows=rows, tick=ft, rec=rec, det=det.astype(np.float16))
        print(b, len(ft), {en["phrase"]: float((det[:, i, 4] >= a.thr).mean()) for i, en in enumerate(ents)}, flush=True)


if __name__ == "__main__":
    main()
