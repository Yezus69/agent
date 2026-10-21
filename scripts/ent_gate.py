import argparse
import glob
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crl_gate import Run, stages
from couch.agent.crl import CRL, Source
from couch.agent.motor import H
from couch.agent.scorer import DELAYS, EK, PX, ROW, delayed, grid, over, price, scene, touch
from couch.agent.trigger import auc

AGENT = Path("/home/yezus/agent")
STAKE = (260.0, 1920.0)
CTX, LONG, TOPY = 150, max(DELAYS) + H, 940.0


def telem(name):
    run = Run(name)
    t = stages.telem(AGENT / "runs" / name / "telem")
    ok = (run.trow >= 0) & (run.trow < len(t["health"]))
    hp = np.where(ok[:, None], t["health"][np.clip(run.trow, 0, len(t["health"]) - 1), :run.n].astype(int) >> 8, -1)
    hit = np.r_[np.zeros((1, run.n), bool), (hp[1:] < hp[:-1]) & (hp[1:] >= 0) & (hp[:-1] >= 0)]
    x, y, z = run.pos[..., 0], run.pos[..., 1], run.pos[..., 2]
    return run, hit, np.hypot(x - STAKE[0], z - STAKE[1]), y, run.lv == 9


def windows(name, bodies, lo, hi):
    run, hit, d, y, bob = telem(name)
    post = bob & (y > 650) & (d < 300)
    c = np.cumsum(np.r_[np.zeros((1, run.n), int), post], 0)
    appr = post & (c[np.arange(len(post))] - c[np.maximum(np.arange(len(post)) - 30, 0)] == 0)
    out = {}
    for b in bodies:
        ft = np.concatenate([np.load(f)["film_tick"] for f in sorted(glob.glob(str(AGENT / "runs" / name / f"episodes/e{b:02d}_*.npz")))])
        ar = [int(r) for r in np.flatnonzero(appr[:, b]) if np.isin(run.tk[r] + np.arange(lo, hi), ft).all()]
        out[b] = (ar, sorted({int(run.tk[r]) + k for r in ar for k in range(lo, hi)}))
    return out


def detect(a):
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    sys.path.insert(0, str(AGENT / "scripts"))
    from funnel import Frames
    ents = json.load(open(a.entities))
    phr = [e["phrase"] for e in ents]
    text = ". ".join(phr) + "."
    proc = AutoProcessor.from_pretrained(a.model)
    proc.image_processor.size = {"shortest_edge": a.short, "longest_edge": a.short * 4 // 3}
    m = AutoModelForZeroShotObjectDetection.from_pretrained(a.model).to(a.dev).eval()
    W = windows(a.run, range(a.bodies), -a.before, a.after - LONG + 1)
    rows, t0 = [], time.time()
    for b, (ar, ticks) in W.items():
        fr = dict(Frames(AGENT / "runs" / a.run, b).get(min(ticks), max(ticks), True)) if ticks else {}
        ticks = [k for k in ticks if k in fr]
        for s in range(0, len(ticks), a.batch):
            tk = ticks[s:s + a.batch]
            ims = [cv2.cvtColor(cv2.imdecode(np.frombuffer(fr[k], np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for k in tk]
            x = proc(images=ims, text=[text] * len(ims), return_tensors="pt").to(a.dev)
            with torch.no_grad(), torch.autocast("cuda", torch.float16):
                o = m(**x)
            res = proc.post_process_grounded_object_detection(o, x["input_ids"], threshold=0.2, text_threshold=0.2, target_sizes=[(240, 320)] * len(ims))
            for k, r in zip(tk, res):
                row = np.zeros((len(ents), 5), np.float32)
                for sc, lab, bb in zip(r["scores"].tolist(), r["text_labels"], r["boxes"].tolist()):
                    q = next((j for j, p in enumerate(phr) if lab and (lab in p.lower() or p.lower() in lab)), None)
                    if q is not None and sc > row[q, 4]:
                        row[q] = [(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2, bb[2] - bb[0], bb[3] - bb[1], sc]
                rows.append((b, k, row))
        print(json.dumps({"body": b, "approaches": len(ar), "frames": len(ticks), "secs": round(time.time() - t0, 1)}), flush=True)
    np.savez(a.out, body=np.array([r[0] for r in rows]), tick=np.array([r[1] for r in rows]), det=np.stack([r[2] for r in rows]), entities=json.dumps(ents), appr=json.dumps({b: v[0] for b, v in W.items()}))


def tracks(det, ents, body, tick, foot):
    key = {(int(b), int(k)): i for i, (b, k) in enumerate(zip(det["body"], det["tick"]))}
    E = np.zeros((len(body), 8, 11), np.float32)
    E[:, 0] = np.stack([np.ones(len(body)), np.ones(len(body)), foot[:, 0], foot[:, 1] - 12, np.full(len(body), 16.0), np.full(len(body), 24.0), np.zeros(len(body)), np.zeros(len(body)), np.full(len(body), 50.0), np.ones(len(body)), np.ones(len(body))], -1)
    for n, (b, k) in enumerate(zip(body, tick)):
        i, p = key.get((int(b), int(k))), key.get((int(b), int(k) - 2))
        if i is None:
            continue
        for q, e in enumerate(ents):
            d = det["det"][i, q]
            if d[4] <= 0:
                continue
            v = (d[:2] - det["det"][p, q, :2]) / 2 if p is not None and det["det"][p, q, 4] > 0 else np.zeros(2, np.float32)
            E[n, q + 1] = [e["id"], {"avatar": 1, "enemy": 2, "object": 3, "pickup": 4}[e["kind"]], d[0], d[1], d[2], d[3], v[0], v[1], 10, d[4], 1]
    return E


@torch.no_grad()
def gate(a):
    dev = torch.device(a.dev)
    det = np.load(a.det)
    ents = json.loads(str(det["entities"]))
    appr = {int(b): v for b, v in json.loads(str(det["appr"])).items()}
    run, hit, dist, y, bob = telem(a.run)
    s = Source(AGENT / "runs" / a.run / "store")
    tk = np.asarray(s.view("tick", np.int64)[:s.R, 0])
    pos = {int(t): r for r, t in enumerate(tk)}
    X = np.array([(pos[r_t], b, r * 100 + b) for b, ar in sorted(appr.items()) for r in ar for r_t in [int(tk[r]) + k for k in range(-a.before + 2, a.after - LONG if a.last is None else a.last, a.stride)] if r_t in pos and pos[r_t] >= CTX], np.int64)
    X = X[X[:, 0] + LONG + 30 < s.R]
    r, b = X[:, 0], X[:, 1]
    y30 = np.stack([hit[r + 1 + k, b] for k in range(30)], 1).any(1)
    foot = np.nan_to_num(np.asarray(s.foot[r, b], np.float32))
    E = tracks(det, ents, b, tk[r], foot)
    rng = np.random.default_rng(0)
    sh = np.roll(np.arange(len(X)), len(X) // 2)
    assert (X[sh, 2] != X[:, 2]).all()
    Es = E.copy()
    Es[:, 1:] = E[sh, 1:]
    KN = np.stack([np.where(Ek[..., 9:10] > 0, Ek[..., 2:4], E[..., 2:4]) for Ek in (tracks(det, ents, b, tk[r] + k, np.nan_to_num(np.asarray(s.foot[r + k, b], np.float32))) for k in EK)], 1)
    V = (("blind", None, None), ("ent", E, None), ("shuf", Es, None)) + ((("orac", E, KN), ("orac_shuf", Es, KN[sh])) if a.oracle else ())
    pl = np.fromfile(AGENT / "runs" / a.run / "plan.bin", ROW)
    pl = pl[:len(pl) // s.n * s.n].reshape(-1, s.n)
    pt = pl["tick"][:, 0].astype(np.int64)
    j = np.clip(np.searchsorted(pt, tk[r]), 0, len(pt) - 1)
    ok = (pt[j] == tk[r]) & (pl["i"][j, b] >= 0)
    G0 = np.where(ok[:, None], np.stack([pl["gx"][j, b], pl["gy"][j, b]], -1).astype(np.float32), foot[:, :2])
    m = CRL.load(a.ckpt, dev)
    P = price(m, np.full(len(X), PX * a.ret, np.float32)) * np.isin(np.arange(4), (0, 1, 2))
    P[:, 1] = P[:, 1] if a.hit_price is None else a.hit_price * P[:, 0]
    cols = {k: [] for k in ("hit_head", "contact", "contact_shuf", "gain_blind", "gain_ent", "gain_shuf", "wait_blind", "wait_ent", "wait_shuf", "over", "over_shuf", "hgain_blind", "hgain_ent", "hgain_shuf")} | {k + "_" + v: [] for k in ("contact", "gain", "hgain", "wait") for v in ("orac", "orac_shuf")}
    K = a.cands
    for q in range(0, len(X), a.batch):
        rr, bb = r[q:q + a.batch], b[q:q + a.batch]
        B = len(rr)
        tok = torch.from_numpy(np.stack([s.frames(int(j), int(i) - CTX + 1, CTX, np.empty((CTX, 15, 20, 64), np.int8)) for i, j in zip(rr, bb)])).to(dev)
        idx = rr[:, None] + np.arange(-CTX + 1, 1)[None]
        ft = torch.nan_to_num(torch.from_numpy(np.asarray(s.foot[idx, bb[:, None]], np.float32))).to(dev)
        pad, flag = torch.from_numpy(s.pad[idx, bb[:, None]].astype(np.int64)).to(dev), torch.from_numpy(s.flag[idx, bb[:, None]].astype(np.int64)).to(dev)
        real = torch.from_numpy(s.pad[rr[:, None] + np.arange(LONG)[None], bb[:, None]].astype(np.int64)).to(dev)
        fr = X[rng.integers(0, len(X), (B, K - 2))]
        fo = torch.from_numpy(s.pad[fr[..., 0, None] + np.arange(H), fr[..., 1, None]].astype(np.int64)).to(dev)
        cand = torch.cat([real[:, None, :H], fo, m.start_pad.expand(B, 1, H, -1)], 1)
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            _, bel = m.context(tok, ft, pad, flag)
            bl = bel[:, -2]
            s0 = m.start(m.embed(tok[:, -3:], pad[:, -3:-1], ft[:, -3:]), bl)
            dl, ci = grid(K)
            dl, ci = dl.to(dev).expand(B, -1).contiguous(), ci.to(dev).expand(B, -1)
            cc = cand[torch.arange(B, device=dev)[:, None], ci]
            f0, g = ft[:, -1, :2].float(), torch.from_numpy(G0[q:q + B]).to(dev)
            Pq = P[q:q + B]
            out = {}
            for nm, e, kn in V:
                m.ent_ahead = None if kn is None else (lambda s0, b, ent, kn=torch.from_numpy(kn[q:q + B]).to(dev): kn)
                sc = None if e is None else scene(m, s0, bl.float(), torch.from_numpy(e[q:q + B]).to(dev), np.zeros(B, np.int64), np.zeros(B, bool), LONG + 1)
                pt = delayed(m, s0, bl.float(), cc, dl, f0, g, Pq, (4, 9, 19), 3.0, parts=True, ent=sc).float()
                out[nm] = (pt.sum(-1), sc, pt[..., 2])
            h = m.roll(s0, real[:, :H])
            o, ev = m.dyn.out(h).float(), m.ev(h).float()
        feet = f0[:, None] + o[..., :2]
        cols["hit_head"].append(torch.sigmoid(ev[..., 4]).amax(1).cpu().numpy())
        for nm in [v[0] for v in V[3:]]:
            cols["contact_" + nm].append(touch(feet[:, None], out[nm][1]["E"][:, None, :H], out[nm][1])[:, 0].amax(-1).cpu().numpy())
        for nm in ("ent", "shuf"):
            sc = out[nm][1]
            cols["contact" if nm == "ent" else "contact_shuf"].append(touch(feet[:, None], sc["E"][:, None, :H], sc)[:, 0].amax(-1).cpu().numpy())
            stk = sc | {"tgt": torch.full((B,), 2, device=dev), "top": torch.ones(B, dtype=torch.bool, device=dev)}
            cols["over" if nm == "ent" else "over_shuf"].append(over(feet[:, 1], ev[:, 1, :3].softmax(-1)[:, 1], stk, sc["E"][:, 1]).cpu().numpy() & ((E if nm == "ent" else Es)[q:q + B, 2, 9] > 0))
        for nm in [v[0] for v in V]:
            c = out[nm][0].view(B, len(DELAYS), K)
            cols["gain_" + nm].append((c[:, 0, 0] - c[:, :, 0].min(-1).values).cpu().numpy())
            hc = out[nm][2].view(B, len(DELAYS), K)
            cols["hgain_" + nm].append((hc[:, 0, 0] - hc[:, :, 0].min(-1).values).cpu().numpy())
            cols["wait_" + nm].append((c.min(-1).values.argmin(-1) > 0).cpu().numpy())
        print(q, B, flush=True)
    R = {k: np.concatenate(v) for k, v in cols.items() if v}
    top2 = (dist[r + 2, b] < 100) & (y[r + 2, b] > TOPY)
    U = X[:, 2]
    G = [np.flatnonzero(U == u) for u in np.unique(U)]
    bs = lambda f: [round(float(v), 4) for v in np.percentile([f(np.concatenate([G[j] for j in np.random.default_rng(i).integers(0, len(G), len(G))])) for i in range(1000)], [5, 95])]
    A = lambda k: lambda ix: auc(R[k][ix], y30[ix])
    rep = {"run": a.run, "ckpt": a.ckpt, "hit_price": a.hit_price, "p_dh": m.p_dh, "rows": int(len(X)), "approaches": len(G), "bodies": sorted(set(b.tolist())), "y30_pos": int(y30.sum()), "enemy_seen_share": round(float((E[:, 1, 9] > 0).mean()), 4), "stake_seen_share": round(float((E[:, 2, 9] > 0).mean()), 4)}
    for k in [k for k in R if k.startswith(("hit_head", "contact", "gain", "hgain"))]:
        rep[f"auc_{k}_y30"] = {"auc": round(A(k)(np.arange(len(X))), 4), "ci90": bs(A(k))}
    for k in ("contact", "gain_ent"):
        ctl = "contact_shuf" if k == "contact" else "gain_shuf"
        rep[f"{k}_minus_{ctl}_ci90"] = bs(lambda ix: A(k)(ix) - A(ctl)(ix))
    rep["hgain_ent_minus_hgain_shuf_ci90"] = bs(lambda ix: A("hgain_ent")(ix) - A("hgain_shuf")(ix))
    if a.oracle:
        for k in ("contact", "gain", "hgain"):
            rep[f"{k}_orac_minus_{k}_orac_shuf_ci90"] = bs(lambda ix, k=k: A(k + "_orac")(ix) - A(k + "_orac_shuf")(ix))
    rep["gain_ent_minus_gain_blind_ci90"] = bs(lambda ix: A("gain_ent")(ix) - A("gain_blind")(ix))
    R["hit_or_contact"] = np.maximum(R["hit_head"], R["contact"])
    R["hit_or_shuf"] = np.maximum(R["hit_head"], R["contact_shuf"])
    rep["auc_hit_or_contact_y30"] = {"auc": round(A("hit_or_contact")(np.arange(len(X))), 4), "minus_hit_head_ci90": bs(lambda ix: A("hit_or_contact")(ix) - A("hit_head")(ix)), "minus_shuf_ci90": bs(lambda ix: A("hit_or_contact")(ix) - A("hit_or_shuf")(ix))}
    for k in [v[0] for v in V]:
        w = R["wait_" + k]
        rep[f"wait_{k}"] = {"share": round(float(w.mean()), 4), "y30_rate_where_wait": round(float(y30[w].mean()), 4) if w.any() else None, "y30_rate_where_go": round(float(y30[~w].mean()), 4) if (~w).any() else None, "n_wait": int(w.sum())}
    for k in ("over", "over_shuf"):
        o = R[k]
        rep[k] = {"fires": int(o.sum()), "true_on_top_2ticks": int(top2.sum()), "precision": round(float(top2[o].mean()), 4) if o.any() else None, "recall": round(float(o[top2].mean()), 4) if top2.any() else None,
                  "near_100_share_of_fires": round(float((dist[r + 2, b][o] < 150).mean()), 4) if o.any() else None}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=1)
    np.savez(Path(a.out).with_suffix(".npz"), X=X, y30=y30, top2=top2, **R)
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("detect", "gate"))
    ap.add_argument("--run", default="s4/lantern/probe")
    ap.add_argument("--entities", default=str(AGENT / "runs/s4/ent/E4/entities.json"))
    ap.add_argument("--model", default=str(Path.home() / "models/grounding-dino-tiny"))
    ap.add_argument("--short", type=int, default=480)
    ap.add_argument("--bodies", type=int, default=8)
    ap.add_argument("--before", type=int, default=40)
    ap.add_argument("--after", type=int, default=120)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--cands", type=int, default=16)
    ap.add_argument("--ret", type=float, default=60.0)
    ap.add_argument("--det", default=str(AGENT / "runs/s4/ent/E4/det.npz"))
    ap.add_argument("--ckpt", default=str(AGENT / "runs/s4/full/crl/V/crl_F.pt"))
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--hit-price", type=float, default=None)
    ap.add_argument("--last", type=int, default=None)
    ap.add_argument("--oracle", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    detect(a) if a.what == "detect" else gate(a)


if __name__ == "__main__":
    main()
