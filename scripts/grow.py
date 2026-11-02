import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("KMP_BLOCKTIME", "0")
from couch.agent.aim import NB, NEUTRAL, STICK, L, Resid, Ring, TwoHot, combo_masks, gather, logp, resid_from, resid_loss, sample, serve_inputs
from couch.agent.judge import BASE, DEV, GAME_RUBRIC, REVIEW, ZOOM_EVENTS, game_review_prompt, game_rubric_prompt, game_zoom_events_prompt, life_sheets
from aim import jsonl, publish, relabel
from squirrel import BUTTONS, Archive, Bar, Progress, Scalars, Senses, Telem, TerraBar, pads, smooth3

NOPAD = np.array([NEUTRAL] + [0] * NB, np.uint8)
ZT = 3
SC_PERIOD = 3600
REVIEW_B = {"type": "object", "properties": {"frames": REVIEW["properties"]["frames"], "buttons": {"type": "array", "items": {"type": "string"}}}, "required": ["frames", "buttons"],
            "additionalProperties": False}
BUTTON_TEXT = (" Also give, as \"buttons\", one to four controller button combinations for the move Mario must make next to get nearer the star he is nearest to "
               "winning, using only these button names: " + ", ".join(BUTTONS[:NB]) + "; join buttons pressed in the same move with \"+\" (for example \"A\", \"A+Z\", "
               "\"B\"). Answer with JSON: {\"frames\": [{\"n\": <frame number>, \"place\": \"<a few words>\", \"progress\": <0-100>}, ...], \"buttons\": [\"<combination>\", ...]}, "
               "one frames entry per frame, in order.")


class Lives:
    def __init__(self, run, n):
        self.path, self.n = Path(run) / "lives.jsonl", n
        self.lid, self.start, self.paid, self.vpeak = np.zeros(n, int), np.zeros(n, int), np.zeros(n), np.full(n, -1e9)
        self.spans = {}

    def end(self, i, t, why):
        jsonl(self.path, {"body": int(i), "life": int(self.lid[i]), "start": int(self.start[i]), "end": int(t), "why": why, "paid": round(float(self.paid[i]), 4),
                          "vpeak": round(float(self.vpeak[i]), 4)})
        self.spans[(int(i), int(self.lid[i]))] = (int(self.start[i]), int(t), float(self.vpeak[i]) + (1e6 if why == "star" else 0.0), why)
        self.lid[i] += 1
        self.start[i], self.paid[i], self.vpeak[i] = t, 0.0, -1e9


class Thinker:
    def __init__(self, a, run, ring, lives, s2, brief, held):
        self.a, self.run, self.ring, self.lives, self.s2, self.brief, self.held = a, Path(run), ring, lives, s2, brief, held
        for d in ("rubrics", "judge_sheets"):
            (self.run / d).mkdir(parents=True, exist_ok=True)
        self.rng = np.random.default_rng([a.seed, 7])
        self.pool = ThreadPoolExecutor(8)
        self.jpg, self.lid = {}, {}
        self.cur, self.born = np.full(lives.n, -1), np.zeros(lives.n, int)
        self.queue, self.pending, self.notes, self.asks = [], [], {}, {}
        self.tbar = TerraBar(a.relabel_bar, 64, need=a.bar_need)
        if a.bar_from:
            rows = [json.loads(x) for x in open(a.bar_from) if x.strip()]
            self.tbar.hist = [float(smooth3(r["progress"]).max()) for r in rows if r.get("kind") == "review" and len(r.get("progress") or []) >= 3][-64:]
        self.t_next = time.time() + 30.0
        self.stats = {"rounds": 0, "asked": 0, "answered": 0, "relabelled": 0, "relabel_new": 0.0, "zoom_asked": 0, "zoomed": 0, "zoom_new": 0.0, "judged": 0}
        self.combos, self.pays, self.res = [], [], None

    def bias(self):
        named = [m for m in self.combos[-32:] if m]
        if not named:
            return np.zeros(NB, bool)
        share = np.mean([[any(c >> j & 1 for c in m) for j in range(NB)] for m in named], 0)
        return share >= 0.25

    def book(self, h):
        if h in self.notes:
            return self.notes[h]
        p = self.run / "rubrics" / f"stars{h}.json"
        if p.exists():
            self.notes[h] = json.load(open(p))["stars"]
            return self.notes[h]
        f = self.asks.get(h)
        if f is None:
            self.asks[h] = self.s2.ask(game_rubric_prompt(self.brief, h, fine=True), [], schema=GAME_RUBRIC, key=f"rubric{h}")
        elif f.done():
            ans = f.result() or {}
            del self.asks[h]
            if ans.get("stars"):
                json.dump(ans, open(p, "w"), indent=1)
                self.notes[h] = ans["stars"]
                return self.notes[h]
        return None

    @staticmethod
    def enc(f):
        return cv2.imencode(".jpg", np.ascontiguousarray(cv2.resize(f, (256, 192), interpolation=cv2.INTER_AREA)[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 85])[1]

    def frame(self, k, i):
        return cv2.imdecode(self.jpg[k][i].result(), cv2.IMREAD_COLOR)[..., ::-1]

    def tick(self, t, frames):
        if t % ZT == 0:
            self.jpg[t] = [self.pool.submit(self.enc, np.array(f)) for f in frames]
            self.lid[t] = self.lives.lid.copy()
        for i in np.flatnonzero(self.lives.lid != self.cur):
            if self.cur[i] >= 0:
                why = self.lives.spans.get((int(i), int(self.cur[i])), (0, 0, 0, ""))[3]
                self.queue.append((int(i), int(self.cur[i]), int(self.born[i]), int(t - 1), max(0, int(self.held(i)) - (why == "star"))))
            self.cur[i], self.born[i] = self.lives.lid[i], t
        old = t - 10 * self.a.judge_keep
        for k in [k for k in self.jpg if k < old]:
            self.jpg.pop(k)
            self.lid.pop(k, None)

    def ticks(self, i, life, lo, hi):
        return [k for k in range(lo - lo % ZT, hi + 1, ZT) if k >= lo and k in self.lid and self.lid[k][i] == life]

    def step(self, t, off):
        if self.pending and all(p["fut"].done() for p in self.pending):
            self.collect()
        if not self.pending and time.time() >= self.t_next:
            self.reviews(off)
            self.t_next = time.time() + self.a.judge_every

    def reviews(self, off):
        lo = min(self.jpg) if self.jpg else 0
        self.queue = [q for q in self.queue if q[2] >= lo]
        cand = [q for q in self.queue if q[3] - q[2] >= 10 * self.a.min_life]
        if not cand:
            return
        score = np.array([self.lives.spans.get((q[0], q[1]), (0, 0, -1e9))[2] for q in cand])
        hot = [cand[j] for j in np.argsort(-score, kind="stable")[:self.a.judge_review // 2]]
        rest = [q for q in cand if q not in hot]
        pick = hot + [rest[j] for j in self.rng.permutation(len(rest))[:self.a.judge_review - len(hot)]]
        sent = 0
        for q in pick:
            i, life, born, end, h = q
            rub = self.book(h)
            if rub is None:
                continue
            self.queue.remove(q)
            ks = self.ticks(i, life, born, end)
            if len(ks) < 8:
                continue
            sent += 1
            secs = (end - born) // 10
            kk = [ks[s] for s in sorted(set(np.linspace(0, len(ks) - 1, int(min(self.a.judge_frames, max(8, secs)))).round().astype(int).tolist()))]
            imgs = life_sheets([self.frame(k, i) for k in kk], [f"#{n + 1}  t={(k - born) // 10}s" for n, k in enumerate(kk)])
            key = f"v{self.stats['rounds']:03d}_{len(self.pending):02d}_b{i}"
            if self.stats["rounds"] < 2:
                for s_, im in enumerate(imgs):
                    cv2.imwrite(str(self.run / "judge_sheets" / f"{key}_{s_}.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            text = game_review_prompt(self.brief, h, len(kk), secs, rub, True).rsplit(" Answer with JSON:", 1)[0] + BUTTON_TEXT
            self.pending.append({"key": key, "kind": "review", "body": i, "life": life, "born": born, "end": end, "ticks": kk, "row_off": off, "held": h,
                                 "fut": self.s2.ask(text, imgs, schema=REVIEW_B, key=key, scale=1)})
        self.stats["rounds"] += 1
        self.stats["asked"] += sent

    def judged(self, i, lo, hi, total, rows, star=False, events=0):
        self.ring.judge(lo, hi, i)
        self.stats["judged"] += 1
        self.pays = (self.pays + [float(total)])[-200:]
        if self.res is None:
            return
        cut = np.percentile(self.pays, 80) if len(self.pays) >= 20 else np.inf
        if star or events or (total > 0 and total >= cut):
            rows = sorted(int(r) for r in rows)
            r0, r1 = (rows[0], rows[-1]) if rows else (hi, hi)
            m = keep(self.res, self.ring, max(lo, r0 - 600), min(hi, r1 + 100), i)
            self.stats["kept"] = self.stats.get("kept", 0) + int(m > 0)
            self.stats["kept_rows"] = self.stats.get("kept_rows", 0) + m

    def collect(self):
        ring, zooms = self.ring, []
        for p in self.pending:
            ans = p.pop("fut").result() or {}
            got = {int(f["n"]): float(f["progress"]) for f in ans.get("frames", []) if isinstance(f, dict) and "n" in f and "progress" in f}
            ks = [(k, got[n + 1]) for n, k in enumerate(p["ticks"]) if n + 1 in got]
            i = int(p["body"])
            row = {k: v for k, v in p.items() if k not in ("ticks", "coarse")} | {"frames": len(p["ticks"]), "answered": len(got), "progress": [round(v, 1) for _, v in ks],
                                                                                 "tk": [int(k) for k, _ in ks]}
            if p["kind"] == "zoom":
                self.stats["zoomed"] += bool(got)
                res = relabel(ring, i, p["lo"], p["hi"], [k + p["row_off"] for k, _ in ks], [v for _, v in ks], p["bar"]) if len(ks) >= 4 else None
                row["relabel"] = res
                self.stats["zoom_new"] += res["new"] if res else 0.0
                evs = sorted({int(e["n"]) for e in ans.get("events", []) if isinstance(e, dict) and 1 <= int(e.get("n", 0)) <= len(p["ticks"])})[:self.a.events_max]
                paid = []
                for n_ in evs:
                    r_ = p["ticks"][n_ - 1] + p["row_off"]
                    if self.a.event_pay > 0 and not ring.dead[r_ % ring.c, i] and ring.reward(r_, i, self.a.event_pay):
                        paid.append(int(r_))
                row["events_paid"] = paid
                self.stats["events"] = self.stats.get("events", 0) + len(paid)
                cnew, crows = p["coarse"]
                if res:
                    cnew, crows = cnew - res["old"] + res["new"], [r_ for r_ in crows if not p["lo"] <= r_ <= p["hi"]] + res["rows"]
                self.judged(i, p["jlo"], p["jhi"], cnew + self.a.event_pay * len(paid), crows + paid, star=p.get("star", False), events=len(paid))
                jsonl(self.run / "judge.jsonl", row)
                continue
            self.stats["answered"] += bool(got)
            if got:
                self.combos.append(combo_masks(ans.get("buttons", []), BUTTONS[:NB]))
                row["buttons"] = list(ans.get("buttons", []))[:4]
            span = self.lives.spans.get((i, int(p["life"])))
            if len(ks) >= 3 and span is not None:
                vals = np.array([v for _, v in ks], float)
                bar = self.tbar.value()
                self.tbar.add(vals)
                lo, hi = span[0] + p["row_off"], span[1] + p["row_off"] - 1
                res = relabel(ring, i, lo, hi, [k + p["row_off"] for k, _ in ks], vals, bar) if bar is not None else None
                row["relabel"] = res if bar is not None else {"skipped": "warm"}
                if res is not None:
                    self.stats["relabelled"] += 1
                    self.stats["relabel_new"] += res["new"]
                    star = span[3] == "star"
                    if (res["peak"] >= bar or star) and self.a.judge_zoom > 0:
                        zooms.append((res["peak"] + (1e6 if star else 0.0), p | {"star": star, "coarse": (res["new"], list(res["rows"]))}, ks, bar, lo, hi))
                    else:
                        self.judged(i, lo, hi, res["new"], res["rows"], star=star)
            jsonl(self.run / "judge.jsonl", row)
        self.pending = []
        zooms.sort(key=lambda z: -z[0])
        for _, p, ks, bar, lo, hi in zooms[self.a.judge_zoom:]:
            self.judged(int(p["body"]), lo, hi, p["coarse"][0], p["coarse"][1], star=p["star"])
        for _, p, ks, bar, lo, hi in zooms[:self.a.judge_zoom]:
            self.zoom(p, ks, bar, lo, hi)

    def zoom(self, p, ks, bar, lo, hi):
        i, life, born, end = int(p["body"]), int(p["life"]), int(p["born"]), int(p["end"])
        sm = smooth3([v for _, v in ks])
        kpk = end if p.get("star") else ks[int(np.argmax(sm))][0]
        zk = self.ticks(i, life, max(born, kpk - 10 * self.a.zoom_before), min(end, kpk + 10 * self.a.zoom_after))[-96:]
        if len(zk) < 8:
            self.judged(i, lo, hi, p["coarse"][0], p["coarse"][1], star=p["star"])
            return
        zbar = max([bar] + [float(v) for (k, _), v in zip(ks, sm) if k < zk[0]])
        near = lambda k0: min(ks, key=lambda kv: abs(kv[0] - k0))[1]
        imgs = life_sheets([self.frame(k, i) for k in zk], [f"#{n + 1}  t={(k - born) / 10:.1f}s" for n, k in enumerate(zk)])
        key = f"z{self.stats['rounds']:03d}_b{i}"
        text = game_zoom_events_prompt(self.brief, p["held"], len(zk), (zk[-1] - zk[0]) / 10, self.book(p["held"]), near(zk[0]), near(zk[-1]))
        self.pending.append({"key": key, "kind": "zoom", "body": i, "life": life, "born": born, "end": end, "ticks": zk, "row_off": p["row_off"], "bar": zbar,
                             "lo": zk[0] + p["row_off"], "hi": zk[-1] + p["row_off"], "jlo": lo, "jhi": hi, "star": p["star"], "coarse": p["coarse"],
                             "fut": self.s2.ask(text, imgs, schema=ZOOM_EVENTS, key=key, scale=1)})
        self.stats["zoom_asked"] += 1

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


def ignored(e, start, t):
    return bool(e.get("gameover")) or e.get("a", t) < start[e["body"]]


def unstick(blind, lives_seen, first, limit):
    blind = np.where(np.asarray(lives_seen) < 0, blind + 1, 0)
    stuck = (blind >= limit) & ~np.asarray(first, bool)
    return np.where(stuck, 0, blind), stuck


def keep(res, ring, lo, hi, i):
    lo, hi = max(int(lo), ring.lo()), min(int(hi), ring.t - 1)
    k = np.arange(lo, hi + 1) % ring.c
    m = len(k)
    if m < 50 or m >= res.c // 4:
        return 0
    dst = (res.t + np.arange(m)) % res.c
    res.jd[dst, 0] = False
    for name in ("x", "a", "hl", "lb", "G", "h", "lit", "f", "dead", "r", "cnt"):
        getattr(res, name)[dst, 0] = getattr(ring, name)[k, i]
    res.seg[dst, 0] = (int(res.meta[2]) + 1) * 10 ** 9 + (ring.seg[k, i] - ring.seg[k[0], i])
    res.tg[dst, 0], res.jd[dst, 0], res.mode[dst, 0] = i, True, 0
    res.jd[dst[-1], 0] = False
    res.meta[2] += 1
    res.t = res.t + m
    return m


def drawable(res, rr):
    return res.jd[rr % res.c, 0] & (rr >= res.lo() + (res.c // 4 if res.t >= res.c else 0))


def batch(ring, X, A, HL, r, b, dev):
    ks = [np.where(ring.same(r - o, r, b), r - o, r) % ring.c for o in Resid.STACK]
    xs = [gather(X, k, b, dev) for k in ks]
    a0, a1 = gather(A, ks[0], b, dev), gather(A, np.where(ring.same(r - 1, r, b), r - 1, r) % ring.c, b, dev)
    act = torch.as_tensor(ring.a[(r + 1) % ring.c, b], device=dev)
    G = torch.as_tensor(ring.G[r % ring.c, b], device=dev, dtype=torch.float32)
    lb = torch.as_tensor(ring.lb[r % ring.c, b], device=dev, dtype=torch.float32)
    return xs, a0, a1, gather(HL, ks[0], b, dev), act, G, lb, torch.as_tensor(np.asarray(b) % 2, device=dev)


def trainable(ring):
    t, lo, c = ring.t, ring.lo(), ring.c
    s, b = np.nonzero(ring.jd.copy())
    r = (t - 1) - ((t - 1 - s) % c)
    keep = (r >= lo + 6) & (r <= t - L - 2)
    r, b = r[keep], b[keep]
    ok = ~ring.h[(r + 1) % c, b] & ring.lit[r % c, b]
    return r[ok], b[ok]


def learner(cfg, arrays, rarrays=None):
    a = argparse.Namespace(**cfg)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(8)
    dev = torch.device(a.learn_device)
    torch.cuda.set_device(dev)
    run = Path(a.run)
    ring = Ring(a.cap, a.envs, arrays)
    net, s = resid_from(a.init, dev)
    resumed = s.get("kind") == "resid"
    updates = int(s.get("updates", 0)) if resumed else 0
    th = TwoHot().to(dev)
    opt = torch.optim.Adam(net.parameters(), a.lr, eps=1e-5)
    if resumed and s.get("opt"):
        opt.load_state_dict(s["opt"])
        for g_ in opt.param_groups:
            g_["lr"] = a.lr
    X, A, HL = torch.from_numpy(ring.x), torch.from_numpy(ring.a), torch.from_numpy(ring.hl)
    res = Ring(a.reserve, 1, rarrays) if rarrays is not None else None
    RX = (torch.from_numpy(res.x), torch.from_numpy(res.a), torch.from_numpy(res.hl)) if res is not None else None
    rcand, rcand_at, n_res, r_drawn, r_t0 = None, -1, 0, 0, (res.t if res is not None else 0)
    r_base = len(trainable(res)[0]) if res is not None else 0
    rng = np.random.default_rng([a.seed, 13])
    save = lambda path: publish({"kind": "resid", "net": net.state_dict(), "updates": updates, "opt": opt.state_dict()}, path)
    save(run / "resid_pub.pt")
    save(run / f"ckpt_u{updates}.pt")
    t0 = t_pub = t_log = t_keep = time.time()
    last, u_start, j0 = (updates, ring.t, t0), updates, int(ring.meta[1])
    cand, cand_at = None, -1
    parent = torch.multiprocessing.parent_process()
    st = {}
    while not (run / "STOP_LEARN").exists() and (parent is None or parent.is_alive()):
        if (updates - u_start) * a.bs > (int(ring.meta[1]) - j0) * a.ratio:
            time.sleep(0.05)
            continue
        if updates - cand_at >= 25 or cand is None:
            cand, cand_at = trainable(ring), updates
        if len(cand[0]) < 256:
            cand = None
            time.sleep(1.0)
            continue
        if res is not None and (updates - rcand_at >= 25 or rcand is None):
            rcand, rcand_at = trainable(res), updates
        n_res = int(a.bs * a.reserve_share) if rcand is not None and len(rcand[0]) >= 1000 and r_drawn <= (res.t - r_t0 + r_base) * a.reserve_ratio else 0
        k = rng.integers(len(cand[0]), size=a.bs - n_res)
        r, b = cand[0][k], cand[1][k]
        ok = ring.jd[r % ring.c, b] & (r >= ring.lo() + 6)
        r, b = r[ok], b[ok]
        if len(r) < 64:
            cand = None
            continue
        parts = [batch(ring, X, A, HL, r, b, dev)]
        if n_res:
            rr = rcand[0][rng.integers(len(rcand[0]), size=n_res)]
            rr = rr[drawable(res, rr)]
            r_drawn += len(rr)
            if len(rr):
                q = list(batch(res, *RX, rr, np.zeros(len(rr), int), dev))
                q[7] = torch.as_tensor(res.tg[rr % res.c, 0].astype(np.int64) % 2, device=dev)
                parts.append(q)
        xs = [torch.cat([q[0][j] for q in parts]) for j in range(len(parts[0][0]))]
        a0, a1, hl, act, G, lb, par = (torch.cat([q[j] for q in parts]) for j in range(1, 8))
        vmask = torch.cat([torch.full((len(q[5]),), float(j == 0), device=dev) for j, q in enumerate(parts)])
        with torch.autocast("cuda", torch.bfloat16):
            loss, st = resid_loss(net, th, xs, a0, a1, hl, act, G, lb, par, kl=a.kl, beta=a.beta, sig=a.sig, pi=resumed or updates - u_start >= a.pi_warm, vmask=vmask)
        st["res_rows"] = float(len(G) - vmask.sum())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(net.parameters(), 100.0)
        opt.step()
        updates += 1
        now = time.time()
        if now - t_pub >= a.pub_every:
            save(run / "resid_pub.pt")
            t_pub = now
        if now - t_log >= a.log_every:
            u, t, w = last
            jsonl(run / "learn.jsonl", {"minutes": round((now - t0) / 60, 2), "updates": updates, "updates_per_s": round((updates - u) / (now - w), 2),
                                        "replayed_per_new_step": round((updates - u) * a.bs / max(1, (ring.t - t) * ring.n), 2), "loss": round(float(loss), 4), "g": round(float(g), 3),
                                        "judged_rows": int(ring.meta[1]) - j0, "pi": resumed or updates - u_start >= a.pi_warm,
                                        "reserve": {"rows": int(res.t - res.lo()) if res is not None else 0, "lives": int(res.meta[2]) if res is not None else 0,
                                                    "trainable": len(rcand[0]) if rcand is not None else 0, "drawn": int(r_drawn)}} | {k: round(v, 4) for k, v in st.items()})
            last, t_log = (updates, ring.t, now), now
        if a.keep_min and now - t_keep >= a.keep_min * 60:
            save(run / f"ckpt_u{updates}.pt")
            t_keep = now
    save(run / "resid.pt")
    save(run / f"ckpt_u{updates}.pt")


def main():
    ap = argparse.ArgumentParser(description="the habit plays, a learned correction on its choices learns from the agent's own judged lives")
    ap.add_argument("--run", required=True)
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--minutes", type=float, default=0.0)
    ap.add_argument("--hours", type=float, default=0.0, help="game body-hours (frozen reads)")
    ap.add_argument("--frozen", type=int, default=0)
    ap.add_argument("--rt", type=int, default=0)
    ap.add_argument("--size", default="S")
    ap.add_argument("--ckpt", default="", help="frozen: a correction checkpoint (ckpt_u<k>.pt, resid.pt) or 'zero' for the habit alone")
    ap.add_argument("--habit", default="/home/yezus/agent/runs/lab/L9-run/20261101-053858/front/ckpt_u234059.pt")
    ap.add_argument("--init", default="", help="learning: a hands or correction checkpoint the learner starts from (its trunk and value head)")
    ap.add_argument("--cap", type=int, default=900_000)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--gpus", default="2")
    ap.add_argument("--learn-device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stick", type=float, default=0.75)
    ap.add_argument("--restart-every", type=float, default=6.0)
    ap.add_argument("--reader", default="/home/yezus/agent/runs/lab/L0-hud2/20261031-182235/fit/reader.pt")
    ap.add_argument("--archive", type=int, default=0)
    ap.add_argument("--log-every", type=float, default=60.0)
    ap.add_argument("--pub-every", type=float, default=30.0)
    ap.add_argument("--keep-min", type=float, default=30.0)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ratio", type=float, default=8.0, help="samples trained per newly judged ring row, at most")
    ap.add_argument("--kl", type=float, default=0.5, help="weight of KL(habit || played policy) in the correction's loss")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--sig", type=float, default=0.5, help="floor of the advantage scale, in pay units")
    ap.add_argument("--pi-warm", type=int, default=2000, help="updates of the value head alone before the correction learns")
    ap.add_argument("--death-cost", type=float, default=0.5)
    ap.add_argument("--event-pay", type=float, default=1.0, help="pay at each frame the thinker names as a lasting step toward a star in a zoom")
    ap.add_argument("--events-max", type=int, default=4)
    ap.add_argument("--coin-pay", type=float, default=0.1)
    ap.add_argument("--star-pay", type=float, default=50.0)
    ap.add_argument("--relabel-bar", type=float, default=50.0, help="the thinker's pay counts records above this percentile of recent reviewed lives' peaks")
    ap.add_argument("--judge-every", type=float, default=120.0, help="0: no thinker; every life's rows train as soon as it ends")
    ap.add_argument("--judge-review", type=int, default=16)
    ap.add_argument("--bar-need", type=int, default=24, help="reviewed lives before the thinker's bar pays anything (the first lives to end are short ones, so a small sample pays the walk)")
    ap.add_argument("--bar-from", default="", help="a judge.jsonl of an earlier run whose last 64 reviewed lives' peaks start the thinker's bar")
    ap.add_argument("--judge-frames", type=int, default=96)
    ap.add_argument("--judge-keep", type=int, default=1500, help="game seconds of frames kept for reviews")
    ap.add_argument("--judge-zoom", type=int, default=4, help="reviewed lives above the bar re-rated around their peak at three frames a second, per round")
    ap.add_argument("--zoom-before", type=int, default=15)
    ap.add_argument("--zoom-after", type=int, default=5)
    ap.add_argument("--min-life", type=int, default=20, help="seconds: shorter lives are not reviewed")
    ap.add_argument("--explore", type=float, default=0.0, help="training only: logit boost to the buttons the thinker names, where the correction's value is at or above the --explore-q percentile of recent values")
    ap.add_argument("--explore-q", type=float, default=90.0)
    ap.add_argument("--reserve", type=int, default=200_000, help="rows of important judged lives kept beyond the ring (thinker on); 0 turns it off")
    ap.add_argument("--reserve-share", type=float, default=0.25, help="share of each batch drawn from the reserve once it holds 1,000 trainable rows")
    ap.add_argument("--reserve-from", default="", help="a reserve.npz of an earlier run, so kept lives carry over")
    ap.add_argument("--reserve-ratio", type=float, default=6.0, help="reserve draws per kept row, at most; a quarter of kept rows are fresh decisions, so 6 is about 24 per decision, as in the main ring")
    ap.add_argument("--saves", default="", help="a directory whose per-body game folders (and save files) are kept across runs; default a fresh one in the run")
    ap.add_argument("--stuck", type=int, default=600, help="ticks with the lives counter unreadable (normal play: at most about 60) before a body's game is restarted")
    ap.add_argument("--judge-effort", default="high")
    ap.add_argument("--judge-model", default="gpt-6.1-terra")
    ap.add_argument("--judge-cap", type=int, default=100)
    ap.add_argument("--judge-rubric-dir", default="/home/yezus/agent/runs/lab/L9-run/20261101-053858/front/rubrics")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    rng = np.random.default_rng([a.seed, 3])
    n, learn = a.envs, not a.frozen
    from couch.agent.squirrel import load as habit_load
    habit = habit_load(a.habit, n, dev, learn=False, replay=False)
    habit.stick = float(a.stick)
    src = a.init if learn else ("" if a.ckpt in ("", "zero") else a.ckpt)
    if not learn and src and (not Path(src).exists() or torch.load(src, map_location="cpu", weights_only=False).get("kind") != "resid"):
        raise SystemExit(f"--ckpt {src} is not a correction checkpoint (pass 'zero' for the habit alone)")
    resid = resid_from(src, dev)[0].eval() if (learn or src) else None
    th = TwoHot().to(dev)
    ring = Ring(a.cap if learn else n * 4000, n)
    procs = []
    reserve = Ring(a.reserve, 1) if learn and a.judge_every > 0 and a.reserve > 0 else None
    if reserve is not None and a.reserve_from:
        with np.load(a.reserve_from) as z:
            if z["x"].shape != reserve.x.shape:
                raise SystemExit(f"--reserve-from holds {z['x'].shape[0]} rows, --reserve is {reserve.x.shape[0]}")
        reserve.load(a.reserve_from)
        reserve.meta[2] = int(reserve.seg.max() // 10 ** 9) + 1
    if learn:
        arrays = ring.share()
        rarrays = reserve.share() if reserve is not None else None
        p = torch.multiprocessing.get_context("spawn").Process(target=learner, args=(vars(a), arrays, rarrays), daemon=True)
        p.start()
        procs.append(p)
    json.dump(vars(a) | {"ring_t0": ring.t}, open(run / "config.json", "w"), indent=1)
    from couch.adapter.fleet import make
    env = make(n, Path(a.saves) if a.saves else run / "sims", a.seed, shards=min(8, n), buttons=BUTTONS, gpus=tuple(int(g) for g in a.gpus.split(",")),
               restart_every=round(a.restart_every * 600))
    senses = Senses(n, dev, a.reader)
    from couch.agent.hud import Ledger
    counters = Ledger(n) if a.reader else None
    telem, archive = Telem(run), Archive(run) if a.archive else None
    lives = Lives(run, n)
    scal = Scalars(n, SC_PERIOD) if getattr(habit, "use_sc", False) else None
    pc = getattr(habit, "pay_cfg", None) or {}
    prog = (Progress(run / "habit_sense", habit, n, alpha=pc["alpha"], theta=pc["theta"], median=pc["median"], cost=0.0, records=pc["records"], bar=Bar() if pc.get("bar") else None)
            if scal is not None and pc else SimpleNamespace(start=lives.start, records=False, lv=np.zeros(n)))
    blind = np.zeros(n, int)
    s2 = thinker = None
    if learn and a.judge_every > 0:
        from couch.agent.s2 import S2
        from couch.configs import load as game_config
        s2 = S2(model=a.judge_model, effort=a.judge_effort, log=run / "s2.jsonl", max_weekly=a.judge_cap, base=BASE, instructions=DEV, timeout=900.0, workers=8)
        (run / "rubrics").mkdir(parents=True, exist_ok=True)
        for q in sorted(Path(a.judge_rubric_dir).glob("stars*.json")) if a.judge_rubric_dir else []:
            if not (run / "rubrics" / q.name).exists():
                (run / "rubrics" / q.name).write_text(q.read_text())
        thinker = Thinker(a, run, ring, lives, s2, game_config("sm64")["brief"], counters.held if counters is not None else (lambda i: 0))
        thinker.res = reserve
    t, off = 0, ring.t
    stop_t = (lambda tt, wall: (a.hours and tt * n / 36000 >= a.hours) or (a.minutes and wall >= a.minutes * 60))
    prev_pad, prev_h = np.tile(NOPAD, (n, 1)), np.zeros(n, bool)
    hist_x, hist_a, age = None, np.tile(NOPAD, (2, n, 1)), np.zeros(n, int)
    frames = env.step(pads(prev_pad, n))
    t_wall = t_log = t_load = time.time()
    m_pub, vbuf, vbar = 0, [], None
    acc = {"death": 0, "coin": 0, "star": 0, "written": 0, "late": 0, "press": np.zeros(NB), "ticks": 0, "stick": np.zeros(STICK), "held": 0, "v": 0.0, "kl": 0.0, "d": 0.0,
           "explore": 0.0, "stuck": 0, "sense_lv": 0.0, "sense_gap": 0.0, "ignored": 0}

    def end(i, why):
        if learn and (thinker is None or t - lives.start[i] < 10 * a.min_life):
            ring.judge(lives.start[i] + off, t + off - 1, int(i))
        lives.end(int(i), t, why)

    try:
        while not stop_t(t, time.time() - t_wall):
            first = env.dones()
            tok, lives_seen, dark, events = senses(t, frames, first)
            tok_np = tok.cpu().numpy() if torch.is_tensor(tok) else np.asarray(tok)
            lit = ~np.asarray(dark, bool)
            for i in np.flatnonzero(first):
                end(i, "restart")
            row = ring.add(tok_np, prev_pad, first, lit, prev_h, 0, -1)
            hist_x = np.repeat(tok_np[None], 5, 0) if hist_x is None else np.concatenate([hist_x[1:], tok_np[None]], 0)
            hist_a = np.concatenate([hist_a[1:], prev_pad[None]], 0)
            cut = (ring.seg[row % ring.c] != ring.seg[(row - 1) % ring.c]) if row > ring.lo() else np.ones(n, bool)
            age = np.where(cut, 0, age + 1)
            restart = np.zeros(n, bool)
            blind, stuck = unstick(blind, lives_seen, first, a.stuck)
            restart |= stuck
            acc["stuck"] += int(stuck.sum())
            for e in events:
                if ignored(e, lives.start, t):
                    acc["ignored"] += 1
                    jsonl(run / "events.jsonl", {"kind": "ignored", "tick": int(t)} | {k: (v.item() if isinstance(v, np.generic) else v) for k, v in e.items()})
                    continue
                if e["kind"] == "death":
                    acc["death"] += 1
                    ok = ring.reward(e["a"] + off, e["body"], -a.death_cost, death=True) if learn else True
                    acc["written" if ok else "late"] += 1
                    end(e["body"], "death")
                    if isinstance(prog, Progress):
                        prog.death(None, int(e["body"]), t)
                jsonl(run / "events.jsonl", {"kind": e["kind"], "tick": int(t)} | {k: (v.item() if isinstance(v, np.generic) else v) for k, v in e.items()})
            if counters is not None and senses.read is not None:
                rd = senses.read
                for i, tick, kind, cnt in counters.step(t, rd["coins"], rd["stars"], rd["shown"][:, 1] & ~np.asarray(dark, bool), dark):
                    v = a.coin_pay * cnt if kind == "coin" else a.star_pay
                    ok = ring.reward(tick + off, int(i), float(v), counter=True) if learn else True
                    acc[kind] += cnt
                    acc["written" if ok else "late"] += 1
                    lives.paid[i] += v
                    if kind == "star":
                        jsonl(run / "events.jsonl", {"kind": "star", "tick": int(t), "body": int(i), "at": int(tick), "written": bool(ok), "held": int(counters.star_ref[i])})
                        end(int(i), "star")
                        if isinstance(prog, Progress):
                            prog.end(int(i), t, "star")
                        if thinker is not None:
                            thinker.book(int(counters.star_ref[i]))
            sensed = habit.read_health(tok) if scal is not None and bool(habit.health_ok) else None
            sc = scal.step(t, first, dark, sensed, lives_seen, counters, prog) if scal is not None else None
            habit.observe(tok, np.zeros(n, np.float32), first, sc=sc, sensed=sensed)
            if sc is not None:
                acc["sense_lv"] += float(sc[:, 7].mean())
                acc["sense_gap"] += float(sc[:, 6].mean())
            if isinstance(prog, Progress):
                prog.step(t, first, dark, t)
            with torch.no_grad(), habit.amp():
                hl = habit.actor(torch.cat([habit.h, habit.z], -1), habit.gfeat, habit.gmask).float()
            lg, vt = hl, np.zeros(n, np.float32)
            if resid is not None:
                if learn and time.time() - t_load >= a.pub_every and (run / "resid_pub.pt").exists():
                    mt = (run / "resid_pub.pt").stat().st_mtime_ns
                    if mt != m_pub:
                        resid.load_state_dict(torch.load(run / "resid_pub.pt", map_location=dev, weights_only=False)["net"])
                        m_pub = mt
                    t_load = time.time()
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    sx, sa0, sa1 = serve_inputs(hist_x, hist_a, age, Resid.STACK)
                    d, vl = resid([torch.as_tensor(v, device=dev) for v in sx], torch.as_tensor(sa0, device=dev), torch.as_tensor(sa1, device=dev))
                lg = hl + d
                vt = th.mean(vl).float().mean(-1).cpu().numpy()
                acc["d"] += float(d.abs().mean())
                if thinker is not None and a.explore > 0:
                    vbuf.append(vt.copy())
                    if t % 50 == 0 and len(vbuf) >= 200:
                        vbar = float(np.percentile(np.concatenate(vbuf[-3000:]), a.explore_q))
                        vbuf[:] = vbuf[-3000:]
                    m = thinker.bias()
                    if vbar is not None and m.any():
                        gate = torch.as_tensor(vt >= vbar, device=dev)
                        lg = lg + a.explore * (gate[:, None] & torch.as_tensor(np.r_[np.zeros(STICK, bool), m], device=dev)[None]).float()
                        acc["explore"] += float(gate.float().mean())
            hs = sample(lg)
            lbp = logp(lg, hs).float().cpu().numpy()
            hp = hs.cpu().numpy()
            held = rng.random(n) < a.stick
            hp[held] = prev_pad[held]
            habit.prev, habit.held = hp.copy(), held.copy()
            if learn:
                ring.hl[row % ring.c] = hl.cpu().numpy().astype(np.float16)
                ring.lb[row % ring.c] = lbp
            lives.vpeak = np.maximum(lives.vpeak, vt)
            acc["v"] += float(vt.mean())
            if thinker is not None:
                thinker.tick(t, frames)
                thinker.step(t, off)
            if archive is not None:
                archive.add(t, frames, hp, lives_seen, first)
            if restart.any():
                env.restart(restart)
                for i in np.flatnonzero(restart):
                    jsonl(run / "events.jsonl", {"kind": "reset", "env": int(i), "tick": int(t), "why": "game over (own sense)"})
            frames = env.step(pads(hp, n))
            telem.add(t, env.telem())
            prev_pad, prev_h = hp.copy(), held.copy()
            acc["press"] += hp[:, 1:].sum(0)
            acc["held"] += int(held.sum())
            acc["stick"] += np.bincount(hp[:, 0], minlength=STICK)
            acc["ticks"] += n
            t += 1
            for p in procs:
                if not p.is_alive():
                    raise RuntimeError(f"the learner exited with code {p.exitcode}")
            if time.time() - t_log >= a.log_every:
                now = time.time()
                steps = max(acc["ticks"] // n, 1)
                p = acc["stick"] / max(acc["stick"].sum(), 1)
                rowl = {"tick": t, "minutes": round((now - t_wall) / 60, 3), "body_hours": round(t * n / 36000, 4), "env_steps_per_s": round(acc["ticks"] / (now - t_log), 1),
                        "death": acc["death"], "coin": acc["coin"], "star": acc["star"], "written": acc["written"], "late": acc["late"], "held": round(acc["held"] / max(acc["ticks"], 1), 4),
                        "press": dict(zip(BUTTONS[:NB], (acc["press"] / max(acc["ticks"], 1)).round(4).tolist())), "stick_entropy": round(float(-(p[p > 0] * np.log(p[p > 0])).sum()), 3),
                        "v": round(acc["v"] / steps, 4), "d_abs": round(acc["d"] / steps, 4), "lives": np.asarray(lives_seen).tolist(), "stuck": acc["stuck"],
                        "sc67": [round(acc["sense_gap"] / steps, 4), round(acc["sense_lv"] / steps, 4)]}
                if isinstance(prog, Progress):
                    ok_ = np.isfinite(prog.lv)
                    rowl["habit_sense"] = {"lv": round(float(prog.lv[ok_].mean()), 3) if ok_.any() else None,
                                           "gap": round(float(np.nan_to_num(prog.lv - prog.ref)[ok_].mean()), 3) if ok_.any() else None,
                                           "bar": None if prog.bar is None or not np.isfinite(prog.bar.value) else round(float(prog.bar.value), 3)}
                if thinker is not None:
                    rowl["thinker"] = dict(thinker.stats) | {"s2": s2.stats(), "bar": thinker.tbar.value(), "queue": len(thinker.queue)}
                    rowl["explore"] = {"share": round(acc["explore"] / steps, 4), "vbar": None if vbar is None else round(vbar, 4),
                                       "buttons": [BUTTONS[j] for j in np.flatnonzero(thinker.bias())]}
                jsonl(run / "log.jsonl", rowl)
                print(json.dumps(rowl), flush=True)
                t_log = now
                acc = {k: (np.zeros_like(v) if isinstance(v, np.ndarray) else 0 if isinstance(v, int) else 0.0) for k, v in acc.items()}
            if (run / "STOP").exists():
                break
    finally:
        if procs:
            (run / "STOP_LEARN").touch()
        telem.flush()
        if isinstance(prog, Progress):
            prog.flush()
        if archive is not None:
            archive.close()
        if thinker is not None:
            thinker.close()
        if s2 is not None:
            s2.close()
        env.close()
        for p in procs:
            p.join(900)
        if learn:
            ring.save(run / "learner_replay.npz")
        if reserve is not None:
            reserve.save(run / "reserve.npz")
        json.dump({"ticks": t, "body_hours": round(t * n / 36000, 4), "ring_t": ring.t, "off": off}, open(run / "meta.json", "w"), indent=1)


if __name__ == "__main__":
    if not {"-h", "--help"} & set(sys.argv) and f"/runs/lab/{os.environ.get('LAB_CARD', '-')}/" not in str(Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card> (AGENTS.md, protocol 2)")
    main()
