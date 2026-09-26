import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from couch.agent.avatar import Avatar, Grounder, fit, targets
from couch.agent.film import jpegs
from couch.agent.locate import dilate
from couch.agent.reward import mass
from couch.agent.signals import Eyes
from couch.configs import load

HW = (240, 320)
ASK = "Is {x} visible in this image? Answer yes or no."
PICK = "What is in the middle of this picture? {x} Answer with the letter only."
BINS = {"<0.1": (0, 0.1), "0.1-0.2": (0.1, 0.2), "0.2-0.35": (0.2, 0.35), ">0.35": (0.35, 9)}


def episodes(runs, course, near_rows=None):
    out = []
    for r in runs:
        eps = []
        for q in sorted((Path(r) / "episodes").glob("e??_?????.npz")):
            z = np.load(q)
            ft = z["film_tick"] if "film_tick" in z.files else np.zeros(0, int)
            keep = np.arange(len(ft))
            if course and len(ft):
                keep = keep[z["scene"][np.abs(ft[:, None] - z["tick"][None]).argmin(1)] == "course"]
            if near_rows is not None and len(keep):
                m = np.array([float(re.match(r"m\d+/(\d+)", str(t)).group(1)) if re.match(r"m\d+/(\d+)", str(t)) else -1 for t in z["target"]])
                hot = z["tick"][m >= near_rows]
                keep = keep[np.abs(ft[keep][:, None] - hot[None]).min(1) <= 10] if len(hot) else keep[:0]
            if len(keep):
                eps.append((q, keep))
        print(json.dumps({"run": r, "episodes": len(eps), "frames": int(sum(len(k) for _, k in eps))}), flush=True)
        if eps:
            out.append(eps)
    return out


def spread(runs, n, rng, taken={}):
    picks = []
    for i, eps in enumerate(runs):
        quota = n // len(runs) + (i < n % len(runs))
        cand = []
        for q, keep in eps:
            free = np.setdiff1d(keep, taken.get(q, []))
            cand += [(q, int(k)) for k in rng.choice(free, min(len(free), -(-quota // len(eps))), replace=False)]
        picks += [cand[j] for j in rng.permutation(len(cand))[:quota]]
    return picks


def decode(picks):
    by = {}
    for j, (q, k) in enumerate(picks):
        by.setdefault(q, []).append((j, k))
    out = np.zeros((len(picks), *HW, 3), np.uint8)
    for q, jk in by.items():
        out[[j for j, _ in jk]] = jpegs(np.load(q), [k for _, k in jk])
    return out


def key(p):
    return f"{p[0].as_posix()}:{p[1]}"


@torch.no_grad()
def ask(g, images, question, answers, batch=32):
    chat = g.proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}], tokenize=False, add_generation_prompt=True)
    ids = [g.proc.tokenizer.encode(w, add_special_tokens=False)[0] for w in answers]
    out = []
    for s in range(0, len(images), batch):
        chunk = [Image.fromarray(im) for im in images[s:s + batch]]
        inp = g.proc(text=[chat] * len(chunk), images=chunk, padding=True, return_tensors="pt").to(g.device)
        out.append(torch.softmax(g.model(**inp, logits_to_keep=1).logits[:, -1, ids].float(), 1).cpu())
    return torch.cat(out).numpy()


def crop(im, b):
    x1, y1, x2, y2 = b
    m = max(x2 - x1, y2 - y1, 32)
    cx, cy = np.clip((x1 + x2) / 2, 0, HW[1]), np.clip((y1 + y2) / 2, 0, HW[0])
    return np.ascontiguousarray(im[int(max(cy - m, 0)):int(min(cy + m, HW[0])), int(max(cx - m, 0)):int(min(cx + m, HW[1]))])


class Labels:
    def __init__(self, path, text, confusers, verify=None, vthr=0.5):
        self.path, self.text, self.g, self.verify, self.vthr = path, text, None, verify, vthr
        opts = [text, *confusers, "something else"]
        self.pick = PICK.format(x=" ".join(f"{chr(65 + i)}) {o}." for i, o in enumerate(opts))), [chr(65 + i) for i in range(len(opts))]
        self.all = json.loads(path.read_text()) if path.exists() else {}
        self.cache = self.all.setdefault(" | ".join([text, *confusers]), {})
        self.vcache = self.all.setdefault(" | ".join([text, *confusers, "verify: " + verify]), {}) if verify else {}

    def __call__(self, frames, picks):
        todo = [i for i, p in enumerate(picks) if key(p) not in self.cache]
        if todo and self.g is None:
            self.g = Grounder("cuda")
        if self.g:
            self.g.model.to("cuda")
        t0 = time.time()
        for s in range(0, len(todo), 256):
            chunk = todo[s:s + 256]
            yes = ask(self.g, frames[chunk], ASK.format(x=self.text), ["Yes", "No"])[:, 0]
            seen = [i for i, y in zip(chunk, yes) if y >= 0.5]
            boxes = {i: b for i, b in zip(seen, self.g(frames[seen], self.text, batch=32) if seen else []) if b is not None}
            if len(self.pick[1]) > 2 and boxes:
                ok = ask(self.g, [crop(frames[i], b) for i, b in boxes.items()], *self.pick)[:, 0] >= 0.9
                boxes = {i: b for (i, b), o in zip(boxes.items(), ok) if o}
            for i, y in zip(chunk, yes):
                self.cache[key(picks[i])] = [float(y), boxes.get(i)]
            self.path.write_text(json.dumps(self.all))
            torch.cuda.empty_cache()
            print(json.dumps({"labelled": s + len(chunk), "of": len(todo), "fps": round((s + len(chunk)) / (time.time() - t0), 2)}), flush=True)
        if self.g:
            self.g.model.to("cpu")
            torch.cuda.empty_cache()
        out = [None if self.cache[key(p)][1] is None else tuple(self.cache[key(p)][1]) for p in picks]
        if self.verify:
            vt = [i for i, b in enumerate(out) if b is not None and key(picks[i]) not in self.vcache]
            if vt:
                if self.g is None:
                    self.g = Grounder("cuda")
                self.g.model.to("cuda")
                for i, y in zip(vt, ask(self.g, [crop(frames[i], out[i]) for i in vt], self.verify, ["Yes", "No"])[:, 0]):
                    self.vcache[key(picks[i])] = float(y)
                self.path.write_text(json.dumps(self.all))
                self.g.model.to("cpu")
                torch.cuda.empty_cache()
            out = [b if b is None or self.vcache[key(x)] >= self.vthr else None for b, x in zip(out, picks)]
        return out, len(todo), time.time() - t0


def probs(path, P):
    av = Avatar(path, "cuda")
    return torch.cat([av.prob(torch.from_numpy(P[s:s + 256]).cuda()).cpu() for s in range(0, len(P), 256)]).numpy()


def keep(av, P, skip):
    return torch.cat([(~dilate(av.prob(torch.from_numpy(P[s:s + 256]).cuda())).view(-1, av.R, av.C).cpu() & ~skip).float() for s in range(0, len(P), 256)]).numpy()


def hard(runs, n, probe, av, skip, eyes):
    got = []
    for eps in runs:
        for q, idx in eps:
            z = np.load(q)
            for s in range(0, len(idx), 256):
                P = eyes(torch.from_numpy(jpegs(z, idx[s:s + 256])).cuda())[0]
                kp = (~dilate(av.prob(P)).view(-1, av.R, av.C) & ~skip.cuda()).float()
                got += [(float(m), q, int(k)) for m, k in zip(mass(probe.prob(P).float() * kp).cpu().numpy(), idx[s:s + 256])]
    got.sort(key=lambda x: -x[0])
    return [(q, k) for _, q, k in got[:n]], [m for m, _, _ in got[:n]]


def gate(X, y):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000).fit((X - mu) / sd, y)
    return {"gate_mu": torch.from_numpy(mu).float(), "gate_sd": torch.from_numpy(sd).float(), "gate_w": torch.from_numpy(lr.coef_[0]).float(), "gate_b": float(lr.intercept_[0])}


def gmetrics(g, has):
    pred = g >= 0.5
    tp = int((pred & has).sum())
    return {"frames": len(g), "positives": int(has.sum()), "frame_ap": float(average_precision_score(has, g)) if has.any() else None,
            "precision": tp / max(int(pred.sum()), 1), "recall": tp / max(int(has.sum()), 1), "predicted_positive": int(pred.sum())}


def masses(prob, kp):
    return mass(torch.from_numpy(prob * kp)).numpy()


def height(b):
    return 0.0 if b is None else (b[3] - b[1]) / HW[0]


def dist(m):
    return {"n": len(m), "median": float(np.median(m)), "p10": float(np.percentile(m, 10)), "p90": float(np.percentile(m, 90))} if len(m) else {"n": 0}


def metrics(prob, boxes, kp):
    flat = prob.reshape(len(prob), -1)
    m, top = masses(prob, kp), (prob * kp).reshape(len(prob), -1).max(1)
    has, h = np.array([b is not None for b in boxes]), np.array([height(b) for b in boxes])
    pred = top > 0.5
    tp = int((pred & has).sum())
    pr, rc = tp / max(int(pred.sum()), 1), tp / max(int(has.sum()), 1)
    Y = np.stack([targets(b, HW) for b in boxes])
    return {"frames": len(boxes), "boxed": int(has.sum()), "precision": pr, "recall": rc, "f1": 2 * pr * rc / max(pr + rc, 1e-9),
            "frame_ap_maxprob": float(average_precision_score(has, top)) if has.any() else None,
            "patch_ap": float(average_precision_score(Y.ravel(), flat.ravel())) if Y.any() else None, "patch_base_rate": float(Y.mean()),
            "mass_boxed": dist(m[has]), "mass_boxed_by_height": {k: dist(m[has & (h >= lo) & (h < hi)]) for k, (lo, hi) in BINS.items()}, "mass_unboxed": dist(m[~has])}


def sheet(path, frames, prob, boxes, idx, title, gp):
    tiles, ms = [], mass(torch.from_numpy(prob)).numpy()
    for i in idx:
        im = frames[i].copy()
        m = cv2.resize((prob[i] > 0.5).astype(np.uint8), HW[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
        im[m] = (im[m] * 0.45 + np.array([0, 255, 255]) * 0.55).astype(np.uint8)
        if boxes[i] is not None:
            cv2.rectangle(im, tuple(int(v) for v in boxes[i][:2]), tuple(int(v) for v in boxes[i][2:]), (0, 255, 0), 2)
        for c, w in (((0, 0, 0), 4), ((255, 255, 0), 1)):
            cv2.putText(im, f"{ms[i]:.1f} g{gp[i]:.2f}", (4, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, w)
        tiles.append(im)
    tiles += [np.zeros_like(frames[0])] * (-len(tiles) % 8)
    grid = np.concatenate([np.concatenate(tiles[r:r + 8], 1) for r in range(0, len(tiles), 8)], 0)
    head = np.zeros((36, grid.shape[1], 3), np.uint8)
    cv2.putText(head, title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imwrite(str(path), np.concatenate([head, grid], 0)[..., ::-1])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--game", default="sm64")
    p.add_argument("--text")
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=3000)
    p.add_argument("--course", action="store_true")
    p.add_argument("--active", type=int, default=0)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--confusers", nargs="*", default=[])
    p.add_argument("--hard", nargs="*", default=[])
    p.add_argument("--hard-n", type=int, default=300)
    p.add_argument("--hard-probe")
    p.add_argument("--verify")
    p.add_argument("--verify-thr", type=float, default=0.5)
    p.add_argument("--labeller", choices=("qwen", "codex"), default="qwen")
    p.add_argument("--flag", help="codex labeller: positives are frames where this flag is true (box from the labeller, else the frame centre)")
    p.add_argument("--flags", nargs="*", default=[], help="codex labeller: extra yes/no questions as name=question")
    p.add_argument("--near-rows", type=float, help="keep only film ticks within 1 s of decision rows whose second mass >= this")
    p.add_argument("--avatar", default=str(Path(__file__).resolve().parents[1] / "runs/h0/avatar/avatar.pt"))
    p.add_argument("--skip", default=str(Path(__file__).resolve().parents[1] / "runs/m1/loc/hud_skip.npy"))
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    text = a.text or load(a.game)["avatar"]
    out = Path(a.out)
    base, out = out, out.with_name(out.stem + "_shuffled.pt") if a.shuffle else out
    out.parent.mkdir(parents=True, exist_ok=True)
    rng, srng, sec, t0 = np.random.default_rng(a.seed), np.random.default_rng(a.seed + 1), {}, time.time()
    skip = torch.as_tensor(np.load(a.skip).reshape(15, 16, 20, 16).mean((1, 3)) > 0.25) if a.skip else torch.zeros(15, 20, dtype=torch.bool)
    runs = episodes(a.runs, a.course, a.near_rows)
    held = set()
    for eps in runs:
        held |= {eps[j][0] for j in rng.permutation(len(eps))[: -(-len(eps) // 5)]}
    picks = spread(runs, a.frames, rng)
    picks = [x for x in picks if x[0] not in held] + [x for x in picks if x[0] in held]
    cut = sum(x[0] not in held for x in picks)
    taken = {}
    for q, k in picks:
        taken.setdefault(q, []).append(k)
    pool = spread([[e for e in eps if e[0] not in held] for eps in runs], a.active, rng, taken) if a.active else []
    eyes, av = Eyes("cuda", HW, batch_size=64), Avatar(a.avatar, "cuda")
    hp, hm0, hheld = [], [], set()
    if a.hard:
        hr = episodes(a.hard, a.course)
        hrng = np.random.default_rng(a.seed + 2)
        for eps in hr:
            hheld |= {eps[j][0] for j in hrng.permutation(len(eps))[: len(eps) // 2]}
        hp, hm0 = hard(hr, a.hard_n, Avatar(a.hard_probe or base, "cuda"), av, skip, eyes)
        sec["hard_scan"] = time.time() - t0
    frames = decode(picks + pool + hp)
    P = torch.cat([eyes(torch.from_numpy(frames[s:s + 64]).cuda())[0].cpu() for s in range(0, len(frames), 64)]).numpy()
    K, M = keep(av, P, skip), P.mean(1, dtype=np.float32)
    del eyes
    torch.cuda.empty_cache()
    sec["decode_encode"] = time.time() - t0 - sec.get("hard_scan", 0)
    n0, n1 = len(picks), len(picks) + len(pool)
    if a.labeller == "codex":
        from couch.agent.label import CodexLabels

        cl = CodexLabels(base.parent / "labels.json", text, [tuple(f.split("=", 1)) for f in a.flags])

        def lab(fr, pk):
            rows, new, s = cl(fr, pk, key)
            centre = (HW[1] * 0.35, HW[0] * 0.35, HW[1] * 0.65, HW[0] * 0.9)
            out = []
            for r in rows:
                f = r["flags"] or {}
                pos = f.get(a.flag) if a.flag else f.get("visible")
                out.append((tuple(r["box"]) if r["box"] else centre) if pos else None)
            return out, new, s
    else:
        lab = Labels(base.parent / "labels.json", text, a.confusers, a.verify, a.verify_thr)
    boxes, new, s = lab(frames[:n0], picks)
    sec["label"], sec["label_fps"] = s, new / s if new else None

    def train(idx, bx):
        bx = [bx[j] for j in srng.permutation(len(bx))] if a.shuffle else bx
        g = gate(M[idx], np.array([b is not None for b in bx]))
        torch.save(fit(P[idx], bx, HW) | g | {"text": text}, out)
        pv = Avatar(out, "cuda")
        return probs(out, P[cut:n0]), torch.cat([pv.gate(torch.from_numpy(P[s:s + 256]).cuda()).cpu() for s in range(0, len(P), 256)]).numpy()

    t1 = time.time()
    prob, gp = train(np.arange(cut), boxes[:cut])
    hb = boxes[cut:]
    hasb = np.array([b is not None for b in hb])
    res = {"text": text, "confusers": a.confusers, "verify": a.verify, "verify_thr": a.verify_thr, "shuffle": a.shuffle, "runs": a.runs, "hard": a.hard, "course": a.course, "seed": a.seed, "train_frames": cut, "held_frames": n0 - cut,
           "held_episodes": len(held), "visible_rate": sum(b is not None for b in boxes) / len(boxes), "mass": "reward.mass(prob * ~dilate(avatar.prob) * ~hud_skip), avatar " + a.avatar,
           "first": metrics(prob, hb, K[cut:n0]) | {"gate": gmetrics(gp[cut:n0], hasb)}}
    sec["fit1"] = time.time() - t1
    idx, bx = np.arange(cut), boxes[:cut]
    if pool:
        pm = masses(probs(out, P[n0:n1]), K[n0:n1])
        order = np.argsort(-pm)
        top, rest = order[:400], order[400:]
        rnd = rest[rng.permutation(len(rest))[:400]]
        sel = np.concatenate([top, rnd])
        pb, new, s = lab(frames[n0 + sel], [pool[j] for j in sel])
        sec["label_active"], sec["label_active_fps"] = s, new / s if new else None
        res["active_pick"] = {"pool": len(pool), "top_boxed": sum(b is not None for b in pb[:len(top)]), "top": len(top), "random_boxed": sum(b is not None for b in pb[len(top):]),
                              "random": len(rnd), "top_mass_min": float(pm[top].min()), "pool_mass_median": float(np.median(pm))}
        more = np.array([j for j, x in enumerate(pool) if key(x) in lab.cache], int)
        pb, _, _ = lab(frames[n0 + more], [pool[j] for j in more])
        res["pool_labelled"] = len(more)
        idx, bx = np.concatenate([idx, n0 + more]), bx + pb
    if hp:
        hbx, new, s = lab(frames[n1:], hp)
        sec["label_hard"], sec["label_hard_fps"] = s, new / s if new else None
        tr = np.array([j for j, x in enumerate(hp) if x[0] not in hheld], int)
        idx, bx = np.concatenate([idx, n1 + tr]), bx + [hbx[j] for j in tr]
    lab.g = None
    torch.cuda.empty_cache()
    if len(idx) > cut:
        t1 = time.time()
        prob, gp = train(idx, bx)
        res["active"] = metrics(prob, hb, K[cut:n0]) | {"gate": gmetrics(gp[cut:n0], hasb)}
        sec["fit2"] = time.time() - t1
    res["train_total"], res["train_boxed"] = len(idx), sum(b is not None for b in bx)
    if hp:
        hq = probs(out, P[n1:]) * K[n1:]
        hm = mass(torch.from_numpy(hq)).numpy()
        rows = [{"key": key(x), "held": x[0] in hheld, "vlm_boxed": b is not None, "mass_before": round(m0, 2), "mass_after": round(float(m), 2), "gate": round(float(g), 3)}
                for x, b, m0, m, g in zip(hp, hbx, hm0, hm, gp[n1:])]
        res["hard_frames"] = {w: {"n": len(r), "vlm_boxed": sum(x["vlm_boxed"] for x in r), "gate_ge_0.5": sum(x["gate"] >= 0.5 for x in r),
                                  "gate_ge_0.5_unboxed": sum(x["gate"] >= 0.5 and not x["vlm_boxed"] for x in r),
                                  "gate_median": float(np.median([x["gate"] for x in r])) if r else None, "mass_before_median": float(np.median([x["mass_before"] for x in r])) if r else None,
                                  "mass_after_median": float(np.median([x["mass_after"] for x in r])) if r else None}
                              for w, r in (("held", [x for x in rows if x["held"]]), ("train", [x for x in rows if not x["held"]]))}
        out.with_name(out.stem + "_hard.json").write_text(json.dumps(rows, indent=0))
        hi = [i for i, x in enumerate(rows) if x["held"]][:48]
        sheet(out.with_name(out.stem + "_hard_sheet.png"), frames[n1:], hq, hbx, hi,
              f"{out.stem}: held-out live spike frames ({', '.join(a.hard)}), by old mass; number = new mass, g = gate", gp[n1:])
    prob = prob * K[cut:n0]
    hm = mass(torch.from_numpy(prob)).numpy()
    near = hm[np.array([height(b) >= 0.2 for b in hb], bool)]
    res["near"], res["near_n"] = float(np.median(near)) if len(near) else None, len(near)
    torch.save(torch.load(out, weights_only=False) | {"near": res["near"]}, out)
    boxed = [i for i, b in enumerate(hb) if b is not None]
    show = list(np.argsort(-hm)[:24]) + [boxed[j] for j in rng.permutation(len(boxed))[:24]]
    sheet(out.with_name(out.stem + "_sheet.png"), frames[cut:n0], prob, hb, show,
          f"{out.stem}: rows 1-3 top probe mass (held-out), rows 4-6 random VLM-boxed (held-out); green = VLM box, cyan = probe > 0.5 off Mario/HUD, number = mass, g = gate", gp[cut:n0])
    sec["total"] = time.time() - t0
    res["seconds"] = {k: round(v, 1) if v is not None else None for k, v in sec.items()}
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
