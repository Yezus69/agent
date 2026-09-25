import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from couch.agent.nav import CHUNK, Nav, Tokens, cell_of, decode_wp, jpegs, labels, segments
from couch.agent.signals import Eyes


def load(paths, tokens, fit_on=12):
    eps = []
    for p in paths:
        h = p.parent.parent / "hindsight" / p.name
        if not h.exists():
            continue
        z, hz = np.load(p), np.load(h)
        if len(hz["rows"]) == 0:
            continue
        eps.append((p, z, hz))
    if tokens.mu is None:
        sample = []
        for p, z, hz in eps[:fit_on]:
            v = jpegs(z)
            idx = np.linspace(0, len(v) - 1, 200).astype(int)
            sample.append(tokens.raw(v[idx]).float())
        tokens.fit(torch.cat(sample))
    D = {k: [] for k in ("tok", "pad", "wp", "feet", "ok", "bab", "own", "seg", "ep", "t")}
    PG = []
    n0 = 0
    for e, (p, z, hz) in enumerate(eps):
        t0 = time.time()
        v = jpegs(z)
        T = len(v)
        tok = torch.cat([tokens(tokens.raw(v[s:s + 512])) for s in range(0, T, 512)]).cpu()
        bright = v[:, ::4, ::4].mean((1, 2, 3))
        seg = segments(bright)
        rows = hz["rows"]
        s0, k0 = rows[:, 0].astype(int), rows[:, 1].astype(int)
        inside = (s0 + k0 < T)
        inside[inside] = seg[s0[inside]] == seg[s0[inside] + k0[inside]]
        wp, pg = labels(rows[inside], T)
        D["tok"].append(tok)
        D["pad"].append(z["film_pad"][:T].astype(np.int64))
        D["wp"].append(wp)
        D["feet"].append(hz["feet"][:T])
        D["ok"].append(hz["ok"][:T])
        D["bab"].append(z["film_babble"][:T] if "film_babble" in z.files else np.zeros(T, bool))
        D["own"].append(z["film_note"][:T, 2] > 0 if "film_note" in z.files else np.zeros(T, bool))
        D["seg"].append(seg + e * 100000)
        D["ep"].append(np.full(T, e))
        D["t"].append(np.arange(T))
        if len(pg):
            pg[:, 0] += n0
            PG.append(pg)
        n0 += T
        print(f"{p.name} {T} frames {np.isfinite(wp[:, 0]).mean():.2f} wp {len(pg)} pg {time.time() - t0:.0f}s", flush=True)
    out = {k: (torch.cat(v) if k == "tok" else np.concatenate(v)) for k, v in D.items()}
    out["pg"] = np.concatenate(PG)
    out["names"] = [str(p) for p, _, _ in eps]
    return out


class Batches:
    def __init__(self, D, eps, rng, shuffle=False):
        self.D, self.rng, self.shuffle = D, rng, shuffle
        N = len(D["seg"])
        m = np.isin(D["ep"], eps)
        seg = D["seg"]
        ok = m & np.isfinite(D["wp"][:, 0])
        ok[:-60] &= (seg[:-60] == seg[CHUNK:N - 60 + CHUNK]) & (seg[:-60] == seg[11:N - 49])
        ok[-60:] = False
        self.idx = np.flatnonzero(ok)
        pg = D["pg"]
        pg = pg[m[pg[:, 0].astype(int)]]
        order = np.argsort(pg[:, 0], kind="stable")
        self.pg = pg[order]
        self.pg_start = np.searchsorted(self.pg[:, 0], np.arange(N))
        self.pg_end = np.searchsorted(self.pg[:, 0], np.arange(N), "right")
        self.chg = np.r_[True, np.any(D["pad"][1:] != D["pad"][:-1], 1)]

    def __call__(self, B, dev):
        D, r = self.D, self.rng
        s = r.choice(self.idx, B)
        seg = D["seg"]
        kg = r.integers(10, 61, B)
        for j in range(B):
            while seg[min(s[j] + kg[j], len(seg) - 1)] != seg[s[j]] and kg[j] > 10:
                kg[j] = max(10, kg[j] // 2)
        g = np.minimum(s + kg, len(seg) - 1)
        img_ok = seg[g] == seg[s]
        pt = np.full((B, 2), np.nan, np.float32)
        for j in range(B):
            a, b = self.pg_start[s[j]], self.pg_end[s[j]]
            if b > a:
                pt[j] = self.pg[r.integers(a, b), 2:4]
        use_pt = np.isfinite(pt[:, 0]) & ((r.random(B) < 0.5) | ~img_ok)
        use_img = ~use_pt & img_ok
        gi = g.copy()
        if self.shuffle:
            gi = gi[r.permutation(B)]
            pt = pt[r.permutation(B)]
            pt[~np.isfinite(pt[:, 0])] = 160
        acts = D["pad"][s[:, None] + np.arange(CHUNK)]
        w = 1 + 4 * self.chg[s[:, None] + np.arange(CHUNK)]
        T = lambda x: torch.as_tensor(x, device=dev)
        return {"tok": D["tok"][s].to(dev, non_blocking=True), "gtok": D["tok"][gi].to(dev, non_blocking=True), "use_img": T(use_img), "use_pt": T(use_pt),
                "pt": T(np.nan_to_num(pt, nan=160.0)), "wp": T(D["wp"][s]), "feet": T(D["feet"][s]), "ok": T(D["ok"][s]), "bab": T(D["bab"][s]), "stick": T(acts[..., 0]), "btn": T(acts[..., 1:].astype(np.float32)), "w": T(w.astype(np.float32)), "babk": T(D["bab"][s[:, None] + np.arange(CHUNK)]), "own": T(D["own"][s]), "ownk": T(D["own"][s[:, None] + np.arange(CHUNK)])}


def losses(net, b, tau=0.1, motor="all"):
    gcls, e_g = net.embed(b["gtok"])
    c_s, e_s = net.embed(b["tok"])
    logits = e_s @ e_g.T / tau
    raw_s, raw_g = F.normalize(b["tok"].float().mean(1), dim=-1), F.normalize(b["gtok"].float().mean(1), dim=-1)
    same = (raw_s @ raw_g.T > 0.97) & ~torch.eye(len(e_s), dtype=torch.bool, device=e_s.device)
    logits = logits.masked_fill(same, -1e4)
    nce =F.cross_entropy(logits[b["use_img"]], torch.arange(len(e_s), device=e_s.device)[b["use_img"]]) if b["use_img"].any() else logits.sum() * 0
    sel = b["use_img"] | b["use_pt"]
    wl_i, wo_i = net.waypoint(b["tok"], gcls=gcls, gtok=b["gtok"])
    wl_p, wo_p = net.waypoint(b["tok"], gpt=b["pt"])
    wl = torch.where(b["use_img"][:, None], wl_i, wl_p)
    wo = torch.where(b["use_img"][:, None, None], wo_i, wo_p)
    cell = cell_of(b["wp"])
    d_lab = b["wp"] - b["feet"]
    wt = 1 + 2 * (b["ok"] & (d_lab[:, 1] > -0.707 * d_lab.norm(dim=-1))).float()
    wce = (F.cross_entropy(wl[sel], cell[sel], reduction="none") * wt[sel]).sum() / wt[sel].sum() if sel.any() else wl.sum() * 0
    tgt_off = b["wp"] / 16 - torch.stack([cell % 20, cell // 20], -1) - 0.5
    woff = F.smooth_l1_loss(wo[torch.arange(len(cell)), cell][sel], tgt_off[sel]) if sel.any() else wl.sum() * 0
    sl, bl = net.act(b["tok"], b["wp"])
    w = b["w"] * {"all": 1, "babble": b["babk"], "own": b["babk"] | b["ownk"]}[motor]
    sce = (F.cross_entropy(sl.flatten(0, 1), b["stick"].flatten(), reduction="none") * w.flatten()).sum() / w.sum().clamp(min=1)
    bce = (F.binary_cross_entropy_with_logits(bl, b["btn"], reduction="none").mean(-1) * w).sum() / w.sum().clamp(min=1)
    return {"nce": nce, "wce": wce, "woff": woff, "sce": sce, "bce": bce}, (wl, wo, sel, sl)


@torch.no_grad()
def evaluate(net, D, eps, dev, n=4096, seed=1):
    net.eval()
    out = {}
    for mode in ("real", "shuffled_goal"):
        bat = Batches(D, eps, np.random.default_rng(seed), shuffle=mode != "real")
        rows = []
        for _ in range(n // 256):
            b = bat(256, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                L, (wl, wo, sel, sl) = losses(net, b)
                sx, _ = net.act(b["tok"], b["wp"][torch.randperm(len(b["wp"]), device=dev)])
            pred = decode_wp(wl.float(), wo.float())
            d_pred, d_lab = pred - b["feet"], b["wp"] - b["feet"]
            cos = F.cosine_similarity(d_pred, d_lab, dim=-1)
            far = sel & b["ok"] & (d_lab.norm(dim=-1) > 24)
            turn = far & (d_lab[:, 1] > -0.707 * d_lab.norm(dim=-1))
            hit = (cos > 0.707).float()
            st = b["stick"][:, 0]
            ce = lambda x, m: float(F.cross_entropy(x[m, 0].float(), st[m])) if m.any() else float("nan")
            bab = b["bab"]
            rows.append([float(L["wce"]), float((cos[far] > 0.707).float().mean()), float((pred - b["wp"]).norm(dim=-1)[sel].median()), float(L["nce"]),
                         ce(sl, bab), ce(sx, bab), ce(sl, ~bab), ce(sx, ~bab),
                         float((sl.argmax(-1)[:, 0] == st)[bab].float().mean()), float((sx.argmax(-1)[:, 0] == st)[bab].float().mean()),
                         float(hit[far & b["use_img"]].mean()), float(hit[far & b["use_pt"]].mean()), float(hit[turn & b["use_img"]].mean()), float(hit[turn & b["use_pt"]].mean()),
                         ce(sl, b["own"]), ce(sx, b["own"])])
        r = np.nanmean(rows, 0)
        out[mode] = {"wp_ce": round(r[0], 3), "wp_dir45": round(r[1], 3), "wp_err_px": round(r[2], 1), "nce": round(r[3], 3),
                     "motor_ce_babble": round(r[4], 3), "motor_ce_babble_wp_shuffled": round(r[5], 3), "motor_ce_policy": round(r[6], 3), "motor_ce_policy_wp_shuffled": round(r[7], 3),
                     "stick_acc_babble": round(r[8], 3), "stick_acc_babble_wp_shuffled": round(r[9], 3),
                     "wp_dir45_img": round(r[10], 3), "wp_dir45_pt": round(r[11], 3), "wp_dir45_img_turn": round(r[12], 3), "wp_dir45_pt_turn": round(r[13], 3), "motor_ce_own": round(r[14], 3), "motor_ce_own_wp_shuffled": round(r[15], 3)}
    net.train()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--frac", type=float, default=1.0)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--hud", default="runs/g4/C1/mind/body/hud_mask.npy")
    p.add_argument("--max-episodes", type=int, default=0)
    p.add_argument("--eval-only")
    p.add_argument("--rich", action="store_true")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--fuse", action="store_true")
    p.add_argument("--motor", default="all", choices=("all", "babble", "own"))
    p.add_argument("--train-from", nargs="+")
    p.add_argument("--init")
    p.add_argument("--held-from")
    a = p.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(q for r in a.runs for q in (Path(r) / "episodes").glob("e??_?????.npz"))
    if a.max_episodes:
        paths = paths[:a.max_episodes]
    eyes = Eyes(dev, (240, 320), batch_size=1)
    tokens = Tokens(eyes, ~np.load(a.hud))
    init = torch.load(a.init, weights_only=False) if a.init else None
    if init is not None:
        tokens.mu, tokens.W, tokens.keep = (init["tokens"][k].to(dev) for k in ("mu", "W", "keep"))
    if a.eval_only:
        ck = torch.load(a.eval_only, weights_only=False)
        tokens.mu, tokens.W, tokens.keep = (ck["tokens"][k].to(dev) for k in ("mu", "W", "keep"))
        held_names = set(torch.load(a.held_from, weights_only=False)["held"] if a.held_from else ck["held"])
        paths = [q for q in paths if str(q) in held_names]
        D = load(paths, tokens)
        net = Nav(**ck.get("cfg", {})).to(dev)
        net.load_state_dict(ck["net"])
        runs_of = np.array([Path(q).parent.parent.as_posix() for q in D["names"]])
        res = {"all": evaluate(net, D, np.arange(len(D["names"])), dev)} | {r: evaluate(net, D, np.flatnonzero(runs_of == r), dev) for r in sorted(set(runs_of))}
        print(json.dumps(res))
        (out / "eval.json").write_text(json.dumps(res, indent=1))
        sys.exit()
    held_of = lambda q: zlib.crc32(Path(q).name.encode() + Path(q).parent.parent.name.encode()) % 10 == 0
    D = load([q for q in paths if held_of(q) or a.train_from is None or any(q.parent.parent == Path(r) for r in a.train_from)], tokens)
    del eyes
    E = len(D["names"])
    rng = np.random.default_rng(0)
    is_held = np.array([held_of(q) for q in D["names"]])
    held = np.flatnonzero(is_held)
    src_ok = np.array([a.train_from is None or any(Path(q).parent.parent == Path(r) for r in a.train_from) for q in D["names"]])
    train = rng.permutation(np.flatnonzero(~is_held & src_ok))
    train = train[: max(1, int(len(train) * a.frac))]
    print(json.dumps({"episodes": E, "train": len(train), "held": len(held), "frames": len(D["seg"])}), flush=True)
    cfg = init.get("cfg", {}) if init is not None else {"rich": a.rich, "dropout": a.dropout, "fuse": a.fuse}
    print(json.dumps({"motor": a.motor, "init": a.init}), flush=True)
    net = Nav(**cfg).to(dev)
    if init is not None:
        net.load_state_dict(init["net"])
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=a.steps, pct_start=0.05)
    bat = Batches(D, train, rng, shuffle=a.shuffle)
    t0 = time.time()
    for step in range(a.steps):
        b = bat(a.batch, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            L, _ = losses(net, b, motor=a.motor)
            loss = L["nce"] + L["wce"] + L["woff"] + L["sce"] + L["bce"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == a.steps - 1:
            print(json.dumps({"step": step, "s": round(time.time() - t0), **{k: round(float(v), 3) for k, v in L.items()}}), flush=True)
        if step and step % 5000 == 0:
            print(json.dumps({"step": step, "held": evaluate(net, D, held, dev)}), flush=True)
    runs_of = np.array([Path(q).parent.parent.as_posix() for q in D["names"]])
    res = {"held": evaluate(net, D, held, dev), "held_by_run": {r: evaluate(net, D, held[runs_of[held] == r], dev) for r in sorted(set(runs_of[held]))} if len(set(runs_of[held])) > 1 else None, "train_eps": len(train), "shuffle": a.shuffle, "steps": a.steps, "motor": a.motor, "train_from": a.train_from, "init": a.init}
    print(json.dumps(res), flush=True)
    torch.save({"net": net.state_dict(), "tokens": tokens.state(), "held": [D["names"][i] for i in held], "result": res, "buttons": ("A", "B", "Z", "C_LEFT", "C_RIGHT"), "cfg": cfg}, out / "nav.pt")
    (out / "result.json").write_text(json.dumps(res, indent=1))
