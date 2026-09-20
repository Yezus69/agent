import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import r4_coach as r4
from scripts import r6_events as E
from scripts import r6_student as S6
from scripts import r7_cert as C7

OUT = E.OUT
R6 = slice(64 + len(E.PROBES), 64 + len(E.PROBES) + 16)


class QNet(torch.nn.Module):
    def __init__(self, nin, heads=3, nact=16, hid=128):
        super().__init__()
        self.inp = torch.nn.Linear(nin + nact, hid)
        self.gru = torch.nn.GRU(hid, hid, batch_first=False)
        self.out = torch.nn.Linear(hid, heads * nact)
        self.heads = heads

    def forward(self, x, prev, h=None):
        y, h = self.gru(torch.relu(self.inp(torch.cat([x, torch.nn.functional.one_hot(prev, 16).float()], -1))), h)
        return self.out(y).unflatten(-1, (self.heads, 16)), h


def policy(xraw, lg, tau_r6, tau, entry=1.0):
    r6 = xraw[..., R6]
    c = lambda j: (lg[..., j, :] - lg[..., j, :].mean(-1, keepdim=True)) / tau[j]
    ev = (r6 - r6.max(-1, keepdim=True).values) / tau_r6 - c(0) + float(entry) * c(2)
    if lg.shape[-2] > 3:
        ev = torch.where((torch.sigmoid(xraw[..., 64]) > .9)[..., None], c(3), ev)
    logits = torch.where((torch.sigmoid(xraw[..., 64 + 2]) > .9)[..., None], c(1), ev)
    return 0.9 * torch.softmax(logits, -1) + 0.1 / 16, logits


def spread(lg):
    return [0.2 * float((lg[..., j, :].max(-1).values - lg[..., j, :].mean(-1)).median()) + 1e-6 for j in range(lg.shape[-2])]


def data(new=""):
    clf, d = C7.fit2("full", "0", "c4")
    X, A, F, src = [], [], [np.load(OUT / "cls_old.npy").astype(np.float32)], []
    for f in sorted((OUT / "compact").glob("*.npz")):
        z = np.load(f)
        X.append(z["x"]); A.append(z["a"]); src += [0] * z["x"].shape[1]
    MU = [np.full(X_.shape[:2], np.nan, np.float32) for X_ in X]
    for k, name in enumerate(n_ for n_ in new.split(",") if n_):
        z = np.load(OUT / f"roll_ev_{name}.npz")
        p = torch.softmax(torch.as_tensor(z["logits"]), -1).numpy() * 0.9 + 0.1 / 16
        X.append(z["x"]); A.append(z["pick"]); F.append(z["f"][..., :768].astype(np.float32)); src += [k + 1] * z["x"].shape[1]
        MU.append(np.take_along_axis(p, z["pick"][..., None], -1)[..., 0])
    X, A, F, MU, src = np.concatenate(X, 1), np.concatenate(A, 1), np.concatenate(F, 1), np.concatenate(MU, 1), np.array(src)
    n, G = A.shape
    cert = C7.first_run(clf.predict_proba(((F - d["mu"]) / d["sd"]).reshape(-1, 768))[:, 1].reshape(n, G) > .5)
    p = 1 / (1 + np.exp(-X[..., 64:64 + len(E.PROBES)]))
    water, box = p[..., 0] > .9, p[..., 2] > .9
    done = np.zeros((4, n, G), bool)
    done[3, :-2] = water[:-2] & ~water[1:-1] & ~water[2:]
    done[0, :-1] = water[1:] & ~water[:-1]
    done[1, :-1] = ~box[1:] & box[:-1]
    g = np.flatnonzero(cert > 0)
    done[2, cert[g] - 1, g] = True
    end = done[0] | done[2]
    first = np.where(end.any(0), end.argmax(0), n)
    w2 = torch.load(OUT / "det_water2.pt", weights_only=False)
    return X, A, MU, src, done, first, water, 1 / (1 + np.exp(-(((F - w2["mu"]) / w2["sd"]) @ w2["w"] + w2["b"])))


def fit(tag, new="", shuffle="0", steps="3000", gamma="0.97", hold="", init="q2", only="", heads="3"):
    steps, gamma = int(steps), float(gamma)
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    X, A, MU, src, done, first, water, _ = data(",".join(n_ for n_ in (new, hold) if n_))
    heads = int(heads)
    done = done[:heads]
    nh = len([n_ for n_ in hold.split(",") if n_])
    train = src <= src.max() - nh
    if shuffle == "x":
        g = np.flatnonzero(train)
        done[3][:, g] = done[3][:, rng.permutation(g)]
    if shuffle == "1":
        ids = [k + 1 for k, n_ in enumerate(n_ for n_ in new.split(",") if n_) if n_.startswith(only)]
        g = np.flatnonzero(train & np.isin(src, ids))
        done[:, :, g] = done[:, :, rng.permutation(g)]
    q2 = torch.load(OUT / f"q_{init}.pt", weights_only=False)
    a6 = torch.load(OUT / "student_s3b.pt", weights_only=False)
    tau_r6 = 0.2 * a6["spread"]["true"]
    dev = "cuda"
    xr = torch.as_tensor(X, dtype=torch.float32, device=dev)
    x = (xr - torch.as_tensor(q2["mu"], device=dev)) / torch.as_tensor(q2["sd"], device=dev)
    a = torch.as_tensor(A, dtype=torch.long, device=dev)
    prev = torch.cat([torch.zeros_like(a[:1]), a[:-1]])
    d = torch.as_tensor(done, dtype=torch.float32, device=dev)
    alive = torch.as_tensor(np.arange(X.shape[0])[:, None] <= first[None], dtype=torch.float32, device=dev)
    net, tgt = QNet(X.shape[-1], heads).to(dev), QNet(X.shape[-1], heads).to(dev)
    scope = torch.stack([alive] * 3 + [torch.as_tensor(water, dtype=torch.float32, device=dev)][:heads - 3], -1)
    sd = net.state_dict()
    for k, v in q2["net"].items():
        if k.startswith("out."):
            sd[k][:len(v)] = v
        else:
            sd[k] = v
    net.load_state_dict(sd); tgt.load_state_dict(sd)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    pool = np.flatnonzero(train)
    print(tag, "train episodes", len(pool), "of which new", int((src[pool] > 0).sum()), "| events water", int(done[0][:, pool].sum()), "box", int(done[1][:, pool].sum()), "entry", int(done[2][:, pool].sum()), "water cleared", int(done[3][:, pool].sum()) if heads > 3 else 0, "in-water steps", int(water[:, pool].sum()), flush=True)
    for it in range(steps):
        ep = torch.as_tensor(rng.choice(pool, 128, replace=False), device=dev)
        logits, _ = net(x[:, ep], prev[:, ep])
        with torch.no_grad():
            lt = tgt(x[:, ep], prev[:, ep])[0]
            pi, _ = policy(xr[:, ep], lt, tau_r6, spread(lt), it >= 500 or init != "q2")
            v = (pi[..., None, :] * torch.sigmoid(lt)).sum(-1)
            nxt = torch.cat([v[1:], torch.zeros_like(v[:1])]) * torch.cat([scope[1:, ep], torch.zeros_like(scope[:1, ep])])
            dd = d[:, :, ep].permute(1, 2, 0)
            y = dd + gamma * (1 - dd) * nxt
        qa = logits.gather(-1, a[:, ep, None, None].expand(-1, -1, heads, 1))[..., 0]
        w = scope[:, ep]
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(qa, y.clamp(0, 1), reduction="none") * w).sum() / w.sum()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for pt, pn in zip(tgt.parameters(), net.parameters()):
                pt.mul_(.99).add_(.01 * pn)
        if it % 500 == 0 or it == steps - 1:
            print(it, round(float(loss), 5), "mean Q", [round(float((torch.sigmoid(qa[..., j]) * w[..., j]).sum() / w[..., j].sum()), 4) for j in range(heads)], flush=True)
    with torch.no_grad():
        tau = spread(net(x[:, pool], prev[:, pool])[0])
    torch.save({"net": net.state_dict(), "mu": q2["mu"], "sd": q2["sd"], "tau": tau, "nin": X.shape[-1]}, OUT / f"q_{tag}.pt")
    print("tau", tau)


def fitu(tag, new="", shuffle="0", steps="3000", gamma="0.97", init="r3", only=""):
    steps, gamma = int(steps), float(gamma)
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    X, A, MU, src, done, first, water, cost = data(new)
    n, G = A.shape
    done = done[:3].copy()
    done[0] = False
    alive = np.arange(n)[:, None] <= np.where(done[2].any(0), done[2].argmax(0), n)[None]
    if shuffle == "1":
        ids = [k + 1 for k, n_ in enumerate(n_ for n_ in new.split(",") if n_) if n_.startswith(only)]
        g = np.flatnonzero(np.isin(src, ids))
        pm = rng.permutation(g)
        done[:, :, g], cost[:, g] = done[:, :, pm], cost[:, pm]
    q0 = torch.load(OUT / f"q_{init}.pt", weights_only=False)
    a6 = torch.load(OUT / "student_s3b.pt", weights_only=False)
    tau_r6 = 0.2 * a6["spread"]["true"]
    dev = "cuda"
    xr = torch.as_tensor(X, dtype=torch.float32, device=dev)
    x = (xr - torch.as_tensor(q0["mu"], device=dev)) / torch.as_tensor(q0["sd"], device=dev)
    a = torch.as_tensor(A, dtype=torch.long, device=dev)
    prev = torch.cat([torch.zeros_like(a[:1]), a[:-1]])
    d = torch.as_tensor(done, dtype=torch.float32, device=dev).permute(1, 2, 0)
    c = torch.as_tensor(cost, dtype=torch.float32, device=dev)
    al = torch.as_tensor(alive, dtype=torch.float32, device=dev)
    net, tgt = QNet(X.shape[-1]).to(dev), QNet(X.shape[-1]).to(dev)
    net.load_state_dict({k: v[:48] if k.startswith("out.") else v for k, v in q0["net"].items()}); tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    print(tag, "episodes", G, "| mean water cost", round(float(cost[alive].mean()), 3), "| entry events", int(done[2].sum()), flush=True)
    for it in range(steps):
        ep = torch.as_tensor(rng.choice(G, 128, replace=False), device=dev)
        logits, _ = net(x[:, ep], prev[:, ep])
        with torch.no_grad():
            lt = tgt(x[:, ep], prev[:, ep])[0]
            pi, _ = policy(xr[:, ep], lt, tau_r6, spread(lt))
            v = (pi[..., None, :] * torch.sigmoid(lt)).sum(-1)
            nxt = torch.cat([v[1:], torch.zeros_like(v[:1])]) * torch.cat([al[1:, ep], torch.zeros_like(al[:1, ep])])[..., None]
            y = d[:, ep] + gamma * (1 - d[:, ep]) * nxt
            y[..., 0] = (1 - gamma) * torch.cat([c[1:, ep], torch.zeros_like(c[:1, ep])]) + gamma * nxt[..., 0]
        qa = logits.gather(-1, a[:, ep, None, None].expand(-1, -1, 3, 1))[..., 0]
        w = al[:, ep, None].expand(-1, -1, 3)
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(qa, y.clamp(0, 1), reduction="none") * w).sum() / w.sum()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for pt, pn in zip(tgt.parameters(), net.parameters()):
                pt.mul_(.99).add_(.01 * pn)
        if it % 1000 == 0 or it == steps - 1:
            print(it, round(float(loss), 5), "mean Q", [round(float((torch.sigmoid(qa[..., j]) * w[..., j]).sum() / w[..., j].sum()), 4) for j in range(3)], flush=True)
    with torch.no_grad():
        lg = net(x, prev)[0]
        tau = spread(lg)
        inw = torch.as_tensor(cost > .5, device=dev) & (al > 0)
        print("tau", tau, "| in water: spread of the water-cost head", round(float((lg[..., 0, :].max(-1).values - lg[..., 0, :].min(-1).values)[inw].median()), 3), "of the entry head", round(float((lg[..., 2, :].max(-1).values - lg[..., 2, :].min(-1).values)[inw].median()), 3))
    torch.save({"net": net.state_dict(), "mu": q0["mu"], "sd": q0["sd"], "tau": tau, "nin": X.shape[-1]}, OUT / f"q_{tag}.pt")


def gate(label, spec, lam="1"):
    a6 = torch.load(OUT / "student_s3b.pt", weights_only=False)
    Us, W1, W5, Ms, KL = [], [], [], [], []
    for part in spec.split(";"):
        tag, hold, new = part.split(":")
        X, A, MU, src, done, first, water, _ = data(",".join(n_ for n_ in (new, hold) if n_))
        g = np.flatnonzero(src > src.max() - len(hold.split(",")))
        n = X.shape[0]
        alive = (np.arange(n)[:, None] <= first[None])[:, g]
        U, live = np.zeros((n, len(g)), np.float32), np.ones((n, len(g)), np.float32)
        for j in range(5):
            e2, e0 = np.roll(done[2][:, g], -j, 0), np.roll(done[0][:, g], -j, 0)
            e2[n - j:], e0[n - j:] = False, False
            U += live * (e2.astype(np.float32) - e0)
            live = live * ~(e2 | e0)
        q = torch.load(OUT / f"q_{tag}.pt", weights_only=False)
        net = QNet(q["nin"], len(q["net"]["out.bias"]) // 16).eval()
        net.load_state_dict(q["net"])
        with torch.no_grad():
            xr = torch.as_tensor(X[:, g], dtype=torch.float32)
            a = torch.as_tensor(A[:, g], dtype=torch.long)
            lg = net((xr - torch.as_tensor(q["mu"])) / torch.as_tensor(q["sd"]), torch.cat([torch.zeros_like(a[:1]), a[:-1]]))[0]
            pi = policy(xr, lg, 0.2 * a6["spread"]["true"], q["tau"], float(lam))[0].gather(-1, a[..., None])[..., 0].numpy()
        w1 = pi / MU[:, g]
        w5 = np.ones_like(w1)
        for j in range(5):
            s_ = np.roll(w1, -j, 0); s_[n - j:] = 1
            w5 *= np.where(np.roll(alive, -j, 0), s_, 1)
        Us.append(U); W1.append(w1); W5.append(np.minimum(w5, 20)); Ms.append(alive & (np.arange(n)[:, None] < n - 5))
    U, m = np.concatenate(Us, 1), np.concatenate(Ms, 1)
    np.savez(OUT / f"r7_gate_{label}_{lam}.npz", U=U, m=m, w1=np.concatenate(W1, 1), w5=np.concatenate(W5, 1))
    rng = np.random.default_rng(0)
    for name, w in (("one-step", np.concatenate(W1, 1)), ("five-step", np.concatenate(W5, 1))):
        est = lambda ix: float((w[:, ix] * U[:, ix] * m[:, ix]).sum() / (w[:, ix] * m[:, ix]).sum() - (U[:, ix] * m[:, ix]).sum() / m[:, ix].sum())
        boot = [est(rng.integers(0, U.shape[1], U.shape[1])) for _ in range(2000)]
        ww = (w * m).ravel()
        print(f"{label} {name}: utility advantage over behaviour {est(np.arange(U.shape[1])):+.4f} [{np.percentile(boot, 2.5):+.4f}, {np.percentile(boot, 97.5):+.4f}] ESS {ww.sum() ** 2 / (ww ** 2).sum():.0f} of {int(m.sum())} windows in {U.shape[1]} episodes")


def roll(tag, seed="40", games="32", ticks="1200", adapter="0", lam="1", lob="", arm="true"):
    import cv2
    from couch.adapter.fleet import make
    games, ticks, seed = int(games), int(ticks), int(seed)
    det = torch.load(OUT / "detectors.pt", weights_only=False)
    a = torch.load(OUT / "student_s3b.pt", weights_only=False)
    qa = torch.load(OUT / f"q_{tag}.pt", weights_only=False)
    enc = S6.Encoder("cuda")
    dev = enc.device
    t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)
    fm, fs, head, UD, b, dm, ds, dW, mu, sd = t(a["fm"]), t(a["fs"]), t(a["head"]), t(a["UD"]), t(a["B"]["true"]), t(det["m"]), t(det["s"]), t(det["W"]), t(qa["mu"]), t(qa["sd"])
    net = QNet(qa["nin"], len(qa["net"]["out.bias"]) // 16).to(dev).eval()
    net.load_state_dict(qa["net"])
    cands = np.array(a["cands"])
    scopes = []
    if lob:
        clf, dd = C7.fit2("full", "0", "c4")
        cw, cb, cmu, csd = t(clf.coef_[0]), float(clf.intercept_[0]), t(dd["mu"]), t(dd["sd"])
        w2 = torch.load(OUT / "det_water2.pt", weights_only=False)
        ww, wb, wmu, wsd = t(w2["w"]), float(w2["b"]), t(w2["mu"]), t(w2["sd"])
        for part in lob.split(","):
            sc, nouns = part.split(":") if ":" in part else ("inside", part)
            for noun in nouns.split(">"):
                sl = torch.load(OUT / f"student_lob_{noun.rstrip('~')}.pt", weights_only=False)
                scopes.append((sc, t(sl["fm"]), t(sl["fs"]), t(sl["head"]), t(sl["bs" if arm == "shuffle" or noun.endswith("~") else "b"]), t(sl["UD"]), sl["spread"], t(sl.get("ym", np.zeros(7))), t(sl.get("ys", np.ones(7))), noun != nouns.split(">")[0]))
        run, inside = torch.zeros(games, device=dev), torch.zeros(games, dtype=torch.bool, device=dev)
        dc = torch.load(OUT / "det_course.pt", weights_only=False) if "course:" in lob else None
        crun, course = torch.zeros(games, device=dev), torch.zeros(games, dtype=torch.bool, device=dev)
    rng = np.random.default_rng([seed, 11])
    torch.manual_seed(seed)
    env = make(games, OUT / "sims" / f"r7_{tag}_l{lam}_{lob.replace(':', '-').replace(',', '+').replace('>', '.').replace('~', 'x')}{arm if lob else ''}_{seed}", seed, shards=2, adapters=(int(adapter),), buttons=r4.BUTTONS, episode_ticks=ticks + 10, stagger=False, exe=r4.EXE)
    tel, acts, jpg, xs, feats, lgs, picks = [], [], [], [], [], [], []
    h, prev = None, torch.zeros(games, dtype=torch.long, device=dev)
    try:
        view = env.frames.copy()
        for k in range(ticks):
            if k % 10 == 0:
                with torch.no_grad():
                    f = S6.pooled(enc, view)
                    x = E.state(f, fm, fs, head, UD, b, a["inter"], dm, ds, dW)
                    lg, h = net(((x - mu) / sd)[None], prev[None], h)
                    logits = policy(x, lg[0], 0.2 * a["spread"]["true"], qa["tau"], float(lam))[1]
                    if lob:
                        hit = (((f[:, :768] - cmu) / csd) @ cw + cb) > 0
                        run = (run + 1) * hit
                        inside |= run >= 3
                        inwater = ((((f[:, :768] - wmu) / wsd) @ ww + wb) > 0) & ~inside
                        if dc is not None:
                            crun = (crun + 1) * ((((f[:, :768] - t(dc["mu"])) / t(dc["sd"])) @ t(dc["w"]) + float(dc["b"])) > 0)
                            course |= crun >= 3
                        for sc, lfm, lfs, lhead, lb, lUD, lsp, lym, lys, gated in scopes:
                            yh = torch.cat([(f - lfm) / lfs, torch.ones(games, 1, device=dev)], 1) @ lhead
                            seen = torch.softmax((yh * lys + lym)[:, 4:], 1)[:, 2] < .5 if gated else torch.ones(games, dtype=torch.bool, device=dev)
                            q = torch.stack([torch.cat([torch.ones(games, 1, device=dev), yh, lUD[d:d + 1].expand(games, -1), (yh[:, :, None] * lUD[d:d + 1].expand(games, -1)[:, None, :]).flatten(1)], 1) @ lb for d in range(len(lUD))], 1)
                            logits = torch.where(({"inside": inside & ~course, "course": course}.get(sc, inwater) & seen)[:, None], (q - q.max(1, keepdim=True).values) / (0.2 * lsp), logits)
                    pick = torch.multinomial(torch.softmax(logits, 1), 1)[:, 0]
                    rnd = torch.as_tensor(rng.random(games) < 0.1, device=dev)
                    pick = torch.where(rnd, torch.as_tensor(rng.integers(0, len(cands), games), device=dev), pick)
                    prev = pick
                    jpg.append([cv2.imencode(".jpg", v[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])[1] for v in view])
                    xs.append(x.cpu().numpy()); feats.append(f.half().cpu().numpy()); lgs.append(logits.cpu().numpy()); picks.append(pick.cpu().numpy())
                p = pick.cpu().numpy()
                stick, button = S6.CELLS[cands[p, 0]], cands[p, 1]
            act = np.zeros((games, 4), int)
            act[:, 0] = stick
            if k % 10 < 3:
                act[np.flatnonzero(button), button[button > 0]] = 1
            tel.append(env.telem()); acts.append(act)
            view = env.step(act).copy()
        tel.append(env.telem())
    finally:
        env.close()
    tel = np.asarray(tel)
    d = np.where(tel["level"] == 16, np.hypot(tel["x"] - r4.DOOR[0], tel["z"] - r4.DOOR[1]), np.inf)
    wat = np.array([c for c, n in r4.NAMES.items() if re.search(E.WATER, n)])
    dlg = np.array([c for c, n in r4.NAMES.items() if "DIALOG" in n])
    door = np.array([c for c, n in r4.NAMES.items() if "DOOR" in n])
    ins = tel["level"] == 6
    extra = {"bob_entries": int(np.any(tel["level"] == 9, 0).sum()), "levels": np.unique(tel["level"]).tolist(), "games_opening_a_door_inside": int((np.isin(tel["action"], door) & ins).any(0).sum()), "door_names": sorted({r4.NAMES[int(c)] for c in np.unique(tel["action"][ins]) if int(c) in set(door.tolist())})}
    out = {"arm": tag + (f"+{lob}:{arm}" if lob else ""), "lam": float(lam), "ticks": ticks, "seed": seed, "games": games, "median_closest": float(np.median(d.min(0))), "entries": int(np.any(tel["level"] == 6, 0).sum()), "water_ticks": float(np.isin(tel["action"], wat).mean()), "dialog_ticks": float(np.isin(tel["action"], dlg).mean()), "ever_water": int(np.isin(tel["action"], wat).any(0).sum()), **extra}
    np.savez(OUT / f"roll_ev_{tag}_l{lam}_{(lob.replace(':', '-').replace(',', '+').replace('>', '.').replace('~', 'x') + arm + '_') if lob else ''}{seed}.npz", tel=tel, act=np.asarray(acts), x=np.asarray(xs), f=np.asarray(feats), logits=np.asarray(lgs), pick=np.asarray(picks), jpg=np.concatenate([np.concatenate(r) for r in jpg]), off=np.cumsum([0] + [len(v) for r in jpg for v in r]))
    print(json.dumps(out))
    with open(OUT / "rolls_r7.jsonl", "a") as fh:
        fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
