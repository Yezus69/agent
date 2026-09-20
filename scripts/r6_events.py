import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import r4_coach as r4
from scripts import r6_field as F6
from scripts import r6_student as S6

OUT = ROOT / "runs/r6"
ROLLS = ["s3_true_0", "s3_true_1", "s3_true_2"]
WATER = r"WATER|SWIM|BREASTSTROKE|FLUTTER|DROWN|PLUNGE"


def yes_no():
    from safetensors import safe_open
    from transformers import AutoTokenizer
    snap = next(p for p in (Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots").iterdir() if p.is_dir())
    idx = json.load(open(snap / "model.safetensors.index.json"))["weight_map"]
    with safe_open(str(snap / idx["lm_head.weight"]), "pt") as f:
        U = f.get_tensor("lm_head.weight").float().numpy()
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    one = lambda w: tok.encode(w, add_special_tokens=False)
    ids = {w: one(w) for w in (" yes", " Yes", " no", " No")}
    assert all(len(v) == 1 for v in ids.values())
    return (U[ids[" yes"][0]] + U[ids[" Yes"][0]] - U[ids[" no"][0]] - U[ids[" No"][0]]) / 2


def load(probes):
    v = yes_no()
    E, F, T, A, MU = {}, {}, {}, {}, {}
    a = torch.load(OUT / "student_s3.pt", weights_only=False)
    tau = 0.2 * a["spread"]["true"]
    cells = {int(c): i for i, c in enumerate(S6.CELLS)}
    for r in ROLLS:
        z = np.load(OUT / f"roll_{r}.npz")
        games, n = z["act"].shape[1], z["q"].shape[0]
        q = z["q"]
        p = np.exp((q - q.max(2, keepdims=True)) / tau)
        MU[r] = 0.9 * p / p.sum(2, keepdims=True) + 0.1 / q.shape[2]
        act = z["act"][::10][:n]
        A[r] = np.array([[cells[int(act[k, g, 0])] + 8 * int(act[k, g, 1] > 0) for g in range(games)] for k in range(n)])
        T[r] = z["tel"][:-1:10][:n]
        E[r] = {p_: np.full((n, games), np.nan, np.float32) for p_ in probes}
        F[r] = np.zeros((n, games, 0), np.float32)
        names = [(g, c, f"prac{int(r.split('_')[-1]) % 2}_{r.replace('_', '')}x{g}_{c:03d}") for g in range(games) for c in range(n // 20)]
        feats = S6.dino([nm for _, _, nm in names]).astype(np.float32)
        F[r] = np.zeros((n, games, feats.shape[-1]), np.float32)
        for (g, c, nm), f in zip(names, feats):
            ks = [min(n - 1, 20 * c + w + 1) for w in range(20)]
            F[r][ks, g] = f
            for p_ in probes:
                E[r][p_][ks, g] = np.load(OUT / "p1" / f"z_{p_}" / f"{nm}.npz")["h"].astype(np.float32) @ v
    return E, F, T, A, MU


def gb(box="c2", water="c0", inside="c4"):
    probes = [box, water, inside]
    E, F, T, A, MU = load(probes)
    dlg = np.array([k for k, n in r4.NAMES.items() if "DIALOG" in n])
    wat = np.array([k for k, n in r4.NAMES.items() if re.search(WATER, n)])
    truth = {box: lambda t: np.isin(t["action"], dlg), water: lambda t: np.isin(t["action"], wat), inside: lambda t: t["level"] == 6}
    for p in probes:
        e = np.concatenate([E[r][p][1:].ravel() for r in ROLLS]); y = np.concatenate([truth[p](T[r])[1:].ravel() for r in ROLLS])
        print(f"coach coordinate {p}: AUC vs telemetry {roc_auc_score(y, e):.3f}  positives {int(y.sum())}/{len(y)}  P(yes)>0.5 precision {(y[e > 0].mean() if (e > 0).any() else float('nan')):.3f} recall {((e > 0) & y).sum() / max(1, y.sum()):.3f}")
    eps = [(r, g) for r in ROLLS for g in range(F[r].shape[1])]
    fold = {ep: i % 5 for i, ep in enumerate(eps)}
    X = np.concatenate([F[r][1:, g] for r, g in eps]); Y = np.concatenate([E[r][box][1:, g] for r, g in eps]); fo = np.concatenate([[fold[ep]] * (F[ep[0]].shape[0] - 1) for ep in eps])
    m, s = X.mean(0), X.std(0) + 1e-6
    Xs = (X - m) / s
    pred = np.zeros(len(Y), np.float32)
    for k in range(5):
        W = S6.ridge(np.c_[Xs[fo != k], np.ones((fo != k).sum())], Y[fo != k, None], 1e4)
        pred[fo == k] = (np.c_[Xs[fo == k], np.ones((fo == k).sum())] @ W)[:, 0]
    print(f"student-side detector of {box} (cross-fitted by episode): corr with coach coordinate {np.corrcoef(pred, Y)[0, 1]:.3f}")
    P, i = {}, 0
    for r, g in eps:
        n = F[r].shape[0] - 1
        P[(r, g)] = np.r_[np.nan, 1 / (1 + np.exp(-pred[i:i + n]))]; i += n
    rows = []
    for r, g in eps:
        p, n = P[(r, g)], F[r].shape[0]
        for k in range(2, n - 1):
            if p[k] > .9 and p[k - 1] > .9:
                a = A[r][k, g]
                rows.append((f"{r}:{g}", int(a >= 8), 1 / (8 * MU[r][k, g, a]), E[r][box][k, g] - E[r][box][k + 1, g], float(np.isin(T[r]["action"][k, g], dlg) and not np.isin(T[r]["action"][k + 1, g], dlg)), float(np.isin(T[r]["action"][k, g], dlg))))
    ep, arm, w, dcoord, dexit, indlg = map(np.asarray, zip(*rows))
    print(f"decisions flagged inside a text box by the student: {len(rows)} in {len(set(ep))} episodes; telemetry says dialog in {indlg.mean():.3f} of them; A arm {int(arm.sum())}, no-A {int((1 - arm).sum())}")

    def effect(w, y, arm):
        out = []
        for a_ in (1, 0):
            mk = arm == a_
            out.append(np.sum(w[mk] * y[mk]) / np.sum(w[mk]))
        return out[0] - out[1], out

    rng = np.random.default_rng(0)
    uniq = np.unique(ep)
    index = {u: np.flatnonzero(ep == u) for u in uniq}
    for name, y in (("clearance of the coach text-box coordinate at 1 s", dcoord), ("telemetry dialog exit at 1 s", dexit)):
        for cap in (20, np.inf):
            wc = np.minimum(w, cap)
            est, arms = effect(wc, y, arm)
            boot = []
            for _ in range(2000):
                ix = np.concatenate([index[u] for u in rng.choice(uniq, len(uniq))])
                boot.append(effect(wc[ix], y[ix], arm[ix])[0] if len(set(arm[ix])) == 2 else np.nan)
            ess = [float(np.sum(wc[arm == a_]) ** 2 / np.sum(wc[arm == a_] ** 2)) for a_ in (1, 0)]
            perm = []
            for _ in range(500):
                sh = arm.copy()
                for u in uniq:
                    sh[index[u]] = rng.permutation(sh[index[u]])
                perm.append(np.sum(wc[sh == 1] * y[sh == 1]) / np.sum(wc[sh == 1]) - np.sum(wc[sh == 0] * y[sh == 0]) / np.sum(wc[sh == 0]))
            print(f"{name} | cap {cap}: A {arms[0]:+.3f} vs no-A {arms[1]:+.3f}, effect {est:+.3f} [{np.nanpercentile(boot, 2.5):+.3f}, {np.nanpercentile(boot, 97.5):+.3f}], ESS A {ess[0]:.0f} no-A {ess[1]:.0f}, within-episode arm-shuffle 95th pct {np.percentile(perm, 95):+.3f}")


ALL = ["s3_true_0", "s3_true_1", "s3_true_2", "s3_shuffle_0", "s3_shuffle_1", "s3_shuffle_2", "s3_random_0", "s3_random_1", "s3_random_2", "s3b_true_10", "s3b_true_11", "s3b_shuffle_10", "s3b_shuffle_11", "s3b_random_10", "s3b_random_11", "s4_true_10", "s4_true_11", "s5_true_10", "s5_true_11", "s5_pracshuffle_10", "s5_pracshuffle_11", "s6_true_10", "s6_true_11"]
PROBES = ["c0", "c1", "c2", "c3", "c4"]


def detectors():
    v = yes_no()
    names = sorted(p.stem for p in (OUT / "p1/clips").glob("*.npz"))
    X = S6.dino(names).astype(np.float32).reshape(-1, 9984)
    Y = np.stack([np.concatenate([np.load(OUT / "p1" / f"z_{p}" / f"{n}.npz")["h"].astype(np.float32) @ v for n in names]) for p in PROBES], 1)
    m, s = X.mean(0), X.std(0) + 1e-6
    W = S6.ridge(np.c_[(X - m) / s, np.ones(len(X))], Y, 1e4)
    torch.save({"m": m, "s": s, "W": W}, OUT / "detectors.pt")
    print("detectors fitted on", len(X), "frames; train corr", [round(float(np.corrcoef((np.c_[(X - m) / s, np.ones(len(X))] @ W)[:, i], Y[:, i])[0, 1]), 3) for i in range(len(PROBES))])


def compact(*rolls):
    import cv2
    det = torch.load(OUT / "detectors.pt", weights_only=False)
    a = torch.load(OUT / "student_s3b.pt", weights_only=False)
    enc = S6.Encoder("cuda")
    dev = enc.device
    t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)
    fm, fs, head, UD, b, dm, ds, dW = t(a["fm"]), t(a["fs"]), t(a["head"]), t(a["UD"]), t(a["B"]["true"]), t(det["m"]), t(det["s"]), t(det["W"])
    inter = a["inter"]
    for r in rolls or ALL:
        dst = OUT / "compact" / f"{r}.npz"
        if dst.exists():
            continue
        z = np.load(OUT / f"roll_{r}.npz")
        jpg, off, games = z["jpg"].ravel(), z["off"], z["act"].shape[1]
        n = (len(off) - 1) // games
        out = np.zeros((n, games, 64 + len(PROBES) + len(UD)), np.float32)
        for k in range(n):
            rgb = np.stack([cv2.imdecode(jpg[off[k * games + g]:off[k * games + g + 1]], 1)[..., ::-1] for g in range(games)])
            out[k] = state(S6.pooled(enc, rgb), fm, fs, head, UD, b, inter, dm, ds, dW).cpu().numpy()
        dst.parent.mkdir(exist_ok=True)
        act = z["act"][::10][:n]
        cells = {int(c): i for i, c in enumerate(S6.CELLS)}
        np.savez(dst, x=out, a=np.array([[cells.get(int(act[k, g, 0]), 0) + 8 * int(act[k, g, 1] > 0) for g in range(games)] for k in range(n)]), tel=z["tel"][:-1:10][:n])
        print(r, flush=True)


def state(f, fm, fs, head, UD, b, inter, dm, ds, dW):
    zh = ((f - fm) / fs) @ head
    q = torch.stack([torch.cat([torch.ones(len(zh), 1, device=zh.device), zh, UD[d:d + 1].expand(len(zh), -1), (zh[:, inter, None] * UD[d:d + 1].expand(len(zh), -1)[:, None, :]).flatten(1)], 1) @ b for d in range(len(UD))], 1)
    e = torch.cat([(f - dm) / ds, torch.ones(len(f), 1, device=f.device)], 1) @ dW
    return torch.cat([zh, e, q], 1)


class QNet(torch.nn.Module):
    def __init__(self, nin, nact=16, hid=128):
        super().__init__()
        self.inp = torch.nn.Linear(nin + nact, hid)
        self.gru = torch.nn.GRU(hid, hid, batch_first=False)
        self.out = torch.nn.Linear(hid, 2 * nact)

    def forward(self, x, prev, h=None):
        y, h = self.gru(torch.relu(self.inp(torch.cat([x, torch.nn.functional.one_hot(prev, 16).float()], -1))), h)
        return self.out(y).unflatten(-1, (2, 16)), h


def fitq(tag="q1", shuffle="0", steps="3000", n="5", gamma="0.97"):
    steps, n, gamma = int(steps), int(n), float(gamma)
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    X, A, D = [], [], []
    for r in ALL:
        z = np.load(OUT / "compact" / f"{r}.npz")
        X.append(z["x"]); A.append(z["a"])
    X, A = np.concatenate(X, 1), np.concatenate(A, 1)
    mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-6
    p = 1 / (1 + np.exp(-X[..., 64:64 + len(PROBES)]))
    water, box = p[..., 0] > .9, p[..., 2] > .9
    done = np.stack([water[1:] & ~water[:-1], ~box[1:] & box[:-1]], 0)
    done = np.concatenate([done, np.zeros((2, 1) + done.shape[2:], bool)], 1)
    first = np.where(done[0].any(0), done[0].argmax(0), done.shape[1])
    if shuffle == "1":
        done = done[:, :, rng.permutation(done.shape[2])]
    print("episodes", X.shape[1], "with water-entry event", int(done[0].any(0).sum()), "box-cleared events", int(done[1].sum()))
    dev = "cuda"
    x = torch.as_tensor((X - mu) / sd, dtype=torch.float32, device=dev)
    a = torch.as_tensor(A, dtype=torch.long, device=dev)
    prev = torch.cat([torch.zeros_like(a[:1]), a[:-1]])
    d = torch.as_tensor(done, dtype=torch.float32, device=dev)
    alive = torch.as_tensor(np.arange(X.shape[0])[:, None] <= first[None], dtype=torch.float32, device=dev)
    net, tgt = QNet(X.shape[-1]).to(dev), QNet(X.shape[-1]).to(dev)
    tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    T = x.shape[0]
    for it in range(steps):
        ep = torch.as_tensor(rng.choice(x.shape[1], 128, replace=False), device=dev)
        logits, _ = net(x[:, ep], prev[:, ep])
        with torch.no_grad():
            qt = torch.sigmoid(tgt(x[:, ep], prev[:, ep])[0])
            pi = torch.softmax(torch.logit(qt.clamp(1e-4, 1 - 1e-4)) * torch.tensor([[-1.0], [1.0]], device=dev) / 0.5, -1)
            v = (pi * qt).sum(-1)
            y = torch.zeros(T, len(ep), 2, device=dev)
            for g in range(2):
                dg = d[g][:, ep]
                ret, live = torch.zeros(T, len(ep), device=dev), torch.ones(T, len(ep), device=dev)
                for j in range(n):
                    dj = torch.cat([dg[j:], torch.zeros(j, len(ep), device=dev)])
                    ret += live * gamma ** j * dj
                    live = live * (1 - dj)
                vj = torch.cat([v[n:, :, g], torch.zeros(n, len(ep), device=dev)]) * torch.cat([alive[n:, ep], torch.zeros(n, len(ep), device=dev)])
                y[..., g] = ret + live * gamma ** n * vj
        qa = logits.gather(-1, a[:, ep, None, None].expand(-1, -1, 2, 1))[..., 0]
        w = alive[:, ep, None].expand(-1, -1, 2)
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(qa, y.clamp(0, 1), reduction="none") * w).sum() / w.sum()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for pt, pn in zip(tgt.parameters(), net.parameters()):
                pt.mul_(.99).add_(.01 * pn)
        if it % 500 == 0 or it == steps - 1:
            print(it, round(float(loss), 5), "mean Q water", round(float(torch.sigmoid(qa[..., 0]).mean()), 4), "box", round(float(torch.sigmoid(qa[..., 1]).mean()), 4), flush=True)
    with torch.no_grad():
        lg = net(x, prev)[0]
        spread = [float((lg[..., g, :].max(-1).values - lg[..., g, :].mean(-1)).median()) for g in range(2)]
        abox = float((lg[..., 1, 8:].mean(-1) - lg[..., 1, :8].mean(-1))[torch.as_tensor(box, device=dev)].mean())
    print("spread", spread, "| mean A-minus-noA logit of the box head inside detected text boxes", round(abox, 3))
    torch.save({"net": net.state_dict(), "mu": mu, "sd": sd, "spread": spread, "nin": X.shape[-1]}, OUT / f"q_{tag}.pt")


def roll(arm="true", seed="20", games="32", ticks="1200", adapter="0", qtag="q1"):
    from couch.adapter.fleet import make
    games, ticks, seed = int(games), int(ticks), int(seed)
    det = torch.load(OUT / "detectors.pt", weights_only=False)
    a = torch.load(OUT / "student_s3b.pt", weights_only=False)
    qa = torch.load(OUT / f"q_{qtag + ('s' if arm == 'shuffle' else '')}.pt", weights_only=False)
    enc = S6.Encoder("cuda")
    dev = enc.device
    t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)
    fm, fs, head, UD, b, dm, ds, dW, mu, sd = t(a["fm"]), t(a["fs"]), t(a["head"]), t(a["UD"]), t(a["B"]["true"]), t(det["m"]), t(det["s"]), t(det["W"]), t(qa["mu"]), t(qa["sd"])
    net = QNet(qa["nin"]).to(dev).eval()
    net.load_state_dict(qa["net"])
    tau_r6, tau_q = 0.2 * a["spread"]["true"], [0.2 * s for s in qa["spread"]]
    cands = np.array(a["cands"])
    rng = np.random.default_rng([seed, 11])
    torch.manual_seed(seed)
    env = make(games, OUT / "sims" / f"ev_{arm}_{seed}", seed, shards=2, adapters=(int(adapter),), buttons=r4.BUTTONS, episode_ticks=ticks + 10, stagger=False, exe=r4.EXE)
    import cv2
    tel, acts, used, jpg, xs, feats, lgs, picks = [], [], [], [], [], [], [], []
    h, prev = None, torch.zeros(games, dtype=torch.long, device=dev)
    try:
        view = env.frames.copy()
        for k in range(ticks):
            if k % 10 == 0:
                with torch.no_grad():
                    f = S6.pooled(enc, view)
                    x = state(f, fm, fs, head, UD, b, a["inter"], dm, ds, dW)
                    jpg.append([cv2.imencode(".jpg", v[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])[1] for v in view])
                    xs.append(x.cpu().numpy()); feats.append(f.half().cpu().numpy())
                    lg, h = net(((x - mu) / sd)[None], prev[None], None if arm == "reset" else h)
                    lg = lg[0]
                    r6 = x[:, 64 + len(PROBES):]
                    steer = (r6 - r6.max(1, keepdim=True).values) / tau_r6
                    inbox = torch.sigmoid(x[:, 64 + 2]) > .9
                    ev = steer - (lg[:, 0] - lg[:, 0].mean(1, keepdim=True)) / tau_q[0]
                    bx = (lg[:, 1] - lg[:, 1].mean(1, keepdim=True)) / tau_q[1]
                    logits = steer if arm == "r6" else torch.where(inbox[:, None], bx, ev)
                    pick = torch.multinomial(torch.softmax(logits, 1), 1)[:, 0]
                    rnd = torch.as_tensor(rng.random(games) < 0.1, device=dev)
                    pick = torch.where(rnd, torch.as_tensor(rng.integers(0, len(cands), games), device=dev), pick)
                    prev = pick
                    lgs.append(logits.cpu().numpy()); picks.append(pick.cpu().numpy())
                    used.append(inbox.cpu().numpy())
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
    wat = np.array([c for c, n in r4.NAMES.items() if re.search(WATER, n)])
    dlg = np.array([c for c, n in r4.NAMES.items() if "DIALOG" in n])
    out = {"arm": arm, "qtag": qtag, "seed": seed, "games": games, "median_closest": float(np.median(d.min(0))), "entries": int(np.any(tel["level"] == 6, 0).sum()), "water_ticks": float(np.isin(tel["action"], wat).mean()), "dialog_ticks": float(np.isin(tel["action"], dlg).mean()), "ever_water": int(np.isin(tel["action"], wat).any(0).sum()), "box_detector_fired": float(np.mean(used))}
    np.savez(OUT / f"roll_ev_{qtag}_{arm}_{seed}.npz", tel=tel, act=np.asarray(acts), x=np.asarray(xs), f=np.asarray(feats), logits=np.asarray(lgs), pick=np.asarray(picks), jpg=np.concatenate([np.concatenate(r) for r in jpg]), off=np.cumsum([0] + [len(v) for r in jpg for v in r]))
    print(json.dumps(out))
    with open(OUT / "rolls_ev.jsonl", "a") as fh:
        fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
