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

OUT = ROOT / "runs/r6"
WATER = r"WATER|SWIM|BREASTSTROKE|FLUTTER|DROWN|PLUNGE"


def load():
    X, T = [], []
    for f in sorted((OUT / "compact").glob("*.npz")):
        z = np.load(f)
        X.append(z["x"][..., :69]); T.append(z["tel"])
    X, T = np.concatenate(X, 1), np.concatenate(T, 1)
    return X, (X - X.mean((0, 1))) / (X.std((0, 1)) + 1e-6), T


def change(Z):
    n = Z.shape[0]
    C = np.full(Z.shape[:2], -np.inf, np.float32)
    iu = np.triu_indices(5, 1)
    for t in range(4, n - 5):
        P, R = Z[t - 4:t + 1], Z[t + 1:t + 6]
        d = lambda a, b: np.linalg.norm(a[:, None] - b[None], axis=-1)
        pr = np.median(d(P, R).reshape(25, -1), 0)
        pp, rr = np.median(d(P, P)[iu], 0), np.median(d(R, R)[iu], 0)
        C[t] = pr - 0.5 * (pp + rr)
    return C


def certs(C, thr, sem):
    n, G = C.shape
    out = np.full(G, -1)
    ok = np.zeros_like(sem)
    for t in range(n - 4):
        ok[t] = sem[t + 1:t + 5].sum(0) >= 3
    hit = (C >= thr) & ok
    out[hit.any(0)] = hit.argmax(0)[hit.any(0)]
    return out


def score(c, e):
    true = int(((c >= 0) & (e >= 0) & (np.abs(c - e) <= 3)).sum())
    return true, int((c >= 0).sum()) - true


def f1():
    X, Z, T = load()
    n, G = Z.shape[:2]
    inside = T["level"] == 6
    e = np.where(inside.any(0), inside.argmax(0), -1)
    C = change(Z)
    thr = np.percentile(C[np.isfinite(C)], 99)
    sem = 1 / (1 + np.exp(-X[..., 68])) > .9
    c = certs(C, thr, sem)
    print(f"episodes {G} entries {(e >= 0).sum()} threshold {thr:.2f} | PRIMARY true {score(c, e)[0]} false {score(c, e)[1]}")
    for g in np.flatnonzero((c >= 0) | (e >= 0)):
        if e[g] >= 0 or c[g] >= 0:
            tag = "TRUE" if e[g] >= 0 and c[g] >= 0 and abs(c[g] - e[g]) <= 3 else ("MISS" if c[g] < 0 else "FALSE")
            if tag != "TRUE" or e[g] >= 0:
                print(f"  game {g} entry {e[g]} cert {c[g]} {tag}")
    rng = np.random.default_rng(0)
    perm, circ = [], []
    for _ in range(200):
        perm.append(score(certs(C, thr, sem[:, rng.permutation(G)]), e))
        sh = np.stack([np.roll(sem[:, g], rng.integers(10, 111)) for g in range(G)], 1)
        circ.append(score(certs(C, thr, sh), e))
    for name, r in (("episode-permuted c4", perm), ("circular-shifted c4", circ)):
        r = np.array(r)
        print(f"control {name}: true mean {r[:, 0].mean():.2f} max {r[:, 0].max()} | false mean {r[:, 1].mean():.1f}")
    wat = np.isin(T["action"], [k for k, v in r4.NAMES.items() if re.search(WATER, v)])
    dlg = np.isin(T["action"], [k for k, v in r4.NAMES.items() if "DIALOG" in v])
    best = C.argmax(0)
    order = np.argsort(-C.max(0))[:20]
    kinds = []
    for g in order:
        t = best[g]
        a, b = slice(max(0, t - 4), t + 1), slice(t + 1, t + 6)
        kinds.append("entry" if e[g] >= 0 and abs(t - e[g]) <= 3 else "water_entry" if wat[b, g].mean() > .5 and wat[a, g].mean() < .5 else "dialog" if dlg[b, g].mean() > .5 or dlg[a, g].mean() > .5 else "other")
    print("top-20 passive cuts (one per episode):", {k: kinds.count(k) for k in set(kinds)})
    rank = {int(g): int((C.max(0) > C[max(0, e[g] - 3):e[g] + 4, g].max()).sum()) for g in np.flatnonzero(e >= 0)}
    print("rank of each entry's cut among per-episode maxima:", sorted(rank.values()))
    near = (T["level"] == 16) & (np.hypot(T["x"] - r4.DOOR[0], T["z"] - r4.DOOR[1]) < 3000)
    print(f"c4 logit AUC interior vs forecourt(<3000): {roc_auc_score(np.r_[np.ones(inside.sum()), np.zeros(near.sum())], np.r_[X[..., 68][inside], X[..., 68][near]]):.3f}  mean inside {X[..., 68][inside].mean():.2f} forecourt {X[..., 68][near].mean():.2f} elsewhere {X[..., 68][~inside & ~near].mean():.2f}")
    m4 = np.stack([X[j:n - 3 + j, :, 68] for j in range(4)]).min(0).max(0)
    print("semantic-record rank of entry episodes among 736:", sorted(int((m4 > m4[g]).sum()) for g in np.flatnonzero(e >= 0)))


def cls_old():
    import cv2
    from scripts import r6_student as S6
    enc = S6.Encoder("cuda")
    out = []
    for r in sorted(q.stem for q in (OUT / "compact").glob("*.npz")):
        z = np.load(OUT / f"roll_{r}.npz")
        jpg, off, games = z["jpg"].ravel(), z["off"], z["act"].shape[1]
        n = (len(off) - 1) // games
        f = np.zeros((n, games, 768), np.float16)
        for k in range(n):
            rgb = np.stack([cv2.imdecode(jpg[off[k * games + g]:off[k * games + g + 1]], 1)[..., ::-1] for g in range(games)])
            with torch.no_grad():
                f[k] = S6.pooled(enc, rgb)[:, :768].half().cpu().numpy()
        out.append(f)
        print(r, flush=True)
    np.save(OUT / "cls_old.npy", np.concatenate(out, 1))


def record(c4):
    n = c4.shape[0]
    m = np.stack([c4[j:n - 3 + j] for j in range(4)]).min(0)
    return m.max(0), m.argmax(0)


def disc(K="256", thr="2.5", rare="0.05"):
    from sklearn.cluster import MiniBatchKMeans
    K, thr, rare = int(K), float(thr), float(rare)
    X, Z, T = load()
    F = np.load(OUT / "cls_old.npy").astype(np.float32)
    n, G = F.shape[:2]
    mu, sd = F.reshape(-1, 768).mean(0), F.reshape(-1, 768).std(0) + 1e-6
    km = MiniBatchKMeans(K, random_state=0, n_init=3, batch_size=4096).fit(((F - mu) / sd).reshape(-1, 768))
    lab = km.labels_.reshape(n, G)
    freq = np.array([len(np.unique(np.nonzero(lab == k)[1])) for k in range(K)]) / G
    m4, t4 = record(X[..., 68])
    inside = T["level"] == 6
    cand = np.flatnonzero(m4 >= thr)
    rows = []
    for g in cand:
        fr = float(np.median(freq[lab[t4[g]:t4[g] + 4, g]]))
        rows.append((int(g), int(t4[g]), round(float(m4[g]), 2), round(fr, 3), bool(inside[t4[g] + 3, g])))
        print(rows[-1])
    keep = [r for r in rows if r[3] < rare]
    print(f"candidates {len(rows)} truly inside at record {sum(r[4] for r in rows)} | after rarity < {rare}: {len(keep)} of which true {sum(r[4] for r in keep)} | entries in history {int(inside.any(0).sum())}")
    print("interior frames by cluster episode-frequency quantiles", np.percentile(freq[lab[inside]], [5, 50, 95]).round(3), "| forecourt<3000", np.percentile(freq[lab[(T['level'] == 16) & (np.hypot(T['x'] - r4.DOOR[0], T['z'] - r4.DOOR[1]) < 3000)]], [5, 50, 95]).round(3))
    fr4 = np.median(np.stack([freq[lab[j:n - 3 + j]] for j in range(4)]), 0)
    order = np.lexsort((np.random.default_rng(0).random(G), fr4.min(0)))[:len(rows)]
    rarec = np.array([(int(g), int(fr4[:, g].argmin())) for g in order])
    print("rarity-only proposals truly inside at record:", int(sum(inside[min(t + 3, n - 1), g] for g, t in rarec)), "of", len(rarec))
    np.savez(OUT / "r7_disc.npz", mu=mu, sd=sd, centers=km.cluster_centers_, freq=freq, lab=lab, cand=np.array([r[:2] for r in rows]), keep=np.array([r[:2] for r in keep]), rarec=rarec)


def chat(url, msg, schema):
    import requests
    body = {"messages": [{"role": "user", "content": msg}], "max_tokens": 2500, "temperature": 0, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": True}, "response_format": {"type": "json_schema", "json_schema": {"name": "r", "schema": schema}}}
    return json.loads(requests.post(url + "/v1/chat/completions", json=body, timeout=3600).json()["choices"][0]["message"]["content"])


def coach(mode="c4", step="enter the castle", url="http://127.0.0.1:8091"):
    from concurrent.futures import ThreadPoolExecutor
    from scripts import r6_coach as C6
    obj = lambda *k: {"type": "object", "properties": {a: {"type": "string"} for a in k}, "required": list(k)}
    contract = chat(url, [{"type": "text", "text": f'A student is learning to play Super Mario 64 from power-on. The current plan step is: "{step}". Without seeing any frame, answer with JSON: "complete": one sentence on what the screen shows once this step is truly complete; "lookalike": one sentence on what a near miss that is NOT complete could look like.'}], obj("complete", "lookalike"))
    print(contract, flush=True)
    d = np.load(OUT / "r7_disc.npz")
    names = sorted(q.stem for q in (OUT / "compact").glob("*.npz"))
    rolls = {}
    schema = {"type": "object", "properties": {"final_scene": {"type": "string"}, "answer": {"type": "string", "enum": ["yes", "no", "unknown"]}}, "required": ["final_scene", "answer"]}

    def one(gt):
        g, t = int(gt[0]), int(gt[1])
        r = names[g // 32]
        z = rolls.setdefault(r, np.load(OUT / f"roll_{r}.npz"))
        msg = C6.content(z, g % 32, min(t + 3, 119))
        msg[-1] = {"type": "text", "text": f'The student is attempting the plan step "{step}". Its own reading says the step may have just been completed at the end of this clip. The step is truly complete when: {contract["complete"]} A near miss looks like: {contract["lookalike"]} Describe the scene in the last three frames in one sentence, then decide whether the step is truly complete at the end of the clip. Answer with JSON: "final_scene" (string), "answer" ("yes", "no" or "unknown").'}
        return {"game": g, "t": t, **chat(url, msg, schema)}

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(one, d["rarec" if mode == "rare" else "cand"]))
    (OUT / f"r7_coach_{mode}.json").write_text(json.dumps({"contract": contract, "rows": rows}, indent=1), encoding="utf-8")
    X, Z, T = load()
    for r in rows:
        print(r["game"], r["t"], r["answer"], "| truth inside:", bool(T["level"][min(r["t"] + 3, 119), r["game"]] == 6), "|", r["final_scene"][:110])


def coach2(mode="c4", step="enter the castle", url="http://127.0.0.1:8091"):
    import base64
    import cv2
    d = np.load(OUT / "r7_disc.npz")
    cand = d["rarec" if mode == "rare" else "cand"]
    names = sorted(q.stem for q in (OUT / "compact").glob("*.npz"))
    msg = [{"type": "text", "text": f'A student is learning to play Super Mario 64 and is attempting the plan step "{step}". Below are {len(cand)} single frames, each from a different game, taken at the moment where the student itself judged most strongly that the step had been completed. Some may show true completion, others near misses.'}]
    for i, (g, t) in enumerate(cand):
        z = np.load(OUT / f"roll_{names[g // 32]}.npz")
        k = min(int(t) + 3, 119) * 32 + g % 32
        im = cv2.resize(cv2.imdecode(z["jpg"].ravel()[z["off"][k]:z["off"][k + 1]], 1), (448, 336))
        msg += [{"type": "text", "text": f"Frame {i}:"}, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()).decode()}}]
    msg.append({"type": "text", "text": 'Describe each frame in a few words, then sort the frames into groups that show the same kind of place, and decide for each group whether the plan step has been completed at that place. Answer with JSON: "frames": a list with one entry per frame, each {"i": frame number, "scene": a few words, "group": a short group name}; "groups": a list of {"group": the group name, "complete": "yes" or "no", "why": one sentence}.'})
    schema = {"type": "object", "properties": {"frames": {"type": "array", "items": {"type": "object", "properties": {"i": {"type": "integer"}, "scene": {"type": "string"}, "group": {"type": "string"}}, "required": ["i", "scene", "group"]}}, "groups": {"type": "array", "items": {"type": "object", "properties": {"group": {"type": "string"}, "complete": {"type": "string", "enum": ["yes", "no"]}, "why": {"type": "string"}}, "required": ["group", "complete", "why"]}}}, "required": ["frames", "groups"]}
    out = chat(url, msg, schema)
    done = {q["group"] for q in out["groups"] if q["complete"] == "yes"}
    rows = [{"game": int(cand[f["i"]][0]), "t": int(cand[f["i"]][1]), "answer": "yes" if f["group"] in done else "no", "final_scene": f["group"] + ": " + f["scene"]} for f in out["frames"] if 0 <= f["i"] < len(cand)]
    (OUT / f"r7_coach_{mode}.json").write_text(json.dumps({"raw": out, "rows": rows}, indent=1), encoding="utf-8")
    X, Z, T = load()
    for q in out["groups"]:
        print(q)
    for r in rows:
        print(r["game"], r["t"], r["answer"], "| truth inside:", bool(T["level"][min(r["t"] + 3, 119), r["game"]] == 6), "|", r["final_scene"][:100])


def certified(rows, d, seed=0):
    lab, freq = d["lab"], d["freq"]
    rng = np.random.default_rng(seed)
    others = np.setdiff1d(np.arange(lab.shape[1]), [r["game"] for r in rows])

    def rtc(g, t):
        post = freq[lab[t + 4:, g]]
        return float((post >= 0.1).mean()) if len(post) >= 5 else np.nan

    out = set()
    for grp in {r["final_scene"].split(":")[0] for r in rows if r["answer"] == "yes"}:
        v = [(r["game"], r["t"]) for r in rows if r["final_scene"].split(":")[0] == grp]
        obs = np.array([rtc(g, t) for g, t in v])
        use = ~np.isnan(obs)
        if use.sum() < 3:
            continue
        base = np.nanmean([[rtc(int(rng.choice(others)), t) for (g, t), u in zip(v, use) if u] for _ in range(2000)], 1)
        ok = obs[use].mean() <= 0.5 * base.mean() and (base <= obs[use].mean()).mean() < 0.01
        print(f"group {grp}: usable {use.sum()} return-to-common {obs[use].mean():.3f} base {base.mean():.3f} certified {ok}")
        if ok:
            out.add(grp)
    return out


def fit2(mode="full", seed="0", src="c4"):
    from sklearn.linear_model import LogisticRegression
    d = np.load(OUT / "r7_disc.npz")
    rows = json.loads((OUT / f"r7_coach_{src}.json").read_text(encoding="utf-8"))["rows"]
    F = np.load(OUT / "cls_old.npy").astype(np.float32)
    n, G = F.shape[:2]
    ok = certified(rows, d) if mode != "nocons" else {r["final_scene"].split(":")[0] for r in rows if r["answer"] == "yes"}
    acc = [(r["game"], r["t"]) for r in rows if r["final_scene"].split(":")[0] in ok]
    emerged = np.unique(np.concatenate([d["lab"][t:t + 4, g] for g, t in acc])) if acc else np.array([], int)
    pos = np.zeros((n, G), bool)
    for g, t in acc:
        occ = np.isin(d["lab"][t:, g], emerged)
        pos[t:t + (len(occ) if occ.all() else int(occ.argmin())), g] = True
    neg = np.ones((n, G), bool)
    neg[:, [r["game"] for r in rows]] = False
    if mode == "perm":
        rng = np.random.default_rng(int(seed))
        srcg = np.flatnonzero(pos.any(0))
        dst = rng.choice(np.setdiff1d(np.arange(G), [r["game"] for r in rows]), len(srcg), replace=False)
        p2 = np.zeros_like(pos); p2[:, dst] = pos[:, srcg]
        neg[:, dst] = False; neg[:, srcg] = False
        pos = p2
    if not pos.any():
        print(f"mode {mode} src {src}: no accepted positives"); return None, d
    Xs = (F - d["mu"]) / d["sd"]
    clf = LogisticRegression(C=0.01, max_iter=300, class_weight="balanced").fit(np.r_[Xs[pos], Xs[neg]], np.r_[np.ones(pos.sum()), np.zeros(neg.sum())])
    print(f"mode {mode} src {src}: accepted episodes {len(acc)} positive frames {int(pos.sum())} negative frames {int(neg.sum())}")
    return clf, d


def first_run(p, k=3):
    n = p.shape[0]
    run = np.stack([p[j:n - k + 1 + j] for j in range(k)]).all(0)
    return np.where(run.any(0), run.argmax(0) + k - 1, -1)


def confirm(seeds="30,31,32", qtag="q2"):
    Fn, Tn, Xn = [], [], []
    for s_ in seeds.split(","):
        z = np.load(OUT / f"roll_ev_{qtag}_true_{s_}.npz")
        Fn.append(z["f"][..., :768].astype(np.float32)); Tn.append(z["tel"][:-1:10][:z["f"].shape[0]]); Xn.append(z["x"])
    Fn, Tn, Xn = np.concatenate(Fn, 1), np.concatenate(Tn, 1), np.concatenate(Xn, 1)
    inside = Tn["level"] == 6
    n, G = inside.shape
    e = np.where(inside.any(0), inside.argmax(0), -1)
    ok = (e >= 0) & (e <= n - 6)
    print(f"fresh games {G} entries {(e >= 0).sum()} certifiable (>= 5 s left) {ok.sum()}")

    def report(name, c):
        true = (c >= 0) & (e >= 0) & (c >= e) & (c <= e + 5)
        print(f"{name}: certificates {(c >= 0).sum()} true {true.sum()} precision {true.sum() / max(1, (c >= 0).sum()):.3f} recall {(true & ok).sum() / max(1, ok.sum()):.3f} | median delay {np.median((c - e)[true]) if true.any() else float('nan')} | truly inside at certificate time {int(inside[np.maximum(c, 0), np.arange(G)][c >= 0].sum())}")

    for mode, src in (("full", "c4"), ("nocons", "c4"), ("full", "rare"), ("nocons", "rare"), ("full", "swap"), ("nocons", "swap")):
        clf, d = fit2(mode, "0", src)
        if clf is None:
            continue
        report(f"{mode}/{src}", first_run(clf.predict_proba(((Fn - d["mu"]) / d["sd"]).reshape(-1, 768))[:, 1].reshape(n, G) > .5))
    for sd_ in range(5):
        clf, d = fit2("perm", sd_)
        report(f"perm{sd_}", first_run(clf.predict_proba(((Fn - d["mu"]) / d["sd"]).reshape(-1, 768))[:, 1].reshape(n, G) > .5))
    report("old absolute rule (c4 sigmoid > 0.9 twice)", first_run(1 / (1 + np.exp(-Xn[..., 68])) > .9, 2))


def landdet(probe="e0"):
    from scripts import r6_events as E
    from scripts import r6_student as S6
    v = E.yes_no()
    names = sorted(q.stem for q in (OUT / "p1" / f"z_{probe}").glob("*.npz"))
    X = S6.dino(names).astype(np.float32).reshape(-1, 9984)
    Y = np.concatenate([np.load(OUT / "p1" / f"z_{probe}" / f"{n}.npz")["h"].astype(np.float32) @ v for n in names])
    m, s_ = X.mean(0), X.std(0) + 1e-6
    A = np.c_[(X - m) / s_, np.ones(len(X))]
    fold = np.repeat(np.arange(len(names)) % 3, 20)
    cv = np.zeros(len(Y), np.float32)
    for k in range(3):
        cv[fold == k] = (A[fold == k] @ S6.ridge(A[fold != k], Y[fold != k, None], 1e4))[:, 0]
    torch.save({"m": m, "s": s_, "W": S6.ridge(A, Y[:, None], 1e4)}, OUT / f"det_{probe}.pt")
    print(f"{probe}: {len(names)} clips, coach says yes on {(Y > 0).mean():.3f} of frames, cross-fitted corr {np.corrcoef(cv, Y)[0, 1]:.3f}")


def landcheck(files="q2_true_30,q2_true_31,q2_true_32,q2_true_40,q2_true_41,q2_true_42,r2_l1_40,r2_l1_41,r2_l1_42,r3_l1_50,r3_l1_51,r3_l1_52", probe="e0", lt=".9", wt=".5", back="5"):
    lt, wt, back = float(lt), float(wt), int(back)
    det = torch.load(OUT / f"det_{probe}.pt", weights_only=False)
    wat = np.array([c for c, n in r4.NAMES.items() if re.search(WATER, n)])
    ev_n = ev_true = ex_n = ex_hit = 0
    for nm in files.split(","):
        z = np.load(OUT / f"roll_ev_{nm}.npz")
        f = z["f"].astype(np.float32)
        n, G = f.shape[:2]
        land = 1 / (1 + np.exp(-(np.c_[((f - det["m"]) / det["s"]).reshape(-1, 9984), np.ones(n * G)] @ det["W"])[:, 0].reshape(n, G)))
        pw = 1 / (1 + np.exp(-z["x"][..., 64]))
        W = np.isin(z["tel"][:-1:10][:n]["action"], wat)
        ok = (land > lt) & (pw < wt)
        ev = np.zeros((n, G), bool)
        for t in range(back, n - 1):
            ev[t + 1] = ok[t] & ok[t + 1] & (pw[t - back:t] > .9).any(0) & ~ev[t - 4:t + 1].any(0)
        ex = np.zeros((n, G), bool)
        for t in range(n - 3):
            ex[t] = W[t] & ~W[t + 1] & ~W[t + 2] & ~W[t + 3]
        ev_n += ev.sum(); ev_true += (ev & ~W & np.r_[W[:1] * 0, ~W[:-1]].astype(bool)).sum()
        ex_n += ex.sum()
        for t, g in zip(*np.nonzero(ex)):
            ex_hit += ev[max(0, t - 3):t + 5, g].any()
    print(f"lt {lt} wt {wt} back {back}: events {ev_n}, truly on land for those 2 s: {ev_true} (precision {ev_true / max(1, ev_n):.3f}) | true 3 s exits {ex_n}, detected within [-3, +4] s: {ex_hit} (recall {ex_hit / max(1, ex_n):.3f})")


def water2(train="q2_true_30,q2_true_31,q2_true_32,q2_true_40,q2_true_41,q2_true_42", test="r2_l1_40,r2_l1_41,r2_l1_42,r2_l1_50,r2_l1_51,r2_l1_52,r3_l1_50,r3_l1_51,r3_l1_52"):
    from sklearn.linear_model import LogisticRegression
    wat = np.array([c for c, n in r4.NAMES.items() if re.search(WATER, n)])

    def load_(names):
        F, P, W = [], [], []
        for nm in names.split(","):
            z = np.load(OUT / f"roll_ev_{nm}.npz")
            F.append(z["f"][..., :768].astype(np.float32)); P.append(1 / (1 + np.exp(-z["x"][..., 64]))); W.append(np.isin(z["tel"][:-1:10][:z["x"].shape[0]]["action"], wat))
        return np.concatenate(F, 1), np.concatenate(P, 1), np.concatenate(W, 1)

    F, P, _ = load_(train)
    n, G = P.shape
    first = np.where((P > .5).any(0), (P > .5).argmax(0), n)
    neg = np.arange(n)[:, None] < first[None] - 5
    pos = P > .9
    mu, sd = F.reshape(-1, 768).mean(0), F.reshape(-1, 768).std(0) + 1e-6
    clf = LogisticRegression(C=0.01, max_iter=300, class_weight="balanced").fit(np.r_[((F - mu) / sd)[pos], ((F - mu) / sd)[neg]], np.r_[np.ones(pos.sum()), np.zeros(neg.sum())])
    torch.save({"mu": mu, "sd": sd, "w": clf.coef_[0], "b": clf.intercept_[0]}, OUT / "det_water2.pt")
    print(f"trained on {int(pos.sum())} sure-water and {int(neg.sum())} before-first-water frames (no telemetry)")
    F, P, W = load_(test)
    n, G = P.shape
    Q = (((F - mu) / sd) @ clf.coef_[0] + clf.intercept_[0]) > 0
    for name, D in (("first-generation detector > 0.9", P > .9), ("second-generation", Q)):
        line = f"{name}: frame precision {W[D].mean():.3f} recall {D[W].mean():.3f}"
        for k in (2, 3):
            ev, ex = D[:n - k].copy(), W[:n - k].copy()
            for j in range(1, k + 1):
                ev &= ~D[j:n - k + j]; ex &= ~W[j:n - k + j]
            tru = np.ones_like(ev)
            for j in range(1, k + 1):
                tru &= ~W[j:n - k + j]
            hit = sum(ev[max(0, t - 3):t + 4, g].any() for t, g in zip(*np.nonzero(ex)))
            line += f" | cleared {k} s: {int(ev.sum())} events, precision {tru[ev].mean():.3f}, recall {hit}/{int(ex.sum())}"
        print(line)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
