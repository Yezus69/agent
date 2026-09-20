import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import r7_cert as C7

OUT = C7.OUT
BRIEF = "Get the Power Star held by King Bob-omb, the boss at the top of the mountain in the course Bob-omb Battlefield. From the game manual: a course is entered by jumping into its painting inside the castle; King Bob-omb is beaten by grabbing him from behind and throwing him."


def certs(names):
    clf, d = C7.fit2("full", "0", "c4")
    out = {}
    for nm in names:
        z = np.load(OUT / f"roll_ev_{nm}.npz")
        F = z["f"][..., :768].astype(np.float32)
        n, G = F.shape[:2]
        out[nm] = C7.first_run(clf.predict_proba(((F - d["mu"]) / d["sd"]).reshape(-1, 768))[:, 1].reshape(n, G) > .5)
    return out


def image(z, k, g, games):
    import cv2
    im = cv2.resize(cv2.imdecode(z["jpg"].ravel()[z["off"][k * games + g]:z["off"][k * games + g + 1]], 1), (448, 336))
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()).decode()}}


def nextstep(names="r2_l1_40,r2_l1_41,r2_l1_42", done="enter the castle", n="12", url="http://127.0.0.1:8091"):
    rng = np.random.default_rng(0)
    cs = certs(names.split(","))
    pool = [(nm, g, int(c)) for nm, c_ in cs.items() for g, c in enumerate(c_) if 0 < c < 100]
    msg = [{"type": "text", "text": f'A student is learning to play Super Mario 64 from the screen and the controller only. Overall objective: {BRIEF} The student has just completed the plan step "{done}". Below are {n} frames from its own play during the following minute, each from a different game.'}]
    for i, j in enumerate(rng.choice(len(pool), int(n), replace=False)):
        nm, g, c = pool[j]
        z = np.load(OUT / f"roll_ev_{nm}.npz")
        k = int(min(c + rng.integers(3, 40), z["x"].shape[0] - 1))
        msg += [{"type": "text", "text": f"Frame {i}:"}, image(z, k, g, z["x"].shape[1])]
    msg.append({"type": "text", "text": 'Answer with JSON: "place": where the student is now, in a few words; "steps": the ordered plan steps from here to the objective, at most 8, each {"step": short imperative, "object": the single visible object or landmark to move toward during that step, as a short noun phrase that fits the question "Where in this picture is ...?", "complete": one sentence on what the screen shows once the step is complete}; "seen": for the FIRST step, the numbers of the frames in which its object is visible.'})
    obj = {"type": "object", "properties": {"step": {"type": "string"}, "object": {"type": "string"}, "complete": {"type": "string"}}, "required": ["step", "object", "complete"]}
    schema = {"type": "object", "properties": {"place": {"type": "string"}, "steps": {"type": "array", "items": obj}, "seen": {"type": "array", "items": {"type": "integer"}}}, "required": ["place", "steps", "seen"]}
    out = C7.chat(url, msg, schema)
    (OUT / "r7_plan.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def lobby(names="q2_true_30,q2_true_31,q2_true_32,r2_l1_40,r2_l1_41,r2_l1_42,r2_l0_40,r2_l0_41,r2_l0_42", sub="lobby"):
    dst = OUT / sub / "clips"
    dst.mkdir(parents=True, exist_ok=True)
    for nm, cs in certs(names.split(",")).items():
        z = np.load(OUT / f"roll_ev_{nm}.npz")
        jpg, off, games, n = z["jpg"].ravel(), z["off"], z["x"].shape[1], z["x"].shape[0]
        for g, c in enumerate(cs):
            for k in range((n - 1 - c) // 20 if c > 0 else 0):
                k0 = c + 1 + 20 * k
                parts = [np.zeros(0, np.uint8)] * 200
                for w in range(20):
                    parts[min(199, 10 * w + 10)] = jpg[off[(k0 + w) * games + g]:off[(k0 + w) * games + g + 1]]
                np.savez(dst / f"lob{int(nm[-1]) % 3}_{nm.replace('_', '')}x{g}_{k:03d}.npz", jpg=np.concatenate(parts), off=np.cumsum([0] + [len(x) for x in parts]), act=z["act"][10 * k0:10 * k0 + 200, g].astype(np.int8), tel=z["tel"][10 * k0:10 * k0 + 200, g], f=z["f"][k0:k0 + 20, g])
    print(len(list(dst.glob("*.npz"))), "lobby clips")


def stall(target="the Bob-omb Battlefield painting", names="r2_l1_40,r2_l1_41,r2_l1_42", n="12", url="http://127.0.0.1:8091", fact=""):
    rng = np.random.default_rng(1)
    cs = certs(names.split(","))
    pool = [(nm, g, int(c)) for nm, c_ in cs.items() for g, c in enumerate(c_) if 0 < c < 100]
    msg = [{"type": "text", "text": f'A student is learning to play Super Mario 64 from the screen and the controller only. Overall objective: {BRIEF} Its current plan step is to move toward "{target}". Fact measured from its own play: in {len(pool)} games it spent about a minute in this place and made no progress on this step. {fact} Below are {n} frames from that minute, each from a different game.'}]
    for i, j in enumerate(rng.choice(len(pool), int(n), replace=False)):
        nm, g, c = pool[j]
        z = np.load(OUT / f"roll_ev_{nm}.npz")
        msg += [{"type": "text", "text": f"Frame {i}:"}, image(z, int(min(c + rng.integers(3, 40), z["x"].shape[0] - 1)), g, z["x"].shape[1])]
    msg.append({"type": "text", "text": 'Answer with JSON: "visible": the numbers of the frames in which the target itself is clearly visible; "situation": one sentence on why the student is not making progress; "ends": one sentence on what ends this situation; "object": the single kind of visible object the student should move toward instead, as a short noun phrase that fits the question "Where in this picture is ...?"; "question": a yes/no question about a single frame that is true once the situation has ended.'})
    schema = {"type": "object", "properties": {"visible": {"type": "array", "items": {"type": "integer"}}, "situation": {"type": "string"}, "ends": {"type": "string"}, "object": {"type": "string"}, "question": {"type": "string"}}, "required": ["visible", "situation", "ends", "object", "question"]}
    out = C7.chat(url, msg, schema)
    (OUT / ("r7_stall_lobby2.json" if fact else "r7_stall_lobby.json")).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def lobfit(noun="painting", lam="1e4", sub="lobby", tag=""):
    from scripts import r6_field as F6
    from scripts import r6_student as S6
    from scripts import r7_noun as N7
    side, dist = OUT / sub / f"z_side_{noun}", OUT / sub / f"z_dist_{noun}"
    names = sorted(q.stem for q in side.glob("*.npz") if (dist / q.name).exists())
    Y = np.concatenate([np.c_[np.load(side / f"{n}.npz")["logp"], np.load(dist / f"{n}.npz")["logp"]] for n in names]).astype(np.float32)
    Fx = np.concatenate([np.load(OUT / sub / "clips" / f"{n}.npz")["f"] for n in names]).astype(np.float32)
    fold = np.concatenate([[hash(n.split("x")[0] + n.split("x")[1].split("_")[0]) % 3] * 20 for n in names])
    ym, ys, fm, fs = Y.mean(0), Y.std(0) + 1e-6, Fx.mean(0), Fx.std(0) + 1e-6
    A, T = np.c_[(Fx - fm) / fs, np.ones(len(Fx))], (Y - ym) / ys
    r2 = np.mean([1 - ((T[fold == k] - A[fold == k] @ S6.ridge(A[fold != k], T[fold != k], float(lam))) ** 2).mean(0) / T[fold == k].var(0) for k in range(3)], 0)
    head = S6.ridge(A, T, float(lam))
    m = np.load(OUT / "r7_b7.npz")
    a6 = torch.load(OUT / "student_s3b.pt", weights_only=False)

    def cand(d, b):
        v = F6.held(*F6.DIRS8[d])
        if b:
            v[25 + 2 * b] = .3
            v[26 + 2 * b] = 1
        return (v - m["um"]) / m["us"]

    UD = np.stack([cand(d, b) for d, b in a6["cands"]]).astype(np.float32)
    yh = A @ head
    q = np.stack([N7.X(yh.astype(np.float32), np.repeat(UD[d:d + 1], len(yh), 0)) @ m["b"] for d in range(len(UD))], 1)
    none = np.exp(Y[:, 3])
    print(f"noun {noun}: {len(names)} clips, {len(Y)} frames | P(none) median {np.median(none):.2f}, frames with P(none) < 0.5: {(none < .5).mean():.3f} | student head cross-fitted R2 per coordinate {np.round(r2, 2).tolist()}")
    torch.save({"ym": ym, "ys": ys, "fm": fm, "fs": fs, "head": head, "b": m["b"], "bs": m["bs"], "UD": UD, "spread": float(np.median(q.max(1) - q.mean(1)))}, OUT / f"student_lob_{tag or noun}.pt")


def lobscore(*files):
    from scripts import r4_coach as r4
    door = np.array([c for c, n in r4.NAMES.items() if "DOOR" in n])
    for arm in sorted({f.rsplit("_", 1)[0] for f in files}):
        ent = opened = left = bob = interior = 0
        disp, names = [], set()
        for f in (f for f in files if f.rsplit("_", 1)[0] == arm):
            t = np.load(OUT / f"roll_ev_{f}.npz")["tel"]
            for g in range(t.shape[1]):
                ins = t["level"][:, g] == 6
                if ins.any():
                    e = int(ins.argmax())
                    ent += 1
                    d = np.isin(t["action"][e + 30:, g], door) & ins[e + 30:]
                    out = t["level"][e + 30:, g] == 16
                    interior += bool(any(not out[i:i + 50].any() for i in np.flatnonzero(d)))
                    opened += bool(d.any()); left += bool((t["level"][e:, g] == 16).any()); bob += bool((t["level"][:, g] == 9).any())
                    names |= {r4.NAMES[int(c)] for c in np.unique(t["action"][e + 30:, g][d])}
                    k = np.flatnonzero(ins)
                    disp.append(float(np.hypot(t["x"][k, g].astype(float) - t["x"][e, g], t["z"][k, g].astype(float) - t["z"][e, g]).max()))
        print(f"{arm}: entering games {ent} | operated a door inside (later than 3 s after entry) {opened}, an INTERIOR door (no exit within 5 s) {interior} | left the castle again {left} | Bob-omb Battlefield {bob} | median max displacement inside {np.median(disp) if disp else float('nan'):.0f} | door actions {sorted(names)}")


def ledger(files="r3_l1_50,r3_l1_51,r3_l1_52", hold="3"):
    probes = json.loads((OUT / "ga2/probes.json").read_text(encoding="utf-8"))
    w2 = torch.load(OUT / "det_water2.pt", weights_only=False)
    cs = certs(files.split(","))
    occ, done = {}, []
    for nm in files.split(","):
        z = np.load(OUT / f"roll_ev_{nm}.npz")
        x, f = z["x"], z["f"][..., :768].astype(np.float32)
        n = x.shape[0]
        c = cs[nm]
        done.append(c > 0)
        before = np.arange(n)[:, None] < np.where(c > 0, c, n)[None]
        sit = {q["name"]: 1 / (1 + np.exp(-x[..., 64 + i])) > .9 for i, q in enumerate(probes["situations"])}
        sit[probes["situations"][0]["name"]] = (((f - w2["mu"]) / w2["sd"]) @ w2["w"] + w2["b"]) > 0
        for k, m in sit.items():
            m = m & before
            run = np.stack([m[j:n - int(hold) + 1 + j] for j in range(int(hold))]).all(0).any(0)
            occ.setdefault(k, []).append((run, m.mean(0)))
    done = np.concatenate(done)
    print(f"student-side ledger over {len(done)} games, step 'enter the castle' certified in {int(done.sum())}")
    rows = []
    for k, v in occ.items():
        o, share = np.concatenate([a for a, _ in v]), np.concatenate([b for _, b in v])
        if o.any() and (~o).any():
            rows.append((float(o.sum() * (done[~o].mean() - done[o].mean())), k, int(o.sum()), float(done[o].mean()), float(done[~o].mean()), float(share.mean())))
    for lost, k, n_, a, b, sh in sorted(rows, reverse=True):
        print(f"  lost completions {lost:+6.1f} | {k}: occurred in {n_} games, completion {a:.2f} when it occurred vs {b:.2f} when it did not, {sh:.0%} of pre-completion time")
    (OUT / "r7_ledger.json").write_text(json.dumps([{"situation": k, "games": n_, "completion_if": a, "completion_if_not": b, "lost": lost, "time_share": sh} for lost, k, n_, a, b, sh in sorted(rows, reverse=True)], indent=1), encoding="utf-8")


def advise(files="r3_l1_50,r3_l1_51,r3_l1_52", n="12", url="http://127.0.0.1:8091", step="enter the castle"):
    led = json.loads((OUT / "r7_ledger.json").read_text(encoding="utf-8"))[0]
    w2 = torch.load(OUT / "det_water2.pt", weights_only=False)
    rng = np.random.default_rng(0)
    pool = []
    for nm in files.split(","):
        z = np.load(OUT / f"roll_ev_{nm}.npz")
        m = (((z["f"][..., :768].astype(np.float32) - w2["mu"]) / w2["sd"]) @ w2["w"] + w2["b"]) > 0
        for g in range(m.shape[1]):
            k = np.flatnonzero(m[:, g])
            if len(k) > 20:
                pool.append((nm, g, int(rng.choice(k[5:]))))
    msg = [{"type": "text", "text": f'A student is learning to play Super Mario 64 from the screen and the controller only. Its current plan step is "{step}". Measured from its own play: the situation "{led["situation"]}" occurred in {led["games"]} games and the student then completed the step in {led["completion_if"]:.0%} of them, against {led["completion_if_not"]:.0%} of the games in which the situation did not occur; it spends {led["time_share"]:.0%} of its time in this situation. Below are {n} frames taken while the student was in this situation, each from a different game.'}]
    for i, j in enumerate(rng.choice(len(pool), int(n), replace=False)):
        nm, g, k = pool[j]
        z = np.load(OUT / f"roll_ev_{nm}.npz")
        msg += [{"type": "text", "text": f"Frame {i}:"}, image(z, k, g, z["x"].shape[1])]
    msg.append({"type": "text", "text": 'Answer with JSON: "seen": what these frames show, one sentence; "object": the single kind of visible object or place the student should move toward WHILE it is in this situation in order to end it, as a short noun phrase that fits the question "Where in this picture is ...?"; "visible_in": the numbers of the frames in which that object is visible; "why": one sentence.'})
    schema = {"type": "object", "properties": {"seen": {"type": "string"}, "object": {"type": "string"}, "visible_in": {"type": "array", "items": {"type": "integer"}}, "why": {"type": "string"}}, "required": ["seen", "object", "visible_in", "why"]}
    out = C7.chat(url, msg, schema)
    (OUT / "r7_advice.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def waterclips(names="r3_l1_50,r3_l1_51,r3_l1_52,r2_l1_50,r2_l1_51,r2_l1_52,r2_l1_40,r2_l1_41,r2_l1_42", sub="water", per="4"):
    w2 = torch.load(OUT / "det_water2.pt", weights_only=False)
    dst = OUT / sub / "clips"
    dst.mkdir(parents=True, exist_ok=True)
    for nm in names.split(","):
        z = np.load(OUT / f"roll_ev_{nm}.npz")
        jpg, off, games, n = z["jpg"].ravel(), z["off"], z["x"].shape[1], z["x"].shape[0]
        m = (((z["f"][..., :768].astype(np.float32) - w2["mu"]) / w2["sd"]) @ w2["w"] + w2["b"]) > 0
        for g in range(games):
            if m[:, g].sum() < 25:
                continue
            c = int(m[:, g].argmax()) + 2
            for k in range(min(int(per), (n - 1 - c) // 20)):
                k0 = c + 20 * k
                parts = [np.zeros(0, np.uint8)] * 200
                for w in range(20):
                    parts[min(199, 10 * w + 10)] = jpg[off[(k0 + w) * games + g]:off[(k0 + w) * games + g + 1]]
                np.savez(dst / f"wat{int(nm[-1]) % 3}_{nm.replace('_', '')}x{g}_{k:03d}.npz", jpg=np.concatenate(parts), off=np.cumsum([0] + [len(x) for x in parts]), act=z["act"][10 * k0:10 * k0 + 200, g].astype(np.int8), tel=z["tel"][10 * k0:10 * k0 + 200, g], f=z["f"][k0:k0 + 20, g])
    print(len(list(dst.glob("*.npz"))), "water clips")


def hindsight(name="r3_l1_ddoorshuffle_70", level="9", step="jump into the Bob-omb Battlefield painting", n="20", url="http://127.0.0.1:8091"):
    z = np.load(OUT / f"roll_ev_{name}.npz")
    G, T = z["x"].shape[1], z["x"].shape[0]
    cs = certs([name])[name]
    f = z["f"][..., :768].astype(np.float32)
    fn = f / np.linalg.norm(f, axis=-1, keepdims=True)
    rar = []
    for j in range(G):
        others = fn[:, np.arange(G) != j].reshape(-1, 768)
        rar.append(float(np.median(1 - (fn[-20:, j] @ others.T).max(1))) if cs[j] > 0 else -1)
    g = int(np.argmax(rar))
    d = np.linalg.norm(f[1:, g] - f[:-1, g], axis=1)
    e9 = int(cs[g] + 10 + d[cs[g] + 10:].argmax() + 1)
    ks = np.unique(np.r_[np.linspace(cs[g] + 1, e9 - 8, int(n) - 6).astype(int), np.arange(e9 - 7, e9 + 5, 2)])
    msg = [{"type": "text", "text": f'A student is learning to play Super Mario 64 from the screen and the controller only. Overall objective: {BRIEF} Below are {len(ks)} frames, in order, from ONE game of its own play in which, by chance, it appears to have completed the plan step "{step}". The first frame is just after it entered the castle; the time in seconds is given before each frame.'}]
    for i, k in enumerate(ks):
        msg += [{"type": "text", "text": f"Frame {i} ({int(k - cs[g])} s after entering):"}, image(z, int(k), g, G)]
    msg.append({"type": "text", "text": 'Answer with JSON: "completed": "yes" or "no", did this game complete the step, judging by the last frames; "route": the ordered list of things the student moved toward in this game from the entrance hall to the end, each {"object": a noun phrase that fits the question "Where in this picture is ...?" and is distinctive enough to tell it from similar objects nearby, "visible_in": frame numbers where it is visible, "note": one short sentence}; "lesson": one sentence the student should remember for next time.'})
    item = {"type": "object", "properties": {"object": {"type": "string"}, "visible_in": {"type": "array", "items": {"type": "integer"}}, "note": {"type": "string"}}, "required": ["object", "visible_in", "note"]}
    schema = {"type": "object", "properties": {"completed": {"type": "string", "enum": ["yes", "no"]}, "route": {"type": "array", "items": item}, "lesson": {"type": "string"}}, "required": ["completed", "route", "lesson"]}
    out = C7.chat(url, msg, schema)
    (OUT / "r7_hindsight.json").write_text(json.dumps({"game": g, "frames": [int(k) for k in ks], **out}, indent=1), encoding="utf-8")
    print("student-side pick: game", g, "change at", e9, "s")
    print(json.dumps(out, indent=1))


def lobby2(names, sub="lobby2", rare="2", other="4"):
    rng = np.random.default_rng(0)
    dst = OUT / sub / "clips"
    dst.mkdir(parents=True, exist_ok=True)
    for nm, cs in certs(names.split(",")).items():
        z = np.load(OUT / f"roll_ev_{nm}.npz")
        jpg, off, games, n = z["jpg"].ravel(), z["off"], z["x"].shape[1], z["x"].shape[0]
        f = z["f"][..., :768].astype(np.float32)
        fn = f / np.linalg.norm(f, axis=-1, keepdims=True)
        ent = [g for g in range(games) if 0 < cs[g] < n - 45]
        rar = {g: float(np.median(1 - (fn[-20:, g] @ fn[:, np.arange(games) != g].reshape(-1, 768).T).max(1))) for g in ent}
        top = sorted(ent, key=lambda g: -rar[g])[:int(rare)]
        rest = [g for g in ent if g not in top]
        pick = top + list(rng.choice(rest, min(int(other), len(rest)), replace=False))
        print(nm, "rarest endings", [(g, round(rar[g], 3)) for g in top], flush=True)
        for g in pick:
            c = int(cs[g])
            ks = range((n - 1 - c) // 20) if g in top else rng.choice((n - 1 - c) // 20, min(4, (n - 1 - c) // 20), replace=False)
            for k in ks:
                k0 = c + 1 + 20 * int(k)
                parts = [np.zeros(0, np.uint8)] * 200
                for w in range(20):
                    parts[min(199, 10 * w + 10)] = jpg[off[(k0 + w) * games + g]:off[(k0 + w) * games + g + 1]]
                np.savez(dst / f"lob{int(nm[-1]) % 3}_{nm.replace('_', '')}x{g}_{int(k):03d}.npz", jpg=np.concatenate(parts), off=np.cumsum([0] + [len(x) for x in parts]), act=z["act"][10 * k0:10 * k0 + 200, g].astype(np.int8), tel=z["tel"][10 * k0:10 * k0 + 200, g], f=z["f"][k0:k0 + 20, g])
    print(len(list(dst.glob("*.npz"))), "clips")


def courseclips(names, sub="course", thr="0.15", last="120"):
    dst = OUT / sub / "clips"
    dst.mkdir(parents=True, exist_ok=True)
    for nm in names.split(","):
        z = np.load(OUT / f"roll_ev_{nm}.npz")
        jpg, off, games, n = z["jpg"].ravel(), z["off"], z["x"].shape[1], z["x"].shape[0]
        f = z["f"][..., :768].astype(np.float32)
        fn = f / np.linalg.norm(f, axis=-1, keepdims=True)
        for g in range(games):
            r = float(np.median(1 - (fn[-20:, g] @ fn[:, np.arange(games) != g].reshape(-1, 768)[::4].T).max(1)))
            if r < float(thr):
                continue
            for k in range(int(last) // 20):
                k0 = n - int(last) + 20 * k
                parts = [np.zeros(0, np.uint8)] * 200
                for w in range(20):
                    parts[min(199, 10 * w + 10)] = jpg[off[(k0 + w) * games + g]:off[(k0 + w) * games + g + 1]]
                np.savez(dst / f"crs{int(nm[-1]) % 3}_{nm.replace('_', '').replace('.', '').replace('-', '')}x{g}_{k:03d}.npz", jpg=np.concatenate(parts), off=np.cumsum([0] + [len(x) for x in parts]), act=z["act"][10 * k0:10 * k0 + 200, g].astype(np.int8), tel=z["tel"][10 * k0:10 * k0 + 200, g], f=z["f"][k0:k0 + 20, g])
    print(len(list(dst.glob("*.npz"))), "course clips")


def askobject(sub="course", step="reach King Bob-omb at the top of the mountain", n="12", url="http://127.0.0.1:8091"):
    import cv2
    rng = np.random.default_rng(0)
    files = sorted((OUT / sub / "clips").glob("*.npz"))
    msg = [{"type": "text", "text": f'A student is learning to play Super Mario 64 from the screen and the controller only. Overall objective: {BRIEF} Its current plan step is "{step}". Below are {n} frames from its own recent play, each from a different moment.'}]
    for i, j in enumerate(rng.choice(len(files), int(n), replace=False)):
        z = np.load(files[j])
        k = int(rng.integers(0, 20))
        im = cv2.resize(cv2.imdecode(z["jpg"][z["off"][min(199, 10 * k + 10)]:z["off"][min(199, 10 * k + 10) + 1]], 1), (448, 336))
        msg += [{"type": "text", "text": f"Frame {i}:"}, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()).decode()}}]
    msg.append({"type": "text", "text": 'Answer with JSON: "place": where the student is, a few words; "object": the single visible object or landmark the student should move toward to make progress on this step, as a short noun phrase that fits the question "Where in this picture is ...?"; "visible_in": frame numbers where it is visible; "why": one sentence.'})
    schema = {"type": "object", "properties": {"place": {"type": "string"}, "object": {"type": "string"}, "visible_in": {"type": "array", "items": {"type": "integer"}}, "why": {"type": "string"}}, "required": ["place", "object", "visible_in", "why"]}
    out = C7.chat(url, msg, schema)
    (OUT / f"r7_object_{sub}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def coursedet(train="r3_l1_70,r3_l1_71,r3_l1_72,r3_l1_ddoorshuffle_70,r3_l1_ddoorshuffle_71,r3_l1_ddoorshuffle_72", test="r3_l1_inside-stairs.bobptrue_90,r3_l1_inside-stairs.bobptrue_91,r3_l1_inside-stairs.bobptrue_92,r3_l1_inside-stairs.bobpshuffle_90", hi="0.19", lo="0.12"):
    from sklearn.linear_model import LogisticRegression
    P, N = [], []
    for nm in train.split(","):
        f = np.load(OUT / f"roll_ev_{nm}.npz")["f"][..., :768].astype(np.float32)
        fn = f / np.linalg.norm(f, axis=-1, keepdims=True)
        G = f.shape[1]
        for g in range(G):
            r = float(np.median(1 - (fn[-20:, g] @ fn[:, np.arange(G) != g].reshape(-1, 768)[::4].T).max(1)))
            if r >= float(hi):
                P.append(f[-20:, g])
            elif r < float(lo):
                N.append(f[::3, g])
    P, N = np.concatenate(P), np.concatenate(N)
    mu, sd = N.mean(0), N.std(0) + 1e-6
    clf = LogisticRegression(C=0.01, max_iter=300, class_weight="balanced").fit(np.r_[(P - mu) / sd, (N - mu) / sd], np.r_[np.ones(len(P)), np.zeros(len(N))])
    torch.save({"mu": mu, "sd": sd, "w": clf.coef_[0], "b": clf.intercept_[0]}, OUT / "det_course.pt")
    print(f"trained on {len(P)} frames from the rare endings and {len(N)} common frames (no telemetry)")
    tp = fp = fn_ = ct = cf = ex = hit = 0
    for nm in test.split(","):
        z = np.load(OUT / f"roll_ev_{nm}.npz")
        f = z["f"][..., :768].astype(np.float32)
        n = f.shape[0]
        D = (((f - mu) / sd) @ clf.coef_[0] + clf.intercept_[0]) > 0
        L = z["tel"][:-1:10][:n]["level"] == 9
        tp += (D & L).sum(); fp += (D & ~L).sum(); fn_ += (~D & L).sum()
        c = C7.first_run(D)
        e = np.where(L.any(0), L.argmax(0), -1)
        ok = (c >= 0) & (e >= 0) & (c >= e) & (c <= e + 6)
        ct += ok.sum(); cf += ((c >= 0) & ~ok).sum(); ex += (e >= 0).sum(); hit += ok.sum()
    print(f"held-out frames: precision {tp / max(1, tp + fp):.3f} recall {tp / max(1, tp + fn_):.3f} | certificates (3 consecutive s, true iff within 6 s after the painting entry): true {ct}, false {cf}, recall {hit}/{ex}")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
