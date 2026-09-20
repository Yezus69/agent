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


def stall(target="the Bob-omb Battlefield painting", names="r2_l1_40,r2_l1_41,r2_l1_42", n="12", url="http://127.0.0.1:8091"):
    rng = np.random.default_rng(1)
    cs = certs(names.split(","))
    pool = [(nm, g, int(c)) for nm, c_ in cs.items() for g, c in enumerate(c_) if 0 < c < 100]
    msg = [{"type": "text", "text": f'A student is learning to play Super Mario 64 from the screen and the controller only. Overall objective: {BRIEF} Its current plan step is to move toward "{target}". Fact measured from its own play: in {len(pool)} games it spent about a minute in this place and made no progress on this step. Below are {n} frames from that minute, each from a different game.'}]
    for i, j in enumerate(rng.choice(len(pool), int(n), replace=False)):
        nm, g, c = pool[j]
        z = np.load(OUT / f"roll_ev_{nm}.npz")
        msg += [{"type": "text", "text": f"Frame {i}:"}, image(z, int(min(c + rng.integers(3, 40), z["x"].shape[0] - 1)), g, z["x"].shape[1])]
    msg.append({"type": "text", "text": 'Answer with JSON: "visible": the numbers of the frames in which the target itself is clearly visible; "situation": one sentence on why the student is not making progress; "ends": one sentence on what ends this situation; "object": the single kind of visible object the student should move toward instead, as a short noun phrase that fits the question "Where in this picture is ...?"; "question": a yes/no question about a single frame that is true once the situation has ended.'})
    schema = {"type": "object", "properties": {"visible": {"type": "array", "items": {"type": "integer"}}, "situation": {"type": "string"}, "ends": {"type": "string"}, "object": {"type": "string"}, "question": {"type": "string"}}, "required": ["visible", "situation", "ends", "object", "question"]}
    out = C7.chat(url, msg, schema)
    (OUT / "r7_stall_lobby.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def lobfit(noun="painting", lam="1e4"):
    from scripts import r6_field as F6
    from scripts import r6_student as S6
    from scripts import r7_noun as N7
    side, dist = OUT / "lobby" / f"z_side_{noun}", OUT / "lobby" / f"z_dist_{noun}"
    names = sorted(q.stem for q in side.glob("*.npz") if (dist / q.name).exists())
    Y = np.concatenate([np.c_[np.load(side / f"{n}.npz")["logp"], np.load(dist / f"{n}.npz")["logp"]] for n in names]).astype(np.float32)
    Fx = np.concatenate([np.load(OUT / "lobby/clips" / f"{n}.npz")["f"] for n in names]).astype(np.float32)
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
    torch.save({"fm": fm, "fs": fs, "head": head, "b": m["b"], "bs": m["bs"], "UD": UD, "spread": float(np.median(q.max(1) - q.mean(1)))}, OUT / f"student_lob_{noun}.pt")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
