import base64
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F

import r3_rank as r3
import r4_coach as r4
from couch.agent.explore import trunk

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "runs/r5"
CLIPS = REPO / "runs/r4/clips"
EFFECTS = ["jumps off the ground", "dives or belly-slides", "crouches or crawls", "punches or kicks", "runs or walks on the ground", "stands still", "swims", "something else or cannot tell"]
COMMANDS = [0, 1, 2, 4, 5]
TAGS = ["jump", "dive", "crouch", "punch", "run", "stand", "swim", "other"]
POST = requests.post
FIELD_RESPONSE = threading.local()
DIVE = r"^ACT_(DIVE|DIVE_SLIDE|STOMACH_SLIDE)$"
LAG = int(os.environ.get("R5_LAG", "3"))


def names(part):
    return json.load(open(OUT / os.environ.get("R5_SPLIT", "split.json")))[part]


def policy(name):
    return re.match(r"(babble|nitrogen|phases)", name)[1]


def clip_seed(name):
    return int(re.match(r"(?:babble|nitrogen|phases)([0-2])_", name)[1])


def select(seed):
    seed, rng = int(seed), np.random.default_rng(int(seed))
    all_names = sorted(p.stem for p in CLIPS.glob("*.npz"))
    a, b = [x for x in all_names if clip_seed(x) in (0, 1)], [x for x in all_names if clip_seed(x) == 2]
    if (len(a) < 64 or len(b) < 32) and os.environ.get("R5_SMOKE") != "1":
        raise SystemExit(f"need 64 train and 32 held-out clips, found {len(a)} and {len(b)}")
    split = {"seed": seed, "train": sorted(rng.choice(a, min(64, len(a)), replace=False).tolist()), "heldout": sorted(rng.choice(b, min(32, len(b)), replace=False).tolist())}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(split, open(OUT / "split.json", "w"), indent=1)
    print({k: len(v) if isinstance(v, list) else v for k, v in split.items()})


def raw_image(z, i):
    return base64.b64encode(z[0][z[1][i] : z[1][i + 1]]).decode()


def field_content(name, w, order):
    z = r4.load(name)
    intro = "These are six consecutive frames from Super Mario 64 spanning one second. What does Mario mainly start doing or do in these frames? Judge only visible behavior."
    out = [r3.txt(intro)]
    for j, i in enumerate([min(199, 10 * w + d) for d in (0, 2, 4, 6, 8, 10)]):
        if j:
            out.append(r3.txt("Next frame:"))
        out.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + raw_image(z, i)}})
    out.append(r3.txt("Options:\n" + "\n".join(f"{j + 1}: {EFFECTS[g]}" for j, g in enumerate(order)) + "\nAnswer with one digit."))
    return out


def cached_post(url, **kw):
    kw["json"]["cache_prompt"] = False
    FIELD_RESPONSE.payload = POST(url, **kw).json()
    return SimpleNamespace(json=lambda: FIELD_RESPONSE.payload)


def field_request(clip, w, perm, order):
    t0 = time.time()
    choice = r3.chat(field_content(clip, w, order), 1, think=False, top=20)
    response = FIELD_RESPONSE.payload
    top = choice["logprobs"]["content"][0]["top_logprobs"]
    return {"clip": clip, "w": w, "perm": perm, "digit_effect": {str(i + 1): int(g) for i, g in enumerate(order)}, "top_logprobs": top, "digit_mass": float(sum(np.exp(x["logprob"]) for x in top if x["token"].strip() in "12345678" and len(x["token"].strip()) == 1)), "timings": response.get("timings", {}), "wall_s": time.time() - t0}


def field(url, split_part, perms="2", limit="0"):
    perms, limit = int(perms), int(limit)
    path = OUT / f"field_{split_part}.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    r3.URL, r3.requests = url, SimpleNamespace(post=cached_post)
    done = {(x["clip"], x["w"], x["perm"]) for x in map(json.loads, open(path))} if path.exists() else set()
    base = np.random.default_rng(json.load(open(OUT / "split.json"))["seed"]).permutation(8)
    todo = [(c, w, k) for c in names(split_part) for w in range(20) for k in range(perms) if (c, w, k) not in done][: limit or None]
    def one(x):
        c, w, k = x
        return field_request(c, w, k, np.roll(base, -(k * 8 // perms)).tolist())
    with open(path, "a") as f, ThreadPoolExecutor(4) as pool:
        for i, row in enumerate(pool.map(one, todo), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"{i}/{len(todo)} {row['clip']} {row['w']} {row['perm']} mass {row['digit_mass']:.3f}", flush=True)
    field_q(split_part)


def field_q(split_part):
    rows = [json.loads(x) for x in open(OUT / f"field_{split_part}.jsonl")]
    groups = {}
    for row in rows:
        p = np.zeros(8)
        for x in row["top_logprobs"]:
            d = x["token"].strip()
            if len(d) == 1 and d in row["digit_effect"]:
                p[row["digit_effect"][d]] += np.exp(x["logprob"])
        if p.sum():
            p /= p.sum()
        groups.setdefault((row["clip"], row["w"]), []).append((p, row.get("digit_mass", 0)))
    q, matches, masses = {}, [], []
    for (c, w), values in groups.items():
        ps, ms = zip(*values)
        p, mass = np.mean(ps, 0), float(np.mean(ms))
        if mass < .5:
            p = np.eye(8)[7]
        q.setdefault(c, {})[str(w)] = p.tolist()
        masses += list(ms)
        matches += [int(np.argmax(ps[i]) == np.argmax(ps[j])) for i in range(len(ps)) for j in range(i)]
    json.dump(q, open(OUT / f"q_field_{split_part}.json", "w"))
    out = {"windows": len(groups), "mean_digit_mass": float(np.mean(masses)) if masses else float("nan"), "permutation_agreement": float(np.mean(matches)) if matches else float("nan")}
    print(json.dumps(out))
    return q


def text(url, split_part):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "text.jsonl"
    done = {x["clip"] for x in map(json.loads, open(path))} if path.exists() else set()
    cached = {}
    old = REPO / "runs/r4/coach_V1.jsonl"
    if old.exists():
        cached = {x["clip"]: x for x in map(json.loads, open(old)) if "out" in x}
    todo = [x for x in names(split_part) if x not in done]
    with open(path, "a") as f, ThreadPoolExecutor(3) as pool:
        for i, (c, row) in enumerate(zip(todo, pool.map(lambda c: dict(cached[c], source="r4_cache") if c in cached else dict(r4.ask(url, c, "V1"), source="request"), todo)), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(i, c, row["source"], flush=True)
    text_q(split_part)


def text_q(split_part):
    wanted = set(names(split_part))
    rows = {x["clip"]: x for x in map(json.loads, open(OUT / "text.jsonl")) if x["clip"] in wanted and "out" in x}
    mp = {"jump": 0, "dive": 1, "crouch": 2, "punch": 3, "walk": 4, "idle": 5, "swim": 6}
    q = {}
    for c, row in rows.items():
        q[c] = {}
        for w in range(20):
            got = set()
            for s in row["out"]["timeline"]:
                if min(float(s["t1"]), w + 1) - max(float(s["t0"]), w) >= .3:
                    got |= {mp[x] for x in r4.classes(s["did"]) if x in mp}
            p = np.zeros(8)
            p[list(got) if got else [7]] = 1 / max(1, len(got))
            q[c][str(w)] = p.tolist()
    json.dump(q, open(OUT / f"q_text_{split_part}.json", "w"))
    print(json.dumps({"clips": len(q), "windows": sum(map(len, q.values()))}))
    return q


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = trunk(12, nn.ReLU)
        self.goal = nn.Embedding(8, 32)
        self.drop = nn.Dropout(float(os.environ.get("R5_DROP", "0.5")))
        self.mlp = nn.Sequential(nn.Linear(3168, 256), nn.ReLU())
        self.stick = nn.Linear(256, 25)
        self.buttons = nn.Linear(256, 3)

    def forward(self, x, goals, uncond=False):
        z = self.drop(self.trunk(x.float() / 255))
        e = self.goal(goals)
        if uncond:
            e = torch.zeros_like(e)
        if goals.ndim == 2:
            z = z[:, None].expand(-1, goals.shape[1], -1)
        h = self.mlp(torch.cat([z, e], -1))
        return self.stick(h), self.buttons(h)


def init_trunk(model):
    path = REPO / "runs/r2/sm64_explore_c/ckpt.pt"
    if not path.exists():
        return False
    state = torch.load(path, map_location="cpu", weights_only=False).get("policy", {})
    take = {k.replace("body.0.", ""): v for k, v in state.items() if k.startswith("body.0.")}
    if set(take) != set(model.trunk.state_dict()) or any(take[k].shape != v.shape for k, v in model.trunk.state_dict().items()):
        return False
    model.trunk.load_state_dict(take)
    return True


def packet_map(xs, seed):
    rng, out = np.random.default_rng(int(seed)), {}
    for p in sorted(set(map(policy, xs))):
        group = sorted(x for x in xs if policy(x) == p)
        if len(group) < 2:
            raise ValueError(f"cannot derange singleton policy group: {group}")
        shift = int(rng.integers(1, len(group)))
        out.update({x: group[(i + shift) % len(group)] for i, x in enumerate(group)})
    return out


def load_frames(xs, light=False):
    out, acts = {}, {}
    for c in xs:
        z = r4.load(c)
        acts[c] = z[2].astype(np.int64)
        if light:
            out[c] = None
            continue
        out[c] = np.stack([cv2.resize(r4.frame(z, t), (128, 96), interpolation=cv2.INTER_AREA)[..., ::-1] for t in range(200)])
        acts[c] = z[2].astype(np.int64)
    return out, acts


def stacks(frames, cs, ts, blind=False):
    x = np.zeros((len(cs), 12, 96, 128), np.uint8)
    if blind:
        return x
    for j, (c, t) in enumerate(zip(cs, ts)):
        for k, u in enumerate(range(t - 3, t + 1)):
            if u >= 0:
                x[j, 3 * k : 3 * k + 3] = frames[c][u].transpose(2, 0, 1)
    return x


def model_logp(model, x, act, uncond=False):
    g = torch.arange(8, device=x.device)[None].expand(len(x), -1)
    stick, buttons = model(x, g, uncond)
    lp = [F.log_softmax(stick, -1).gather(-1, act[:, None, 0, None].expand(-1, 8, 1)).squeeze(-1)]
    for j in range(3):
        lp.append(-F.binary_cross_entropy_with_logits(buttons[:, :, j], act[:, None, j + 1].float().expand(-1, 8), reduction="none"))
    return torch.stack(lp, -1)


def train(channel, arm, seed):
    seed, updates, batch = int(seed), int(os.environ.get("R5_UPDATES", "3000")), int(os.environ.get("R5_BATCH", "256"))
    assert arm in ("true", "shuffle", "uncond", "blind", "blindshuffle")
    torch.manual_seed(seed)
    rng, dev = np.random.default_rng(seed), torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xs, q = names("train"), json.load(open(OUT / f"q_{channel}_train.json"))
    frames, acts = load_frames(xs, "blind" in arm)
    mapping = packet_map(xs, seed + 1701) if "shuffle" in arm else {x: x for x in xs}
    model = Student()
    pretrained = init_trunk(model)
    model.to(dev).train()
    for p_ in model.trunk.parameters():
        p_.requires_grad_(False)
    opt = torch.optim.AdamW([p_ for p_ in model.parameters() if p_.requires_grad], lr=3e-4, weight_decay=0.05)
    hs, hq = names("heldout"), json.load(open(OUT / f"q_{channel}_heldout.json"))
    hframes, hacts = load_frames(hs, "blind" in arm)
    best, curve = (float("inf"), None, 0), []
    for u in range(updates):
        ci, ts = rng.integers(len(xs), size=batch), rng.integers(200, size=batch)
        cs = [xs[i] for i in ci]
        x = torch.from_numpy(stacks(frames, cs, ts, "blind" in arm)).to(dev)
        a = torch.from_numpy(np.stack([acts[c][t] for c, t in zip(cs, ts)])).to(dev)
        qq = torch.tensor(np.stack([q[mapping[c]][str(min(19, (int(t) + LAG) // 10))] for c, t in zip(cs, ts)]), device=dev)
        loss = -(model_logp(model, x, a, arm == "uncond").sum(-1) * qq).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if u % 50 == 0 or u + 1 == updates:
            model.eval()
            with torch.no_grad():
                v = []
                for c in hs:
                    hx = torch.from_numpy(stacks(hframes, [c] * 200, np.arange(200), "blind" in arm)).to(dev)
                    hqq = torch.tensor(np.stack([hq[c][str(min(19, (t + LAG) // 10))] for t in range(200)]), device=dev)
                    v.append(-(model_logp(model, hx, torch.from_numpy(hacts[c]).to(dev), arm == "uncond").sum(-1) * hqq).sum(-1).mean().item())
            model.train()
            curve.append((u, float(np.mean(v))))
            if curve[-1][1] < best[0]:
                best = (curve[-1][1], {k: t.detach().clone() for k, t in model.state_dict().items()}, u)
            print(u, float(loss.detach()), curve[-1][1], flush=True)
    model.load_state_dict(best[1])
    config = {"channel": channel, "arm": arm, "seed": seed, "updates": updates, "batch": batch, "pretrained_trunk": pretrained, "shuffle": mapping if "shuffle" in arm else None, "shuffle_method": "seeded_same_policy_derangement", "blind": "blind" in arm, "uncond": arm == "uncond", "best_update": best[2], "best_heldout_nll": best[0], "curve": curve, "frozen_trunk": True, "dropout": float(os.environ.get("R5_DROP", "0.5")), "weight_decay": 0.05}
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": config}, OUT / f"ckpt_{channel}_{arm}_{seed}.pt")
    print(json.dumps(config))


def load_model(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = Student().to(dev)
    m.load_state_dict(ck["model"])
    return m.eval(), ck["config"]


def ci(values, rng, n=2000):
    values = np.asarray(values, float)
    if not len(values):
        return [float("nan")] * 2
    z = np.array([rng.choice(values, len(values), replace=True).mean() for _ in range(n)])
    return np.percentile(z, [2.5, 97.5]).tolist()


def y1(channel, seed):
    seed, dev, xs = int(seed), torch.device("cuda" if torch.cuda.is_available() else "cpu"), names("heldout")
    q = json.load(open(OUT / f"q_{channel}_heldout.json"))
    frames, acts, mapping = (*load_frames(xs), packet_map(xs, int(seed) + 2701))
    models = {a: load_model(OUT / f"ckpt_{channel}_{a}_{seed}.pt", dev) for a in ("true", "shuffle", "uncond")}
    per = {a: {p: [] for p in ("true", "shuffled")} for a in ("true", "shuffle")}
    for c in xs:
        ts = np.arange(200)
        x = torch.from_numpy(stacks(frames, [c] * 200, ts)).to(dev)
        a = torch.from_numpy(acts[c]).to(dev)
        with torch.no_grad():
            base = model_logp(models["uncond"][0], x, a, True)
            for arm in per:
                lp = model_logp(models[arm][0], x, a, models[arm][1]["uncond"])
                for packet, src in (("true", c), ("shuffled", mapping[c])):
                    qq = torch.tensor(np.stack([q[src][str(min(19, (t + LAG) // 10))] for t in ts]), device=dev)
                    per[arm][packet].append(((lp - base) * qq[:, :, None]).sum(1).mean(0).cpu().numpy() / np.log(2))
    rng, out = np.random.default_rng(seed + 3701), {}
    for arm in per:
        for packet, rows in per[arm].items():
            rows = np.stack(rows)
            vals = np.c_[rows, rows.sum(1)]
            out[f"{arm}_{packet}"] = {h: {"mean": float(vals[:, j].mean()), "ci": ci(vals[:, j], rng)} for j, h in enumerate(("stick", "A", "B", "Z", "total"))}
    out["heldout_shuffle"] = mapping
    json.dump(out, open(OUT / f"y1_{channel}_{seed}.json", "w"), indent=1)
    print(json.dumps(out))


def sample_actions(model, cfg, hist, goals, dev):
    with torch.no_grad():
        stick, buttons = model(torch.from_numpy(hist).to(dev), torch.from_numpy(goals).to(dev), cfg["uncond"])
        s = torch.multinomial(F.softmax(stick, -1), 1)
        b = torch.bernoulli(torch.sigmoid(buttons))
    return torch.cat([s, b.long()], 1).cpu().numpy()


def roll(ckpt, games="32", episodes="1", seed="0", adapter="1", shards="2"):
    from couch.adapter.fleet import make
    games, episodes, seed, dev = int(games), int(episodes), int(seed), torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = Path(ckpt) if Path(ckpt).exists() else OUT / ckpt
    model, cfg = load_model(path, dev)
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 99173])
    env = make(games, OUT / "sims" / f"{path.stem}_{seed}", seed, shards=int(shards), adapters=(int(adapter),), buttons=r4.BUTTONS, episode_ticks=601, prefix=(30, 100), stagger=False, exe=r4.EXE)
    cmds, actions, telem = [], [], []
    try:
        view = env.frames.copy()
        for ep in range(episodes):
            hist = np.zeros((games, 12, 96, 128), np.uint8)
            ec, ea, et = [], [], []
            trial = rng.choice(COMMANDS, (30, games))
            for t in range(600):
                x = np.stack([cv2.resize(im, (128, 96), interpolation=cv2.INTER_AREA).transpose(2, 0, 1) for im in view])
                hist = np.concatenate([hist[:, 3:], x], 1)
                if cfg["blind"]:
                    hist[:] = 0
                g = trial[t // 20].astype(np.int64)
                a = sample_actions(model, cfg, hist, g, dev)
                ec.append(g); ea.append(a); et.append(env.telem())
                view = env.step(a).copy()
            et.append(env.telem())
            cmds.append(ec); actions.append(ea); telem.append(et)
            if ep + 1 < episodes:
                view = env.step(np.zeros((games, 4), int)).copy()
    finally:
        env.close()
    dest = OUT / f"roll_{path.stem}_{seed}.npz"
    np.savez(dest, command=np.asarray(cmds), action=np.asarray(actions), tel=np.asarray(telem), ckpt=str(path), seed=seed)
    print(dest)


def effect_times(tel):
    ns = [r4.NAMES.get(int(a), "?") for a in tel["action"]]
    out = []
    for tag in ("jump", "dive", "crouch"):
        hit = np.array([bool(re.match(DIVE if tag == "dive" else r4.FINE[tag], n)) for n in ns])
        q = [i for i in range(1, 11) if hit[i] and not hit[i - 1]]
        out.append(q[0] if q else None)
    walk = np.array([n == "ACT_WALKING" for n in ns])
    path = np.r_[0, np.cumsum(np.hypot(np.diff(tel["x"]), np.diff(tel["z"])))]
    q = [i for i in range(1, 21) if walk[1 : i + 1].sum() >= 15 and path[i] >= 400]
    out.append(q[0] if q else None)
    idle = np.array([r4.klass(a) == "idle" and "CROUCH" not in n and abs(v) < 1 for a, n, v in zip(tel["action"], ns, tel["fvel"])])
    q = [b - 1 for a, b in r4.runs(idle & (np.arange(21) >= 1)) if b - a >= 10]
    out.append(q[0] if q else None)
    return out


def eligible(t):
    n, a = r4.NAMES.get(int(t["action"]), "?"), int(t["action"])
    return bool(t["level"] > 0 and a and not (int(t["flags"]) & 2) and (a & 0x1C0) in (0, 0x40) and r4.klass(a) not in ("death", "swim", "dialog", "door") and not re.search(r"DOOR|WARP|TELEPORT|EXIT|ENTERING", n))


def mutual(rows):
    if not rows:
        return float("nan")
    a = np.zeros((5, 6))
    for c, e in rows:
        a[COMMANDS.index(c), e] += 1
    p = a / a.sum()
    px, py = p.sum(1), p.sum(0)
    return float(sum(p[i, j] * np.log2(p[i, j] / (px[i] * py[j])) for i in range(5) for j in range(6) if p[i, j]))


def score(*rolls):
    grouped = {}
    for rp in rolls:
        z, games = np.load(rp, allow_pickle=True), []
        cmd, tel = z["command"], z["tel"]
        for ep in range(cmd.shape[0]):
            for g in range(cmd.shape[2]):
                trials = []
                for j in range(30):
                    tt, c = tel[ep, 20 * j : 20 * j + 21, g], int(cmd[ep, 20 * j, g])
                    if eligible(tt[0]):
                        times = effect_times(tt)
                        first = min([(v, k) for k, v in enumerate(times) if v is not None], default=(99, 5))[1]
                        trials.append((c, [v is not None for v in times], first))
                games.append(trials)
        key = Path(str(z["ckpt"])).stem
        grouped.setdefault(key, []).extend(games)
    all_out = {}
    for key, games in grouped.items():
        def summary(sample):
            rs = [r for i in sample for r in games[i]]
            matrix = [[np.mean([x[1][k] for x in rs if x[0] == c]) if any(x[0] == c for x in rs) else float("nan") for k in range(5)] for c in COMMANDS]
            diag = [matrix[i][i] for i in range(5)]
            return np.array(diag + [np.nanmean(diag), mutual([(x[0], x[2]) for x in rs])] + sum(matrix, []))
        point = summary(range(len(games)))
        rng = np.random.default_rng(4801)
        boots = np.stack([summary(rng.integers(len(games), size=len(games))) for _ in range(2000)])
        rs = [r for x in games for r in x]
        matrix = np.array([[np.mean([r[1][k] for r in rs if r[0] == c]) if any(r[0] == c for r in rs) else float("nan") for k in range(5)] for c in COMMANDS])
        matrix_ci = np.nanpercentile(boots[:, 7:].reshape(-1, 5, 5), [2.5, 97.5], axis=0)
        all_out[key] = {"eligible": {TAGS[c]: sum(r[0] == c for r in rs) for c in COMMANDS}, "success": {TAGS[c]: float(point[i]) for i, c in enumerate(COMMANDS)}, "success_ci": {TAGS[c]: np.nanpercentile(boots[:, i], [2.5, 97.5]).tolist() for i, c in enumerate(COMMANDS)}, "macro": float(point[5]), "macro_ci": np.nanpercentile(boots[:, 5], [2.5, 97.5]).tolist(), "matrix": matrix.tolist(), "matrix_ci": matrix_ci.transpose(1, 2, 0).tolist(), "mi": float(point[6]), "mi_ci": np.nanpercentile(boots[:, 6], [2.5, 97.5]).tolist(), "games": len(games)}
    json.dump(all_out, open(OUT / "score.json", "w"), indent=1)
    print(json.dumps(all_out))


def report():
    rows = json.load(open(OUT / "score.json"))
    parsed = {}
    for k, v in rows.items():
        m = re.match(r"ckpt_(field|text)_(true|shuffle|uncond|blind)_(\d+)", k)
        if m:
            parsed[(m[1], m[2], int(m[3]))] = v["macro"]
    rng, table = np.random.default_rng(5801), {}
    for channel in ("field", "text"):
        for arm in ("shuffle", "uncond", "blind"):
            seeds = sorted(s for c, a, s in parsed if c == channel and a == "true" and (channel, arm, s) in parsed)
            d = [parsed[(channel, "true", s)] - parsed[(channel, arm, s)] for s in seeds]
            table[f"{channel}:true-{arm}"] = {"n": len(d), "mean": float(np.mean(d)) if d else float("nan"), "ci": ci(d, rng) if d else [float("nan")] * 2}
    gpu_s = 0.0
    for p in OUT.glob("field_*.jsonl"):
        for x in map(json.loads, open(p)):
            gpu_s += float((x.get("timings") or {}).get("prompt_ms", 0) + (x.get("timings") or {}).get("predicted_ms", 0)) / 1000 or float(x.get("wall_s", 0))
    if (OUT / "text.jsonl").exists():
        for x in map(json.loads, open(OUT / "text.jsonl")):
            gpu_s += float((x.get("timings") or {}).get("prompt_ms", 0) + (x.get("timings") or {}).get("predicted_ms", 0)) / 1000 or float(x.get("wall_s", 0))
    out = {"paired_macro_differences": table, "coach_gpu_seconds": gpu_s}
    json.dump(out, open(OUT / "report.json", "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
