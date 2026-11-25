import argparse
import glob
import io
import json
import os
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import HOP, PLACES, Net, Places, Tape, depths, load_net, publish, read_window, renumber, stack_windows, unroll, where_at, where_loss, widen, wonders
from couch.configs import load

REPO = Path(__file__).resolve().parents[1]
BASE = ("You are an expert video-game analyst. You look carefully at every image you are given, frame by frame, and reason about what each "
        "one shows and how the frames connect in time before you answer. You answer with the requested JSON only.")
DEV = "Review the recording you are given and answer with the requested JSON. Do not run commands and do not read or write files."
SCHEMA = {"type": "object", "properties": {"rows": {"type": "array", "items": {"type": "object", "properties": {"row": {"type": "integer"}, "place": {"type": "string"}, "at": {"type": "integer"}},
          "required": ["row", "place", "at"], "additionalProperties": False}}}, "required": ["rows"], "additionalProperties": False}
STAGES = {"type": "object", "properties": {"stages": {"type": "array", "items": {"type": "object", "properties": {"after": {"type": "string"}, "name": {"type": "string"}, "looks": {"type": "string"},
          "do": {"type": "string"}, "others": {"type": "string"}}, "required": ["after", "name", "looks", "do", "others"], "additionalProperties": False}}}, "required": ["stages"], "additionalProperties": False}
KNOW = {"type": "object", "properties": {"places": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "looks": {"type": "string"}, "do": {"type": "string"}},
        "required": ["name", "looks", "do"], "additionalProperties": False}}, "not_the_way": {"type": "array", "items": {"type": "string"}}, "last_step": {"type": "string"}},
        "required": ["places", "not_the_way", "last_step"], "additionalProperties": False}
NEXT = {"type": "object", "properties": {"taken": {"type": "string"}, "star": {"type": "string"}, "course": {"type": "string"}, "why": {"type": "string"}}, "required": ["taken", "star", "course", "why"],
        "additionalProperties": False}
STEP, FRAMES, KEEP, GAP, PER, ROWS = 20, 4, 10, 300, 3, 12


def setting(context, goal):
    held = goal.get("held", [])
    return context + (f" The player holds {len(held)} star{'s' * (len(held) != 1)}: {'; '.join(held)}." if held else " The player holds no star yet.") + f" The player's goal now is the star \"{goal['star']}\"."


def coach(know):
    places = " ".join(f"{i + 1}. {p['name']}: {p['looks']} Do: {p['do']}" + (f" (A choice. With another option highlighted, or none yet, the player has not made this step and is still at {i}: {p['others']})"
                                                                             if p.get("others") else "") for i, p in enumerate(know["places"]))
    return (" What a coach who has finished this game says of the way to this star (the coach's knowledge of the game, not the player's own findings). The places on the way, in order: " + places +
            " Not the way: " + " ".join(know["not_the_way"]) + " The last step: " + know["last_step"])


def choices(context, goal):
    return (setting(context, goal) + coach(goal["know"]) + " A child playing this game for the first time also passes screens where the game asks for a choice on the way to this star: which "
            "level, mission, act or star to play, where to travel, which answer to give. Name every such screen the player must pass on the way where the choice decides whether this star can "
            "be reached: the place of the coach's list it comes right after (after: that place's name exactly as written above, or \"start\" when it comes before the first), a short name, "
            "what the screen looks like with the option the coach names highlighted, so that it can be recognised in a single frame (looks), what to press there to take that option (do), "
            "and how a frame with another option highlighted, or with no option shown yet, differs from it (others). Leave out screens that ask nothing and places already on the list. "
            "Answer with JSON {\"stages\": [{\"after\": ..., \"name\": ..., \"looks\": ..., \"do\": ..., \"others\": ...}, ...]} ([] when the way has no such screen).")


def brief(context, goal):
    return (setting(context, goal) + " You know this game well. Write what a coach who has finished it would tell a new player before this goal. First the places on the way, in order, from where a "
            "life begins to the moment the goal is reached: for each a short name, what it looks like on the screen so that it can be recognised in a single frame of the player's own play (looks), and "
            "what to do there with the controller to get to the next one, with what hurts or throws the player back (do). Leave no step out: a new player gets lost between any two places that are far "
            "apart, so name every stretch of ground, bridge, slope, turn and gate that is passed, and the stages of the last fight. Then the things that look like the way and are not, each with how to "
            "tell it from the way and where to go instead (not_the_way). Then exactly how the last step is done, button by button, and what undoes it (last_step). Be concrete and complete: this text "
            "will stand before every later question about the player's play. Answer with JSON {\"places\": [{\"name\": ..., \"looks\": ..., \"do\": ...}, ...], \"not_the_way\": [...], \"last_step\": ...}.")


def what_next(context, goal):
    return (setting(context, goal) + " The player's star counter has just risen. The image shows that moment of the player's own play: four frames in time order, one every two seconds. Say which star "
            "the player has just taken, by the name the game gives it (taken; \"none\" when the frames do not show a star being taken). Then, counting that star as held, say which star the player "
            "should go for next (star, by the name the game gives it, and course): the one that asks the least new ground and the fewest new skills beyond what getting the held stars has already "
            "taught, and why. Answer with JSON {\"taken\": ..., \"star\": ..., \"course\": ..., \"why\": ...}.")


def question(context, goal, n):
    return (setting(context, goal) + coach(goal["know"]) + f" The images show {n} short stretches of the player's own play at the game's full resolution, one per row, numbered at the left; the numbering "
            "runs on from image to image. Each row is 4 frames in time order, one every 2 seconds, oldest on the left; the rows are unrelated moments, often of different lives. For every one say where "
            f"the player is at its end in a few words (place), and the number of the place in the coach's list where the player is at its end (at: 1 to {len(goal['know']['places'])}, or 0 when the player "
            "is at none of them, off the way; on a choice screen of the list, its number only while the option the coach names is highlighted). Answer with JSON {\"rows\": [{\"row\": ..., \"place\": ..., \"at\": ...}, ...], one entry per stretch, by its number.")


def sheet(stretches, first=1):
    rows = []
    for n, fs in enumerate(stretches):
        tiles = [cv2.resize(np.ascontiguousarray(f), (320, 240), interpolation=cv2.INTER_NEAREST) for f in fs]
        row = np.concatenate(sum([[t, np.full((240, 6, 3), 255, np.uint8)] for t in tiles], [])[:-1], 1)
        tag = np.zeros((240, 56, 3), np.uint8)
        text = str(first + n)
        cv2.putText(tag, text, (4, 134), cv2.FONT_HERSHEY_SIMPLEX, 1.4 if len(text) < 2 else 0.9, (255, 255, 255), 3 if len(text) < 2 else 2, cv2.LINE_AA)
        rows.append(np.concatenate([tag, row], 1))
    gap = np.full((10, rows[0].shape[1], 3), 255, np.uint8)
    return np.concatenate(sum([[r, gap] for r in rows], [])[:-1], 0)


def read_net(path, dev):
    s = torch.load(path, map_location="cpu", weights_only=False)
    net = Net(s["cfg"]["size"], s["cfg"]["ctx"], s["cfg"].get("button_floor", 0.01))
    net.load_state_dict(widen(s["net"])[0], strict=False)
    return net.to(dev).eval()


def archive(actor):
    shots = {}
    for f in sorted(glob.glob(str(actor / "archive" / "a*.npz"))):
        with np.load(f) as z:
            shots[int(Path(f).stem[1:])] = (f, int(z["n"]), int(z["stride"]), len(z["act"]))
    return shots


def frames(shots, body, ticks):
    out = []
    for t in ticks:
        hit = [(t0, v) for t0, v in shots.items() if t0 <= t < t0 + v[3] * v[2] and (t - t0) % v[2] == 0]
        if not hit:
            return None
        t0, (f, n, stride, _) = hit[0]
        r = (t - t0) // stride
        with np.load(f) as z:
            out.append(np.asarray(Image.open(io.BytesIO(z["jpg"][z["off"][r * n + body]:z["off"][r * n + body + 1]].tobytes())).convert("RGB")))
    return out


@torch.no_grad()
def snap(a):
    run, out, dev, rng = Path(a.run), Path(a.store) / "pending", torch.device(a.device), np.random.default_rng(a.seed)
    out.mkdir(parents=True, exist_ok=True)
    net = read_net(run / "pool" / "policy.pt", dev)
    if a.net:
        net.where.load_state_dict(read_net(Path(a.net), dev).where.state_dict())
    cands, tapes_of, screens = [], [], []
    for actor in sorted(run.glob("A[0-9]*")):
        tapes = sorted(glob.glob(str(run / "pool" / f"{actor.name}-*")))
        if not tapes:
            continue
        tp, shots = Tape(tapes[0]), archive(actor)
        if not shots:
            continue
        tapes_of.append((actor, tp, shots))
        lo, hi = max(tp.oldest + STEP * FRAMES, min(shots)), min(int(tp.t) - 1, max(t0 + v[3] * v[2] for t0, v in shots.items()) - 1)
        lit, first, cut = (np.asarray(getattr(tp, k)) for k in ("lit", "first", "cut"))
        for t in np.arange((lo // a.every + 1) * a.every, hi, a.every):
            span = np.arange(t - STEP * (FRAMES - 1), t + 1) % tp.c
            for b in np.flatnonzero(lit[span].all(0) & ~first[span[1:]].any(0) & ~cut[span].any(0)):
                cands.append((actor, tp, shots, int(b), int(t)))
            if a.screen:
                shown = lit[[(t - 1) % tp.c, t % tp.c]].all(0) & (~lit[np.arange(t - a.after, t - 1) % tp.c]).any(0) & ~first[span[1:]].any(0)
                if a.closes:
                    shown &= (~lit[np.arange(t + 1, t + a.closes + 1) % tp.c]).any(0) & (t + a.closes < int(tp.t))
                screens += [(actor, tp, shots, int(b), int(t)) for b in np.flatnonzero(shown)]
    if not cands:
        raise SystemExit("no candidate moments on tape")
    toks = np.stack([c[1].frames([c[4] % c[1].c], c[3])[0] for c in cands])
    phi, ent, argmax = [], [], []
    for i in range(0, len(toks), 512):
        y = net.where(torch.as_tensor(toks[i:i + 512]).to(dev)).float()
        p = y.softmax(-1)
        phi.append(where_at(y).cpu().numpy())
        ent.append(-(p * p.clamp(min=1e-9).log()).sum(-1).cpu().numpy())
        argmax.append(y.argmax(-1).cpu().numpy())
    phi, ent, argmax = np.concatenate(phi), np.concatenate(ent), np.concatenate(argmax)
    front, mark, high = np.zeros(len(cands), bool), {}, np.zeros(len(cands), np.int64)
    for actor, tp, shots in tapes_of:
        rows = np.arange(tp.oldest, int(tp.t))
        went, first = np.asarray(tp.went)[rows % tp.c].astype(np.float32), np.asarray(tp.first)[rows % tp.c]
        if os.path.exists(os.path.join(tp.path, "rung.npy")):
            level = np.asarray(tp.rung)[rows % tp.c].astype(np.float32)
        else:
            session = np.cumsum(first, 0)
            level = np.zeros_like(went)
            for b in range(tp.n):
                for k in np.unique(session[:, b]):
                    m = session[:, b] == k
                    level[m, b] = np.cumsum(went[m, b])
        mark[actor.name] = (rows, went, level)
    edge = np.quantile(np.concatenate([v[2][v[1] > 0] for v in mark.values()] or [np.zeros(1)]), a.edge)
    for i, (actor, tp, shots, b, t) in enumerate(cands):
        rows, went, level = mark[actor.name]
        j = t - rows[0]
        high[i] = int(level[j, b])
        lo = max(0, j - 200)
        steps = np.flatnonzero((went[lo:j - 19, b] > 0) & (level[lo:j - 19, b] >= edge)) if j - 19 > lo else []
        front[i] = len(steps) > 0
    picked, taken = [], {}

    def take(order, k, kind):
        for i in order:
            if k <= 0:
                return
            actor, tp, shots, b, t = cands[i]
            near = taken.setdefault((actor.name, b), [])
            if any(abs(t - u) < GAP for u in near):
                continue
            near.append(t)
            picked.append((i, kind))
            k -= 1

    index = {(c[0].name, c[3], c[4]): i for i, c in enumerate(cands)}
    awe = np.full(len(cands), -np.inf)
    P, T = 448, 160
    for j in range(0, a.windows, 8):
        picks = []
        for _ in range(8):
            actor, tp, shots = tapes_of[rng.integers(len(tapes_of))]
            b = int(rng.integers(tp.n))
            lo, hi = tp.oldest + P + 64, int(tp.ready()[b]) - T - 1
            if hi > lo:
                picks.append((actor, tp, b, int(rng.integers(lo, hi))))
        if not picks:
            continue
        bt = {k: torch.as_tensor(v).to(dev) for k, v in stack_windows([read_window(tp, b, s0, T, P) for _, tp, b, s0 in picks]).items()}
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            h = unroll(net, bt)
        unsure, whole = wonders(net, h.float(), bt["pad"], P, T)
        y, clear, _, _ = depths(net, bt)
        deep = clear & (net.depth.read(y)[0] >= HOP * (net.depth.far / HOP).round())
        unsure = torch.where(whole & bt["lit"][:, P:P + T] & deep[:, P:P + T], unsure, -float("inf")).cpu().numpy()
        for (actor, tp, b, s0), u in zip(picks, unsure, strict=True):
            for k in range(T):
                i = index.get((actor.name, b, s0 + k))
                if i is not None:
                    awe[i] = max(awe[i], float(u[k]))
    n0 = len(cands)
    cands += screens
    phi, ent = np.r_[phi, np.zeros(len(screens), np.float32)], np.r_[ent, np.zeros(len(screens), np.float32)]
    take([n0 + i for i in rng.permutation(len(screens))], a.screen, "screen")
    top = max([k for k in np.unique(high) if (high >= k).sum() >= a.mass] or [0])
    take([i for i in rng.permutation(n0) if high[i] >= top and top > 0], a.n // 3, "top")
    take([i for i in rng.permutation(n0) if front[i]], a.n // 6, "front")
    take([i for i in rng.permutation(n0) if argmax[i] > 0], a.n // 3, "even")
    take(np.argsort(-awe)[:int(np.isfinite(awe).sum())], a.n // 6, "wonder")
    take(np.argsort(-phi[:n0]), a.far, "far")
    take(np.argsort(-ent[:n0]), a.unsure, "unsure")
    take(np.argsort(-ent[:n0]), a.n - 2 * (a.n // 3) - 2 * (a.n // 6), "unsure")
    stamp = time.strftime("%m%d%H%M%S")
    made = 0
    for i, kind in picked:
        actor, tp, shots, b, t = cands[i]
        fs = frames(shots, b, [t - STEP * j for j in range(FRAMES - 1, -1, -1)])
        if fs is None:
            continue
        keep = 1 if kind == "screen" else KEEP
        tok = tp.frames(np.arange(t - keep + 1, t + 1) % tp.c, b)
        np.savez(out / f"{stamp}-{actor.name}-{b}-{t}.npz", tok=tok, frames=np.stack(fs), run=str(run), actor=actor.name, body=b, t=t, kind=kind, phi=np.float32(phi[i]), ent=np.float32(ent[i]))
        made += 1
    print(json.dumps({"candidates": len(cands), "pending": made, "edge": float(edge), "front": int(front.sum()), "top": int(top), "screens": len(screens), "kinds": {k: sum(x == k for _, x in picked) for k in ("screen", "top", "front", "wonder", "far", "unsure", "even")}}))


def ask(a):
    from couch.agent.s2 import S2
    store = Path(a.store)
    goal = json.load(open(store / "goal.json"))
    cfg = load(a.game)["teach"]
    todo = sorted((store / "pending").glob("*.npz"))[:a.n]
    if not todo:
        raise SystemExit("nothing pending")
    (store / "seen").mkdir(exist_ok=True)
    s2 = S2(model=a.model, effort=a.effort, base=BASE, instructions=DEV, log=str(store / "s2.jsonl"), timeout=900, workers=6, max_weekly=a.max_weekly)
    jobs = []
    for i in range(0, len(todo), ROWS):
        part = todo[i:i + ROWS]
        shown = [np.load(f)["frames"] for f in part]
        imgs = [sheet(shown[j:j + PER], first=j + 1) for j in range(0, len(part), PER)]
        jobs.append((part, imgs, s2.ask(question(cfg["context"], goal, len(part)), imgs, schema=SCHEMA, key=f"place{i // ROWS}", scale=1, timeout=900)))
    placed = 0
    for part, imgs, f in jobs:
        for e in (f.result() or {}).get("rows", []):
            if not 1 <= int(e["row"]) <= len(part):
                continue
            src = part[int(e["row"]) - 1]
            with np.load(src) as z:
                np.savez(store / src.name, tok=z["tok"], at=np.int16(e["at"]), goal=goal["star"], place=e["place"], run=z["run"], actor=z["actor"], body=z["body"], t=z["t"], kind=z["kind"])
                cv2.imwrite(str(store / "seen" / f"{src.stem}.jpg"), sheet([z["frames"]], first=int(e["at"]))[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
            src.unlink()
            placed += 1
    row = {"time": time.strftime("%F %T"), "asked": len(todo), "placed": placed, "calls": len(jobs), "tokens": int(s2.tokens), "weekly_meter_percent": s2.meter()}
    with open(store / "rounds.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row))
    s2.close()


def fit(a):
    dev, rng = torch.device(a.device), np.random.default_rng(a.seed)
    net, s, _ = load_net(a.ckpt, dev)
    places = Places(a.store)
    places.scan()
    names = sorted(f.name for f in Path(a.store).glob("*.npz") if f.name in places.known)
    held = {f for f in names if zlib.crc32(f.rsplit("-", 1)[0].encode()) % 10 == 0}
    test, train = Places(a.store), Places(a.store)
    test.goal, test.known, train.goal, train.known = places.goal, set(names) - held, places.goal, held
    test.scan()
    train.scan()
    opt = torch.optim.Adam(net.where.parameters(), lr=a.lr)
    net.where.train()
    for i in range(a.steps):
        lb = {k: torch.as_tensor(v).to(dev) for k, v in train.batch(rng, 256).items()}
        loss, st = where_loss(net, lb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.where.eval()
    with torch.no_grad():
        at, tok = np.concatenate(test.at), np.concatenate(test.tok)
        got = np.concatenate([net.where(torch.as_tensor(tok[i:i + 512]).to(dev)).argmax(-1).cpu().numpy() for i in range(0, len(at), 512)])
    by = {int(k): f"{int((got[at == k] == k).sum())}/{int((at == k).sum())}" for k in np.unique(at)}
    s["net"] = net.state_dict()
    publish(s, a.out)
    print(json.dumps({"train_frames": len(train), "held_out_frames": len(at), "held_out_right": round(float((got == at).mean()), 3), "by_place": by, "false_high_2": round(float((got >= at + 2).mean()), 3), "last_train": st}))


def confirm(a):
    from couch.agent.s2 import S2
    run, store = Path(a.run), Path(a.store)
    goal = json.load(open(store / "goal.json"))
    cfg = load(a.game)["teach"]
    rows = [json.loads(x) for x in open(run / "learn" / "learn.jsonl") if "kept_front" in x]
    todo = []
    for r in rows:
        key = r.get("file") or f"{json.load(open(run / 'pool' / r['kept_front'] / 'meta.json'))['meta']['id']}-{r['body']}-{r['at']}.npz"
        f = run / "pool" / "front" / key
        if not f.exists() or f.with_suffix(".ok").exists() or f.with_suffix(".no").exists():
            continue
        end = r["at"] // STEP * STEP
        fs = frames(archive(run / r["kept_front"].split("-")[0]), r["body"], [end - STEP * j for j in range(FRAMES - 1, -1, -1)])
        if fs is not None:
            todo.append((r, f, fs))
    if not todo:
        raise SystemExit("nothing to confirm")
    s2 = S2(model=a.model, effort=a.effort, base=BASE, instructions=DEV, log=str(store / "s2.jsonl"), timeout=900, workers=6, max_weekly=a.max_weekly)
    jobs = [(todo[i:i + ROWS], s2.ask(question(cfg["context"], goal, len(todo[i:i + ROWS])), [sheet([x[2] for x in todo[i:i + ROWS][j:j + PER]], first=j + 1) for j in range(0, len(todo[i:i + ROWS]), PER)],
                                       schema=SCHEMA, key=f"confirm{i // ROWS}", scale=1, timeout=900)) for i in range(0, len(todo), ROWS)]
    out = {"ok": 0, "no": 0}
    for part, fut in jobs:
        for e in (fut.result() or {}).get("rows", []):
            if not 1 <= int(e["row"]) <= len(part):
                continue
            r, f, fs = part[int(e["row"]) - 1]
            ok = int(e["at"]) >= max(1, int(r["place"]) - 1)
            f.with_suffix(".ok" if ok else ".no").write_text(json.dumps({"claimed": r["place"], "at": int(e["at"]), "place": e["place"]}))
            out["ok" if ok else "no"] += 1
            with np.load(f) as z:
                np.savez(store / f"front-{run.name}-{f.stem}.npz", tok=z["tok"][-KEEP:], at=np.int16(e["at"]), goal=goal["star"], place=e["place"], run=str(run), actor=r["kept_front"].split("-")[0], body=r["body"], t=r["at"], kind="confirm")
    row = {"time": time.strftime("%F %T"), "confirm": out, "calls": len(jobs), "tokens": int(s2.tokens), "weekly_meter_percent": s2.meter()}
    with open(store / "rounds.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row))
    s2.close()


def splice(know, found):
    """The coach's ladder with the choice screens the teacher named put in right after the places they follow; was[j] is the old number of new place j (0: new or off the way)."""
    names = [p["name"] for p in know["places"]]
    lost = [x["after"] for x in found if x["after"] != "start" and x["after"] not in names]
    if lost:
        raise SystemExit(f"choice screens after places not on the list: {lost}")
    new, was, seen = [], [0], set(names)
    for i, p in enumerate([None, *know["places"]]):
        if p is not None:
            new.append(p)
            was.append(i)
        for x in found:
            if x["after"] == ("start" if p is None else p["name"]) and x["name"] not in seen:
                seen.add(x["name"])
                new.append({k: x[k] for k in ("name", "looks", "do", "others")})
                was.append(0)
    if len(new) >= PLACES:
        raise SystemExit(f"a ladder of {len(new)} places does not fit the place reading's {PLACES - 1}")
    return new, was


def relabel(store, goal, new, was):
    """Write the new ladder and renumber every frame placed on the old one; the old goal is kept beside it."""
    back = {old: j for j, old in enumerate(was) if old > 0} | {0: 0}
    (store / f"goal-{time.strftime('%m%d%H%M%S')}.json").write_text(json.dumps(goal, indent=1))
    moved = 0
    for f in sorted(store.glob("*.npz")):
        with np.load(f) as z:
            if str(z["goal"]) != goal["star"]:
                continue
            d = {k: z[k] for k in z.files}
        d["at"] = np.int16(back.get(int(d["at"]), 0))
        np.savez(f.with_name(f.stem + ".tmp.npz"), **d)
        os.replace(f.with_name(f.stem + ".tmp.npz"), f)
        moved += 1
    goal = goal | {"know": goal["know"] | {"places": new}, "was": was}
    (store / "goal.tmp").write_text(json.dumps(goal, indent=1))
    os.replace(store / "goal.tmp", store / "goal.json")
    return moved


def stages(a):
    from couch.agent.s2 import S2
    store = Path(a.store)
    goal = json.load(open(store / "goal.json"))
    s2 = S2(model=a.model, effort=a.effort, base=BASE, instructions=DEV, log=str(store / "s2.jsonl"), timeout=900, workers=1, max_weekly=a.max_weekly)
    ans = s2.ask(choices(load(a.game)["teach"]["context"], goal), [], schema=STAGES, key="stages", effort=a.know, timeout=900).result()
    row = {"time": time.strftime("%F %T"), "stages": ans, "tokens": int(s2.tokens), "weekly_meter_percent": s2.meter()}
    s2.close()
    with open(store / "rounds.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    if not ans or not ans.get("stages"):
        raise SystemExit(f"no choice screen named: {ans}")
    new, was = splice(goal["know"], ans["stages"])
    if len(new) == len(goal["know"]["places"]):
        raise SystemExit("every screen named is on the list already")
    print(json.dumps({"places": [p["name"] for p in new], "was": was, "relabelled": relabel(store, goal, new, was), "tokens": row["tokens"]}))


def shift(a):
    """Carry a network's place reading and step counts over to the renumbered ladder (a new place starts unread until the store teaches it)."""
    was = json.load(open(Path(a.store) / "goal.json"))["was"]
    s = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    s["net"]["where.eye.9.weight"], s["net"]["where.eye.9.bias"] = renumber(s["net"]["where.eye.9.weight"], s["net"]["where.eye.9.bias"], was)
    if "stepped" in s:
        st = np.asarray(s["stepped"])
        s["stepped"] = np.array([st[old] if old > 0 or j == 0 else 0 for j, old in enumerate(was)] + [0] * (len(st) - len(was)), st.dtype)
    publish(s, a.out)
    print(json.dumps({"out": a.out, "was": was}))


def way_to(s2, a, goal):
    """The teacher writes the way to a goal (its places in order, what is not the way, the last step), then names the choice screens on it; None when it does not answer."""
    context = load(a.game)["teach"]["context"]
    know = s2.ask(brief(context, goal), [], schema=KNOW, key=f"know{len(goal.get('held', []))}", effort=a.know, timeout=900).result()
    if not know or not know.get("places"):
        return None
    found = s2.ask(choices(context, goal | {"know": know}), [], schema=STAGES, key=f"stages{len(goal.get('held', []))}", effort=a.know, timeout=900).result()
    if found and found.get("stages"):
        try:
            know = know | {"places": splice(know, found["stages"])[0]}
        except SystemExit:
            pass
    return goal | {"know": know}


def progress(a):
    """When the star counter of a body rises the teacher looks at that moment, says which star was taken and which to go for next, and writes the way to it; the store's new goal makes
    every learner read its place reading afresh and every actor start its ladder over. The frontier clips of the goal before stop being rehearsed. With no goal yet, the game's own
    first goal is written the same way."""
    from couch.agent.s2 import S2
    run, store = Path(a.run), Path(a.store)
    aim, cfg = store / "goal.json", load(a.game)["teach"]
    seen_at = run / "teach" / "objective.json"
    seen = json.load(open(seen_at)) if seen_at.exists() else {}
    goal = json.load(open(aim)) if aim.exists() else None
    rises = []
    for actor in sorted(run.glob("A[0-9]*")):
        rows = [json.loads(x) for x in open(actor / "events.jsonl")] if (actor / "events.jsonl").exists() else []
        rises += [(actor, i, e) for i, e in enumerate(e for e in rows if e.get("kind") == "objective") if i >= seen.get(actor.name, 0)]
    if goal is not None and not rises:
        raise SystemExit("no star taken")
    s2 = S2(model=a.model, effort=a.effort, base=BASE, instructions=DEV, log=str(store / "s2.jsonl"), timeout=900, workers=2, max_weekly=a.max_weekly)
    new, shown = None, 0
    if goal is None:
        new = way_to(s2, a, {"star": cfg.get("star") or json.load(open(REPO / cfg["goal"]))["answer"]["star"], "held": list(cfg.get("held", []))})
    for actor, i, e in rises:
        fs = None if new is not None or shown >= a.rises else frames(archive(actor), int(e["body"]), [(int(e["at"]) // STEP + j) * STEP for j in (-2, -1, 0, 1)])
        if fs is None and new is None and shown < a.rises:
            continue
        seen[actor.name] = max(seen.get(actor.name, 0), i + 1)
        if fs is None:
            continue
        shown += 1
        ans = s2.ask(what_next(cfg["context"], goal), [sheet([fs])], schema=NEXT, key=f"star{len(goal.get('held', []))}", effort=a.know, scale=1, timeout=900).result()
        with open(store / "rounds.jsonl", "a") as fh:
            fh.write(json.dumps({"time": time.strftime("%F %T"), "star_counter_rose": actor.name, "body": int(e["body"]), "at": int(e["at"]), "teacher": ans}) + "\n")
        if ans and ans["taken"].strip().lower() != "none" and ans["star"].strip() and ans["star"].strip() != goal["star"]:
            new = way_to(s2, a, {"star": ans["star"].strip(), "held": goal.get("held", []) + [ans["taken"].strip()], "course": ans["course"], "why": ans["why"]})
    seen_at.parent.mkdir(parents=True, exist_ok=True)
    seen_at.write_text(json.dumps(seen))
    row = {"time": time.strftime("%F %T"), "goal": None if new is None else new["star"], "tokens": int(s2.tokens), "weekly_meter_percent": s2.meter()}
    s2.close()
    with open(store / "rounds.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    if new is None:
        raise SystemExit("no new goal")
    if goal is not None:
        (store / f"goal-{time.strftime('%m%d%H%M%S')}.json").write_text(json.dumps(goal, indent=1))
        for ok in (run / "pool" / "front").glob("*.ok"):
            ok.rename(ok.with_suffix(".ok-" + str(len(goal.get("held", [])))))
    (store / "goal.tmp").write_text(json.dumps(new, indent=1))
    os.replace(store / "goal.tmp", aim)
    print(json.dumps(row | {"places": [p["name"] for p in new["know"]["places"]]}))


def loop(a):
    run = Path(a.run)
    stop, t0 = run / "teach" / "STOP", time.time()
    stop.parent.mkdir(exist_ok=True)
    stop.unlink(missing_ok=True)
    while not stop.exists() and time.time() - t0 < a.minutes * 60:
        until = time.time() + a.round * 60
        while time.time() < until and not stop.exists():
            time.sleep(5)
        if stop.exists():
            break
        for step in (progress, confirm, snap, ask):
            try:
                step(a)
            except (SystemExit, RuntimeError) as why:
                print(json.dumps({"skipped": step.__name__, "why": str(why)}), flush=True)


def seed(a):
    store, src = Path(a.store), Path(a.source)
    store.mkdir(parents=True, exist_ok=True)
    if not (store / "goal.json").exists():
        goal = json.load(open(src / "goal.json"))
        (store / "goal.json").write_text(json.dumps({"star": goal["star"], "held": goal.get("held", []), "know": goal["know"]}, indent=1))
    made = 0
    for f in sorted(src.glob("*.npz")):
        with np.load(f) as z:
            if "at" not in z.files or "goal" not in z.files:
                continue
            end = len(z["lit"]) - 2
            if not z["lit"][end - KEEP + 1:end + 1].all():
                continue
            np.savez(store / f"seed-{f.stem}.npz", tok=z["tok"][end - KEEP + 1:end + 1], at=np.int16(z["at"]), goal=str(z["goal"]), place=str(z["does"]), run=str(src), actor="", body=-1, t=-1, kind="seed")
            made += 1
    print(json.dumps({"seeded": made}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="The teacher places frames of the agent's own play on its ladder of places to the goal (the places from where a life begins to the star, in order, written "
                                             "once by the teacher from what it knows of the game). snap picks moments from a run's tapes without telemetry (evenly, where the network's own place reading is least sure, and "
                                             "where it reads furthest) and keeps each one's frame tokens and its last 6 s at 320 px; ask shows them to the teacher twelve to a call and files each frame it placed in the "
                                             "store, which every run's learner fits the place reading on; seed files the placed stretches of an older teacher store")
    ap.add_argument("what", choices=("snap", "ask", "seed", "fit", "confirm", "loop", "stages", "shift", "progress"))
    ap.add_argument("--run", default="")
    ap.add_argument("--net", default="", help="snap: the network whose place reading picks moments (default: the run's published one)")
    ap.add_argument("--ckpt", default="", help="fit: the network whose place reading is fitted on the store")
    ap.add_argument("--out", default="", help="fit: where the fitted network is written")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--store", default=str(REPO / "runs/core/one/places"))
    ap.add_argument("--source", default=str(REPO / "runs/core/one/coached"))
    ap.add_argument("--game", default="sm64")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--round", type=float, default=20.0, help="loop: minutes between rounds (each round confirms new frontier clips, then snaps and asks --n moments)")
    ap.add_argument("--minutes", type=float, default=60.0, help="loop: minutes to run")
    ap.add_argument("--model", default="gpt-6.2-astra")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--know", default="medium", help="stages, progress: effort of the calls in which the teacher writes the way to a goal and names the choice screens on it")
    ap.add_argument("--rises", type=int, default=3, help="progress: star-counter rises shown to the teacher in a round (the first it confirms as a star taken sets the next goal)")
    ap.add_argument("--max-weekly", type=int, default=96)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--every", type=int, default=20, help="ticks between candidate moments of a body (a multiple of the archive's 20)")
    ap.add_argument("--far", type=int, default=0, help="moments drawn where the network's own place reading is furthest along")
    ap.add_argument("--unsure", type=int, default=0, help="moments drawn where the network's own place reading is least sure (ground unlike any the teacher placed)")
    ap.add_argument("--mass", type=int, default=200, help="the top is the furthest place on the ladder the actors' own tracker holds on at least this many candidate moments; a third of the moments are drawn there")
    ap.add_argument("--edge", type=float, default=0.9, help="the front is a body's moments 2 to 20 s after a paid step on the ladder at or above this quantile of where the fleet's paid steps land")
    ap.add_argument("--windows", type=int, default=480, help="tape windows the network's own disagreement is read on to pick moments where its model is least sure")
    ap.add_argument("--screen", type=int, default=0, help="moments drawn on a screen just shown: lit after a dark run in the last --after ticks (menus, choice screens, the first look at a new scene); "
                                                             "only the shown frame's tokens are filed, since such a screen changes within a second")
    ap.add_argument("--after", type=int, default=20, help="ticks after a dark run in which a lit moment counts as a screen just shown")
    ap.add_argument("--closes", type=int, default=0, help="a screen just shown must also go dark again within this many ticks (a screen between two fades: menus, choice and title screens; 0: any)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"snap": snap, "ask": ask, "seed": seed, "fit": fit, "confirm": confirm, "loop": loop, "stages": stages, "shift": shift, "progress": progress}[a.what](a)
