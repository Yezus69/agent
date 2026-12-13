import argparse
import hashlib
import importlib
import importlib.util
import io
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from couch import adapter
from couch.adapter.base import CELLS, stick_dir
from couch.configs import load as load_cfg

R1068 = f"{ROOT}/runs/lab/G0-gate/20261201/r1068_export/r1068_arm.py:R1068Arm"
STILL = 12
OUTER = (0, 2, 4, 10, 14, 20, 22, 24)
RING = np.array([stick_dir(c)[2] for c in range(CELLS)])
UNIT = np.array([stick_dir(c)[:2] for c in range(CELLS)])
HOUR = 36000.0
Z80 = 2 * (1.959964 + 0.841621) ** 2

# Evaluation-only reading of each game's telemetry. warmup: still ticks after the adapter hands over (R1068);
# cell / blk / revisit: R1068's cell size and 5-tick blocked displacement, R1069's revisit radius.
SM64_FIRST_PERSON, SM64_FALL_DAMAGE = 0x0C000227, 1150.0
EVAL = {"sm64": dict(warmup=15, plane=("x", "z"), up="y", cell=250.0, blk=25.0, revisit=250.0),
        "doom": dict(warmup=35, plane=("x", "y"), up="z", cell=128.0, blk=20.0, revisit=130.0)}


class Random:
    def __init__(self, ckpt=None, buttons=(), allowed=None, device=None, seed=0):
        self.nb, self.rng = len(buttons), np.random.default_rng(seed + 555)

    def reset(self, n):
        self.n = n

    def act(self, frames, first):
        pad = np.zeros((self.n, 1 + self.nb), np.uint8)
        pad[:, 0] = self.rng.integers(0, 25, size=self.n)
        return pad


class HeldRandom:
    def __init__(self, ckpt=None, buttons=(), allowed=None, device=None, seed=0):
        self.nb, self.rng = len(buttons), np.random.default_rng(seed + 555)
        self.press = [list(buttons).index(b) for b in ("A", "C_LEFT", "C_RIGHT")]

    def reset(self, n):
        self.n, self.left = n, np.zeros(n, np.int64)
        self.pad = np.zeros((n, 1 + self.nb), np.uint8)
        self.pad[:, 0] = STILL

    def act(self, frames, first):
        for i in range(self.n):
            if self.left[i] <= 0 or first[i]:
                self.pad[i] = 0
                self.pad[i, 0] = int(self.rng.choice(OUTER))
                if self.rng.random() < 0.25:
                    self.pad[i, 1 + int(self.rng.choice(self.press))] = 1
                self.left[i] = int(self.rng.integers(12, 26))
            self.left[i] -= 1
        return self.pad.copy()


def load_arm(spec, ckpt, buttons, allowed, device, seed):
    builtin = {"random": Random, "held_random": HeldRandom}
    if spec in builtin:
        cls, src = builtin[spec], __file__
    else:
        mod, name = (R1068 if spec == "r1068" else spec).rsplit(":", 1)
        if mod.endswith(".py"):
            s = importlib.util.spec_from_file_location(Path(mod).stem, mod)
            m = importlib.util.module_from_spec(s)
            s.loader.exec_module(m)
        else:
            m = importlib.import_module(mod)
        cls, src = getattr(m, name), m.__file__
    return cls(ckpt=ckpt, buttons=tuple(buttons), allowed=allowed, device=device, seed=seed), src


def make_fleet(game, n, sims, seed, rt, gpus, prefix):
    buttons = adapter.game(game).BUTTONS
    if game == "sm64":
        if rt:
            from couch.adapter.sm64_rt import RtFleet
            return RtFleet(n, sims, seed, gpus=gpus, buttons=buttons, prefix=prefix)
        from couch.adapter.fleet import make
        return make(n, sims, seed, shards=min(8, n), buttons=buttons, prefix=prefix, gpus=gpus)
    from couch.adapter import doom_senses
    return (doom_senses.DoomRtFleet if rt else doom_senses.DoomPlayFleet)(n, sims, seed, shards=min(8, n))


def allowed_buttons(game, buttons, mask, deny):
    keep = set(load_cfg(game)["action_buttons"]) if mask == "yaml" else set(buttons)
    return np.array([b in keep - set(deny) for b in buttons], bool)


def schedule(ticks, ks, t_max, lead=0):
    trials, t, j = [], lead, 0
    while t + ks[j % len(ks)] + t_max <= ticks:
        k = ks[j % len(ks)]
        trials.append((t, k, t + k, t + k + t_max))
        t, j = t + k + t_max, j + 1
    return trials


def run(a):
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty; every run gets a fresh folder")
    out.mkdir(parents=True, exist_ok=True)
    for m in a.block:
        sys.modules[m] = None
    game, n, T = a.game, a.bodies, a.ticks
    buttons = tuple(adapter.game(game).BUTTONS)
    nb = len(buttons)
    deny = dict(d.split("=") for d in a.deny)
    keep = allowed_buttons(game, buttons, a.mask, deny.get(a.arm, "").split(","))
    keep_driver = allowed_buttons(game, buttons, a.mask, deny.get("held_random", "").split(","))
    replay = None
    if getattr(a, "shifted_replay", None):
        from scripts.feedback import Shifted
        source = Path(a.shifted_replay)
        original = json.loads((source / "meta.json").read_text())
        active_hash = hashlib.sha256(Path(a.ckpt).read_bytes()).hexdigest() if a.ckpt else None
        if original.get("shifted_replay") or original["ckpt_sha256"] != active_hash:
            sys.exit("use the original closed-loop run and its checkpoint")
        for key in ("game", "mode", "seed", "ticks", "bodies", "prefix", "start_walk", "arm", "arm_seed"):
            if original[key] != getattr(a, key):
                sys.exit(f"replay mismatch for {key}")
        allowed = [b for b, k in zip(buttons, keep, strict=True) if k]
        if a.homing or original["homing"] or original["buttons"] != list(buttons) or original["allowed"] != allowed:
            sys.exit("shifted replay requires ordinary play with matching controllers")
        replay = Shifted(source / "tape.npz", buttons)
        replay.reset(n)
        if replay.pads.shape[0] != T:
            sys.exit("recorded pad sequence does not match the run length")
    arm, src = load_arm(a.arm, a.ckpt, buttons, keep, a.device, a.arm_seed)
    arm.reset(n)
    hooks = [h for h in ("set_goal", "observe", "warm") if hasattr(arm, h)]
    watch = "observe" in hooks
    open_first = {"always": True, "never": False}.get(a.opening_first, "set_goal" not in hooks)
    trials = schedule(T, [int(k) for k in a.homing.split(":")[0].split(",")], int(a.homing.split(":")[1]), a.lead_in) if a.homing else []
    phase, trial = np.full(T, -1, np.int8), np.full(T, -1, np.int16)
    for j, (t0, k, tb, te) in enumerate(trials):
        phase[t0:tb], phase[tb:te], trial[t0:te] = 0, 1, j
    driver = HeldRandom(buttons=buttons, seed=a.arm_seed + 1) if trials else None
    if driver:
        driver.reset(n)
    show = np.arange(n) if a.frame_bodies < 0 else np.unique(np.linspace(0, n - 1, min(a.frame_bodies, n)).round().astype(int))
    prefix = None if a.prefix == "none" else tuple(int(x) for x in a.prefix.split(","))
    t_boot = time.perf_counter()
    env = make_fleet(game, n, out / "sims", a.seed, a.mode == "rt", tuple(int(g) for g in a.gpus.split(",")), prefix)
    still = np.zeros((n, 1 + nb), np.uint8)
    still[:, 0] = STILL
    chunks, where = [], []
    try:
        frames = env.initial_frames().copy()
        if a.start_walk:
            lo, hi = (int(x) for x in a.start_walk.split(","))
            rng = np.random.default_rng([a.seed, 7])
            k = rng.integers(lo, hi + 1, n)
            for j in range(hi):
                walk = still.copy()
                walk[:, 0] = np.where(j < k, rng.integers(0, 25, n), STILL)
                frames = env.step(walk).copy()
        for _ in range(EVAL[game]["warmup"]):
            if "warm" in hooks:
                arm.warm(frames)
            frames = env.step(still).copy()
        boot_s = time.perf_counter() - t_boot
        tel = np.zeros((T, n), env.telem().dtype)
        pads, firsts = np.zeros((T, n, 1 + nb), np.uint8), np.zeros((T, n), bool)
        lat, late, wall = np.full((T, n), np.nan, np.float32), np.zeros((T, n), bool), np.zeros(T)
        intended, sent = np.zeros((T, n, 1 + nb), np.uint8), still.copy()
        goal = None
        t_loop = time.perf_counter()
        for t in range(T):
            first = env.dones() | (t == 0)
            tel[t] = env.telem()
            if phase[t] == 0:
                t0 = trials[trial[t]][0]
                if t == t0:
                    goal = frames.copy()
                pad = driver.act(frames, first | (t == t0)) * np.r_[True, keep_driver]
            else:
                opening = phase[t] == 1 and t == trials[trial[t]][2]
                if opening and hasattr(arm, "set_goal"):
                    arm.set_goal(np.roll(goal, a.goal_shift, 0), np.ones(n, bool))
                pad = arm.act(frames, first | (opening & open_first)) * np.r_[True, keep]
                if replay is not None:
                    pad = replay.act(frames, first)
            pad = pad.astype(np.uint8)
            env.send(pad)
            wall[t] = time.perf_counter()
            if a.mode == "rt":
                lat[t], late[t] = env.latency_ms(), env.late_actions()
            # both real-time fleets drop a late decision and resend the previous pad: the tape keeps what was executed
            sent = np.where(late[t][:, None], sent, pad)
            pads[t], intended[t], firsts[t] = sent, pad, first
            if watch:
                if phase[t] == 0:
                    arm.act(frames, first)
                arm.observe(sent.copy())
            for b in show:
                buf = io.BytesIO()
                Image.fromarray(frames[b]).save(buf, "JPEG", quality=85)
                chunks.append(buf.getvalue())
                where.append((b, t))
            frames = env.recv().copy()
        loop_s = time.perf_counter() - t_loop
        stats = env.deadline_stats() if a.mode == "rt" else None
    finally:
        env.close()
        if hasattr(arm, "close"):
            arm.close()
    np.savez_compressed(out / "tape.npz", tel=tel, pad=pads, intended=intended, first=firsts, lat=lat, late=late, wall=wall, phase=phase, trial=trial)
    np.savez(out / "frames.npz", jpg=np.frombuffer(b"".join(chunks), np.uint8), off=np.cumsum([0] + [len(c) for c in chunks]),
             body=np.array([w[0] for w in where], np.int16), tick=np.array([w[1] for w in where], np.int32))
    ms = lat[np.isfinite(lat)]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "couch", "scripts"], cwd=ROOT, capture_output=True, text=True).stdout.split("\n")
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    meta = dict(vars(a), argv=sys.argv, commit=commit, dirty=[d for d in dirty if d], gate_sha256=sha(__file__), arm_source=src, arm_source_sha256=sha(src),
                ckpt_sha256=sha(a.ckpt) if a.ckpt else None, buttons=buttons, allowed=[b for b, k in zip(buttons, keep) if k],
                driver_allowed=[b for b, k in zip(buttons, keep_driver) if k] if trials else None, arm_class=f"{type(arm).__module__}.{type(arm).__name__}",
                warmup=EVAL[game]["warmup"], frame_bodies_list=show.tolist(), trials=trials, boot_s=round(boot_s, 1), loop_s=round(loop_s, 1),
                hooks=hooks, first_at_openings=bool(open_first) if trials else None,
                restarts=int(firsts[1:].sum()), couch_modules=sorted(m for m, v in sys.modules.items() if m.startswith("couch") and v is not None),
                rt=stats, frame_to_pad_ms={q: round(float(np.percentile(ms, p)), 2) for q, p in (("p50", 50), ("p95", 95), ("p99", 99))} if len(ms) else None)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    sheet(out)
    paths(out)
    print(json.dumps({k: meta[k] for k in ("out", "arm", "game", "boot_s", "loop_s", "restarts", "frame_to_pad_ms", "rt")}), flush=True)


def load(d):
    d = Path(d)
    with np.load(d / "tape.npz") as z:
        tape = {k: z[k] for k in z.files}
    return json.loads((d / "meta.json").read_text()), tape


def frames_of(d):
    with np.load(Path(d) / "frames.npz") as z:
        jpg, off, body, tick = z["jpg"], z["off"], z["body"], z["tick"]
    return {(int(b), int(t)): (jpg, off, i) for i, (b, t) in enumerate(zip(body, tick))}


def decode(ref):
    jpg, off, i = ref
    return np.asarray(Image.open(io.BytesIO(jpg[off[i]:off[i + 1]].tobytes())).convert("RGB"))


def sheet(d, cols=12, out=None, bodies=None, lo=0, hi=None):
    meta, tape = load(d)
    fr = frames_of(d)
    bodies = meta["frame_bodies_list"] if bodies is None else bodies
    hi = len(tape["pad"]) - 1 if hi is None else hi
    ticks = np.unique(np.linspace(lo, hi, cols).round().astype(int))
    W, H, top = 200, 150, 14
    img = Image.new("RGB", (len(ticks) * W, len(bodies) * (H + top)), (16, 16, 16))
    dr = ImageDraw.Draw(img)
    names = meta["buttons"]
    tel = tape["tel"]
    for r, b in enumerate(bodies):
        for c, t in enumerate(ticks):
            if (b, t) not in fr:
                continue
            x0, y0 = c * W, r * (H + top)
            img.paste(Image.fromarray(decode(fr[(b, t)])).resize((W, H)), (x0, y0 + top))
            pad = tape["pad"][t, b]
            ux, uy = UNIT[pad[0]]
            L = 28 * RING[pad[0]] / 2
            cx, cy = x0 + W // 2, y0 + top + H // 2
            dr.line([(cx, cy), (cx + L * ux, cy - L * uy)], fill=(255, 40, 40), width=3)
            dr.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], outline=(255, 40, 40))
            held = " ".join(names[j] for j in range(len(names)) if pad[1 + j])
            dr.text((x0 + 3, y0 + top + H - 12), held, fill=(255, 255, 0))
            extra = f" L{tel['level'][t, b]}" if "level" in tel.dtype.names else (" dead" if tel["dead"][t, b] else "")
            ph = {0: " A", 1: " B"}.get(int(tape["phase"][t]), "")
            dr.text((x0 + 2, y0 + 1), f"b{b} t{t} {t / 10:.0f}s{extra}{ph}", fill=(230, 230, 230))
    img.save(out or Path(d) / "sheet.jpg", quality=90)


def paths(d, out=None, size=900):
    meta, tape = load(d)
    st = state(meta["game"], tape["tel"])
    pos, valid = st["pos"].astype(np.float64), st["valid"]
    pts = pos[valid]
    if not len(pts):
        return
    lo, hi = pts.min(0), pts.max(0)
    s = (size - 40) / max(1.0, float((hi - lo).max()))
    img = Image.new("RGB", (size, size), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    rng = np.random.default_rng(0)
    for b in range(pos.shape[1]):
        col = tuple(int(v) for v in rng.integers(0, 200, 3))
        p = [(20 + (q[0] - lo[0]) * s, size - 20 - (q[1] - lo[1]) * s) for q in pos[valid[:, b], b]]
        if len(p) > 1:
            dr.line(p, fill=col, width=1)
        if p:
            dr.ellipse([p[0][0] - 3, p[0][1] - 3, p[0][0] + 3, p[0][1] + 3], fill=col)
    dr.text((5, 5), f"{meta['game']} {meta['arm']} {meta.get('label', '')}: top-down {EVAL[meta['game']]['plane']}, dot = start, {s:.3f} px/unit", fill=(0, 0, 0))
    img.save(out or Path(d) / "paths.png")


def state(game, tel):
    e = EVAL[game]
    pos = np.stack([tel[k] for k in e["plane"]], -1).astype(np.float32)
    up = tel[e["up"]].astype(np.float64)
    if game == "sm64":
        act = tel["action"].astype(np.int64)
        grp = act & 0x1C0
        parts = dict(no_mario=act == 0, cutscene=grp == 0x100, first_person=act == SM64_FIRST_PERSON, dead=(tel["flags"] & 2) != 0,
                     paused=((tel["flags"] & 1) != 0) if "timer" in tel.dtype.names else np.zeros(tel.shape, bool))
        valid = tel["level"] > 0
        same = np.r_[np.ones((1, tel.shape[1]), bool), tel["level"][1:] == tel["level"][:-1]]
        slow = (act != 0) & (grp == 0xC0)
    else:
        parts = dict(dead=tel["dead"] != 0)
        valid = tel["dead"] == 0
        same = np.r_[np.ones((1, tel.shape[1]), bool), (tel["life"][1:] == tel["life"][:-1]) & (tel["match"][1:] == tel["match"][:-1])]
        slow = np.zeros(tel.shape, bool)
    return dict(pos=pos, up=up, valid=valid, ctrl=~np.any(list(parts.values()), 0), parts=parts, same=same, swim=slow)


def window_all(v, w):
    c = np.r_[np.zeros((1, v.shape[1]), np.int64), np.cumsum(v, 0)]
    return (c[w:] - c[:-w]) == w


def blocked(pad, pos, ok, thr):
    T = len(pad)
    d5 = np.linalg.norm(pos[5:] - pos[:-5], axis=-1)
    push = (RING[pad[:T - 5, :, 0]] >= 1) & window_all(ok, 6)
    return push, push & (d5 < thr)


def longest(x):
    best = cur = 0
    for v in x:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def inc(x, same):
    d = np.diff(x.astype(np.int64), axis=0)
    return np.where(same[1:], d, 0)


def revisits(pos, valid, cell, gap=50):
    out = np.zeros(pos.shape[1], np.int64)
    for b in range(pos.shape[1]):
        last, cur = {}, None
        for t in np.flatnonzero(valid[:, b]):
            c = (math.floor(pos[t, b, 0] / cell), math.floor(pos[t, b, 1] / cell))
            if c != cur:
                if cur is not None:
                    last[cur] = t
                out[b] += c in last and t - last[c] >= gap
                cur = c
    return out


def repeat_blocks(pad, pos, valid, blk, r, dmg=None):
    T, n = valid.shape
    on = np.zeros(n, np.int64)
    tries, repeats = np.zeros(n, np.int64), np.zeros(n, np.int64)
    blk = np.r_[blk, np.zeros((5, n), bool)]
    for i in range(n):
        hz, last = [], -50
        for t in range(15, T - 45):
            if not valid[t, i]:
                continue
            h = blk[t, i] and t - last >= 20
            if dmg is not None and dmg[t, i] > dmg[t - 1, i] and t - last >= 20:
                h = True
            if h and pad[t, i, 0] != STILL:
                hz.append((t, pos[t, i]))
                last = t
        on[i] = len(hz)
        for t1, p1 in hz:
            left = False
            for t2 in range(t1 + 10, T - 6):
                if not valid[t2, i]:
                    left = True
                    continue
                dist = float(np.linalg.norm(pos[t2, i] - p1))
                left |= dist > r * 1.25
                if left and t2 >= t1 + 35 and dist < r:
                    if pad[t2, i, 0] != STILL:
                        tries[i] += 1
                        repeats[i] += bool(blk[t2:t2 + 6, i].any())
                    break
    return on, tries, repeats


def per_body(meta, tape):
    game, tel, pad = meta["game"], tape["tel"], tape["pad"]
    e, st = EVAL[game], state(game, tape["tel"])
    T, n = st["valid"].shape
    pos, valid, ctrl = st["pos"], st["valid"], st["ctrl"]
    push, blk = blocked(pad, pos, valid, e["blk"])
    push_c, blk_c = blocked(pad, pos, valid & ctrl, e["blk"])
    push_l, blk_l = blocked(pad, pos, valid & ctrl & ~st["swim"], e["blk"])
    kept = valid.sum(0) >= 50
    cells = np.array([len(set((math.floor(p[0] / e["cell"]), math.floor(p[1] / e["cell"])) for p in pos[valid[:, b], b])) for b in range(n)])
    step = [np.linalg.norm(np.diff(pos[valid[:, b], b], axis=0), axis=1) for b in range(n)]
    hours = np.full(n, T / HOUR)
    m = dict(kept=kept, hours=hours,
             blocked_frac=blk.sum(0) / np.maximum(1, push.sum(0)), max_stuck=np.array([longest(blk[:, b]) for b in range(n)]),
             unique_cells=cells, path=np.array([float(s[s < 250.0].sum()) for s in step]),
             blocked_frac_ctrl=blk_c.sum(0) / np.maximum(1, push_c.sum(0)), push_ticks=push.sum(0), push_ticks_ctrl=push_c.sum(0),
             blocked_frac_land=blk_l.sum(0) / np.maximum(1, push_l.sum(0)),
             valid_share=valid.mean(0), no_control_share=(~ctrl).mean(0), **{f"{k}_share": v.mean(0) for k, v in st["parts"].items()},
             no_control_at_t0=~ctrl[0])
    m["revisits"] = revisits(pos, valid, e["cell"])
    m["blk_bouts"] = np.array([len(np.flatnonzero(np.diff(np.r_[0, blk[:, b].astype(np.int8)]) == 1)) for b in range(n)])
    dmg = tel["damage_taken"] if "damage_taken" in tel.dtype.names else None
    m["try1_onsets"], m["try2_revisits"], m["repeat_blocks"] = repeat_blocks(pad, pos, valid, blk, e["revisit"], dmg)
    m["try1_onsets_land"], m["try2_revisits_land"], m["repeat_blocks_land"] = repeat_blocks(pad, pos, valid, blk_l, e["revisit"], dmg)
    m |= sm64_events(tel, st) if game == "sm64" else doom_events(tel, st)
    return m


def sm64_events(tel, st):
    act = tel["action"].astype(np.int64)
    mario, grp, y, n = act != 0, act & 0x1C0, st["up"], act.shape[1]
    sub = mario & (grp == 0xC0)
    air = mario & (grp == 0x80)
    falls = np.zeros(n, np.int64)
    for b in range(n):
        m = np.r_[False, air[:, b], False].astype(np.int8)
        for s, e in zip(np.flatnonzero(np.diff(m) == 1), np.flatnonzero(np.diff(m) == -1)):
            if e < len(y) and mario[e, b] and not sub[e, b] and y[max(0, s - 1):e, b].max() - y[e, b] > SM64_FALL_DAMAGE:
                falls[b] += 1
    wedges = tel["health"].astype(np.int64) >> 8
    both = mario[1:] & mario[:-1] & st["same"][1:]
    loss = both & (wedges[1:] < wedges[:-1])
    lv = tel["level"].astype(np.int64)
    change = lv[1:] != lv[:-1]
    dead = st["parts"]["dead"]
    return dict(water_entries=(sub[1:] & ~sub[:-1] & mario[:-1]).sum(0), water_share=sub.mean(0), hard_falls=falls,
                health_loss=loss.sum(0), health_loss_dry=(loss & ~sub[1:] & ~sub[:-1]).sum(0), wedges_lost=np.where(loss, wedges[:-1] - wedges[1:], 0).sum(0),
                deaths=(dead[1:] & ~dead[:-1]).sum(0), level_changes=change.sum(0), castle_entries=(change & (lv[1:] == 6)).sum(0),
                stars=np.maximum(0, np.diff(tel["stars"].astype(np.int64), axis=0)).sum(0))


def doom_events(tel, st):
    same = st["same"]
    alive = tel["dead"] == 0
    life = same[1:] & alive[1:] & alive[:-1]
    hp, ar, wp, am = (tel[k].astype(np.int64) for k in ("health", "armor", "weapon", "ammo"))
    picked = life & ((hp[1:] > hp[:-1]) | (ar[1:] > ar[:-1]) | ((wp[1:] == wp[:-1]) & (am[1:] > am[:-1])))
    match = np.r_[np.ones((1, tel.shape[1]), bool), tel["match"][1:] == tel["match"][:-1]]
    frag = inc(tel["frags"], match)
    dmg = np.maximum(0, inc(tel["damage_taken"], match))
    return dict(damage_events=(dmg > 0).sum(0), damage_amount=dmg.sum(0), deaths=np.maximum(0, inc(tel["deaths"], match)).sum(0), pickups=picked.sum(0),
                hits=np.maximum(0, inc(tel["hits"], match)).sum(0), hits_taken=np.maximum(0, inc(tel["hits_taken"], match)).sum(0),
                frags=np.maximum(0, frag).sum(0), suicides=np.maximum(0, -frag).sum(0), kills=np.maximum(0, inc(tel["kills"], match)).sum(0))


def homing(meta, tape, radii=(0.5, 1.0, 2.0), ts=(30, 60, 100), away=1.0):
    game, trials = meta["game"], meta["trials"]
    st = state(game, tape["tel"])
    pos, n = st["pos"].astype(np.float64), st["pos"].shape[1]
    cell = EVAL[game]["cell"]
    rows = {}
    for t0, k, tb, te in trials:
        ok = st["valid"][t0:te].all(0) & st["same"][t0 + 1:te].all(0) & ~st["parts"]["dead"][t0:te].any(0)
        d = np.linalg.norm(pos[tb:te] - pos[t0], axis=-1)
        for rr in radii:
            for tt in ts:
                key = f"K{k}_r{rr * cell:g}_T{tt}"
                q = rows.setdefault(key, dict(ok=np.zeros(n, np.int64), displaced=np.zeros(n, np.int64), success=np.zeros(n, np.int64)))
                disp = ok & (d[0] > away * rr * cell)
                q["ok"] += ok
                q["displaced"] += disp
                q["success"] += disp & (d[:tt] <= rr * cell).any(0)
    return rows


HEAD_STRATA = (("lt45", 0, 45), ("45to90", 45, 90), ("ge90", 90, 181))
DISP_STRATA = (("1to2cells", 1, 2), ("2to4cells", 2, 4), ("ge4cells", 4, 1e9))


def view_yaw(game, tel):
    # SM64 real-time tapes carry no camera position: there the stick's reference yaw (c->yaw) + 180 stands in for the rendered view
    if game == "sm64":
        if "cam" not in tel.dtype.names:
            return tel["cam_yaw"].astype(np.float64) * 360 / 65536 + 180.0, "c->yaw + 180 (no camera position in this tape)"
        v = tel["focus"].astype(np.float64) - tel["cam"].astype(np.float64)
        return np.degrees(np.arctan2(v[..., 0], v[..., 2])), "rendered camera (focus - position)"
    return tel["angle"].astype(np.float64), "player angle"


def homing_trials(meta, tape, r=0.5, tt=100, away=2.0):
    # per trial and body (evaluation only): the K40-style success at radius r cells within tt ticks of the opening, displaced beyond away*r;
    # dpsi = net change of the VIEW heading from the marked moment to the opening (SM64 rendered camera, Doom angle); goal_offset_cells =
    # distance from the body's own start to the start of the body whose goal frame it was given (0 for the true goal)
    game = meta["game"]
    st = state(game, tape["tel"])
    pos, n, cell = st["pos"].astype(np.float64), st["pos"].shape[1], EVAL[game]["cell"]
    yaw, src = view_yaw(game, tape["tel"])
    out = []
    for j, (t0, k, tb, te) in enumerate(meta["trials"]):
        ok = st["valid"][t0:te].all(0) & st["same"][t0 + 1:te].all(0) & ~st["parts"]["dead"][t0:te].any(0)
        d = np.linalg.norm(pos[tb:te] - pos[t0], axis=-1)
        disp = ok & (d[0] > away * r * cell)
        out.append(dict(trial=np.full(n, j), body=np.arange(n), displaced=disp, success=disp & (d[:tt] <= r * cell).any(0), d0_cells=d[0] / cell,
                        dpsi=np.abs((yaw[tb] - yaw[t0] + 180) % 360 - 180),
                        goal_offset_cells=np.linalg.norm(pos[t0] - np.roll(pos[t0], meta.get("goal_shift", 0), 0), axis=-1) / cell))
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]} | {"view_heading": src}


def strata_masks(h):
    m = {"all": np.ones(len(h["trial"]), bool)}
    m |= {f"head_{nm}": (h["dpsi"] >= lo) & (h["dpsi"] < hi) for nm, lo, hi in HEAD_STRATA}
    m |= {f"disp_{nm}": (h["d0_cells"] >= lo) & (h["d0_cells"] < hi) for nm, lo, hi in DISP_STRATA}
    return m


def body_sums(h, m, n):
    return (np.bincount(h["body"][m], weights=h["success"][m].astype(float), minlength=n),
            np.bincount(h["body"][m], weights=h["displaced"][m].astype(float), minlength=n))


def homing_strata(h, n, rng):
    out = {}
    for k, m in strata_masks(h).items():
        s, d = body_sums(h, m, n)
        out[k] = dict(success=int(s.sum()), displaced=int(d.sum()), rate=round(float(s.sum() / max(1, d.sum())), 4), ci95=boot(s, rng, den=d))
    return out


def pair(a):
    (mt, tt), (ms, ts) = load(a.true), load(a.shifted)
    same = ("game", "arm", "ckpt_sha256", "arm_source_sha256", "gate_sha256", "seed", "arm_seed", "bodies", "ticks", "homing", "lead_in", "opening_first",
            "prefix", "start_walk", "mask", "deny", "mode", "trials", "block")
    diff = {k: (mt.get(k), ms.get(k)) for k in same if mt.get(k) != ms.get(k)}
    if diff or mt.get("goal_shift", 0) != 0 or ms.get("goal_shift", 0) == 0 or not mt["trials"]:
        sys.exit(f"not a seed-paired true-goal / shifted-goal couple: differing {diff}; goal_shift {mt.get('goal_shift')} / {ms.get('goal_shift')}")
    n = mt["bodies"]
    ht, hs = homing_trials(mt, tt), homing_trials(ms, ts)
    near = hs["goal_offset_cells"] <= 0.5
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n, (2000, n))
    out = dict(true=str(a.true), shifted=str(a.shifted), goal_shift=ms["goal_shift"], r_cells=0.5, T=100, away_r=2.0, view_heading=ht["view_heading"],
               shifted_displaced_trials_with_goal_start_within_r=int((near & hs["displaced"]).sum()), strata={})
    mt_, ms_ = strata_masks(ht), strata_masks(hs)
    for k in mt_:
        row = {}
        for v, excl in (("all", np.zeros(len(near), bool)), ("excluding_shifted_goal_within_r", near)):
            st_, dt_ = body_sums(ht, mt_[k], n)
            ss_, ds_ = body_sums(hs, ms_[k] & ~excl, n)
            dif = st_[idx].sum(1) / np.maximum(dt_[idx].sum(1), 1e-12) - ss_[idx].sum(1) / np.maximum(ds_[idx].sum(1), 1e-12)
            rt_, rs_ = st_.sum() / max(1, dt_.sum()), ss_.sum() / max(1, ds_.sum())
            row[v] = dict(true=[int(st_.sum()), int(dt_.sum()), round(float(rt_), 4)], shifted=[int(ss_.sum()), int(ds_.sum()), round(float(rs_), 4)],
                          true_minus_shifted=round(float(rt_ - rs_), 4), ci95=[round(float(x), 4) for x in np.percentile(dif, [2.5, 97.5])],
                          one_sided_lower95=round(float(np.percentile(dif, 5)), 4))
        out["strata"][k] = row
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v["all"] for k, v in out["strata"].items()}), flush=True)


def boot(x, rng, B=2000, den=None):
    idx = rng.integers(0, len(x), (B, len(x)))
    s = x[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-12) if den is not None else x[idx].mean(1)
    return [round(float(v), 5) for v in np.percentile(s, [2.5, 97.5])]


def summarize(x, rng, den=None):
    x = np.asarray(x, np.float64)
    mean = float(x.sum() / max(den.sum(), 1e-12)) if den is not None else float(x.mean())
    sd = float(x.std(ddof=1)) if den is None else float((x[den > 0] / den[den > 0]).std(ddof=1)) if (den > 0).sum() > 1 else float("nan")
    need = math.ceil(Z80 * (sd / (0.3 * mean)) ** 2) if mean > 0 and np.isfinite(sd) else None
    return dict(mean=round(mean, 5), ci95=boot(x, rng, den=den), sd=round(sd, 5), bodies=len(x), n_needed_30pct=need)


RATES = ("revisits", "blk_bouts", "try1_onsets", "try2_revisits", "repeat_blocks", "try1_onsets_land", "try2_revisits_land", "repeat_blocks_land",
         "water_entries", "hard_falls", "health_loss", "health_loss_dry", "wedges_lost", "deaths", "level_changes", "castle_entries", "stars",
         "damage_events", "damage_amount", "pickups", "hits", "hits_taken", "frags", "suicides", "kills")
R1068_KEYS = ("blocked_frac", "max_stuck", "unique_cells", "path")


def report(a):
    rng = np.random.default_rng(0)
    groups = {}
    for d in a.runs:
        meta, tape = load(d)
        key = f"{meta['game']}/{meta['arm']}/{meta.get('label')}" + ("" if a.pool else f"/{Path(d).name}")
        if meta.get("shifted_replay"):
            key += "/shifted_replay"
        g = groups.setdefault(key, dict(runs=[], metas=[], m=[], hom=[], trl=[]))
        g["runs"].append(str(d))
        g["metas"].append(meta)
        g["m"].append(per_body(meta, tape))
        g["hom"].append(homing(meta, tape) if meta["trials"] else None)
        g["trl"].append(homing_trials(meta, tape) if meta["trials"] else None)
    out = {}
    for key, g in groups.items():
        meta, m = g["metas"][0], {k: np.concatenate([np.asarray(x[k]) for x in g["m"]]) for k in g["m"][0]}
        kept = m["kept"]
        row = dict(run=g["runs"][0] if len(g["runs"]) == 1 else g["runs"], game=meta["game"], arm=meta["arm"], label=meta.get("label"),
                   seed=[x["seed"] for x in g["metas"]] if len(g["runs"]) > 1 else meta["seed"], arm_seed=meta["arm_seed"], bodies=int(len(kept)),
                   ticks=meta["ticks"], body_hours=round(float(m["hours"].sum()), 4), allowed=meta["allowed"], mode=meta["mode"], kept_bodies=int(kept.sum()))
        row["r1068"] = dict(blocked_frac=round(float(m["blocked_frac"][kept].mean()), 4), mean_max_stuck_ticks=round(float(m["max_stuck"][kept].mean()), 1),
                            p90_max_stuck_ticks=round(float(np.percentile(m["max_stuck"][kept], 90)), 1), mean_unique_cells=round(float(m["unique_cells"][kept].mean()), 2),
                            mean_path_dist=round(float(m["path"][kept].mean()), 1))
        row["measures"] = {k: summarize(m[k][kept], rng) for k in R1068_KEYS + ("blocked_frac_ctrl", "blocked_frac_land")}
        row["measures"] |= {k: summarize(v, rng) for k, v in m.items() if k.endswith("_share") or k == "no_control_at_t0"}
        row["events_per_body_hour"] = {k: summarize(m[k], rng, den=m["hours"]) | dict(total=int(m[k].sum())) for k in RATES if k in m}
        for s in ("", "_land"):
            row["repeat_block_rate" + s] = summarize(m["repeat_blocks" + s], rng, den=m["try2_revisits" + s]) | dict(repeats=int(m["repeat_blocks" + s].sum()),
                                                                                                                 tries=int(m["try2_revisits" + s].sum()))
        if all(h is not None for h in g["hom"]):
            hom = {k: {q: np.concatenate([h[k][q] for h in g["hom"]]) for q in g["hom"][0][k]} for k in g["hom"][0]}
            row["homing"] = {k: dict(ok=int(v["ok"].sum()), displaced=int(v["displaced"].sum()), success=int(v["success"].sum()),
                                     rate=round(float(v["success"].sum() / max(1, v["displaced"].sum())), 4), ci95=boot(v["success"], rng, den=v["displaced"]))
                             for k, v in hom.items()}
            off = np.cumsum([0] + [x["bodies"] for x in g["metas"]])
            trl = {k: np.concatenate([h[k] + (off[i] if k == "body" else 0) for i, h in enumerate(g["trl"])]) for k in g["trl"][0] if k != "view_heading"}
            row["homing_strata_K_r0.5cell_T100_away2"] = homing_strata(trl, int(off[-1]), np.random.default_rng(1)) | {
                "view_heading": sorted({h["view_heading"] for h in g["trl"]})}
        row["per_body"] = {k: np.asarray(v).astype(float).round(5).tolist() for k, v in m.items()}
        out[key] = row
        print(json.dumps({k: row[k] for k in ("run", "arm", "r1068")}), flush=True)
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--game", required=True, choices=sorted(EVAL))
    r.add_argument("--arm", required=True, help="random | held_random | r1068 | module:Class | path/file.py:Class. Optional arm hooks: "
                                                 "set_goal(frames, mask) at each phase-B opening; warm(frames) on each warm-up frame (the still pad is "
                                                 "executed on it) so the first decision is not a cold start; observe(executed_pad) every tick with the pad "
                                                 "the body really got (the harness driver's in phase A, the resent previous pad on late real-time ticks); "
                                                 "an arm with observe is also given act(frames, first) on phase-A ticks, its pad discarded")
    r.add_argument("--ckpt")
    r.add_argument("--out", required=True)
    r.add_argument("--label", default="")
    r.add_argument("--bodies", type=int, default=32)
    r.add_argument("--ticks", type=int, default=1200)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--arm-seed", type=int)
    r.add_argument("--shifted-replay", help="run the policy for timing but send another body's recorded pads from this run directory")
    r.add_argument("--mode", choices=("lockstep", "rt"), default="lockstep")
    r.add_argument("--mask", choices=("yaml", "none"), default="yaml")
    r.add_argument("--deny", action="append", default=[], help="ARM=BTN,BTN: extra buttons denied to one arm (to replay an old mask)")
    r.add_argument("--prefix", default="15,25", help="LO,HI ticks of the SM64 adapter's random prefix after its scripted menu boot (0,0 = scripted boot only); "
                                                     "none = no scripted boot at all: tick 0 is the power-on title screen")
    r.add_argument("--start-walk", default="", help="LO,HI: before tick 0 the harness walks each body LO-HI ticks of seeded uniform stick, no buttons")
    r.add_argument("--homing", default="", help="K1,K2,..:T_max")
    r.add_argument("--lead-in", type=int, default=0, help="homing trials start after this many ticks of the arm's own play (0 = trial 0 at tick 0, as in the G0 pilot)")
    r.add_argument("--opening-first", choices=("auto", "always", "never"), default="auto",
                   help="raise first at a phase-B opening: auto = only for arms without set_goal (the G0 pilot's behaviour for every arm it ran); "
                        "arms with set_goal get the goal through set_goal alone and keep their context")
    r.add_argument("--goal-shift", type=int, default=0, help="roll goal frames across bodies (wrong-goal control; run it with the true-goal run's "
                                                              "--seed and --arm-seed and compare the two with `gate.py pair`)")
    r.add_argument("--frame-bodies", type=int, default=4)
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--gpus", default="0")
    r.add_argument("--block", action="append", default=[], help="module that must not be importable during the run")
    s = sub.add_parser("sheet")
    s.add_argument("run")
    s.add_argument("--out")
    s.add_argument("--cols", type=int, default=12)
    s.add_argument("--bodies", default="")
    s.add_argument("--lo", type=int, default=0)
    s.add_argument("--hi", type=int)
    t = sub.add_parser("report")
    t.add_argument("runs", nargs="+")
    t.add_argument("--json", required=True)
    t.add_argument("--pool", action="store_true", help="pool runs that share game, arm and label (e.g. real-time waves) into one row")
    q = sub.add_parser("pair", help="true-goal run vs its seed-paired shifted-goal run: paired body-bootstrap difference per view-overlap stratum")
    q.add_argument("true")
    q.add_argument("shifted")
    q.add_argument("--json", required=True)
    a = p.parse_args()
    if a.cmd == "run":
        a.arm_seed = a.seed if a.arm_seed is None else a.arm_seed
        run(a)
    elif a.cmd == "sheet":
        sheet(a.run, a.cols, a.out, [int(b) for b in a.bodies.split(",")] if a.bodies else None, a.lo, a.hi)
    elif a.cmd == "pair":
        pair(a)
    else:
        report(a)


if __name__ == "__main__":
    main()
