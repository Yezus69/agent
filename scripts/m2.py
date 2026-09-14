import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from m1 import CELLS, FWD, SIZES, START, A, Scored, seg, wander

from couch.adapter.sm64 import BUTTONS, SPEC
from couch.configs import load
from couch.memory.replay import Replay
from couch.perception.encoder import Encoder
from couch.runtime import probe
from couch.runtime.actor import Actor
from couch.runtime.probe import neutral
from couch.student.model import Student

NEUTRAL = neutral(SPEC)

C_UP, C_DOWN = (1 + BUTTONS.index(k) for k in ("C_UP", "C_DOWN"))
ROUTE = [{"f": 22, "r": 23}[c] for c in "frffrffrffffffrffffffffffrffffffffrfffffffrffffrffffrfffrff"]
INSIDE, N_TAPS, N_CLIPS, CLIP_S, FWD_CAP, AFTER_ENTRY = 6, 28, 20, 8, 150, 20
STAY_S, STAY2_S, RUN_S, RUN_EVERY_S = 90, 60, 6, 120
URL, EVIDENCE, GOAL = "http://127.0.0.1:8090", "the character is inside the castle", "approach and enter the castle"
LAUNCH = (
    "CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 C:/Users/Asav/tools/llamacpp/llama-server.exe -m <hf>/models--"
    "google--gemma-4-26B-A4B-it-qat-q4_0-gguf/snapshots/d1c082be9cf3c8a514acf63b8761f4b41935842e/"
    "gemma-4-26B_q4_0-it.gguf --mmproj <same dir>/gemma-4-26B-it-mmproj.gguf --host 127.0.0.1 --port 8090 -np 2 "
    "-c 16384 -ngl 99 -fa on --jinja --image-max-tokens 560 -b 4096 -ub 4096 (<hf> = the HF hub cache)"
)
DIRS = "forward|back|left|right|up|down|north|south|east|west|diagonal"
RUBRIC = dict(
    A="jump|confirm",
    B="punch|attack|dive|hit",
    Z="crouch|duck|squat",
    START="pause|menu",
    C_UP="look|first-person|view",
    C_DOWN="zoom|camera",
    C_LEFT="rotate|turn|camera|pan",
    C_RIGHT="rotate|turn|camera|pan",
    R="camera|mode",
    stick_l=f"move|walk|run|{DIRS}",
)
NONE = "nothing|no effect|no visible effect|none"
PREF = {"A": 0, "B": 1, "equal": 2, 0: 0, 1: 1, 2: 2}


def cells(cs):
    a = np.tile(NEUTRAL, (len(cs), 1))
    a[:, 0] = cs
    return a


def atap(p, rel):
    held = (p[:, START] == 2) | (p[:, C_UP] == 2)
    p[np.flatnonzero(held[:-1] & ~held[1:]) + rel, A] = 1
    return p


def camera_clip(k, hold, rel, n):
    m = n // (hold + rel) + 1
    if k % 4 == 3:
        rows = [np.concatenate([seg(12, 1, C_DOWN=1), seg(12, hold + rel - 1)]) for _ in range(m)]
    else:
        rows = [np.concatenate([seg(12, hold, **{("C_LEFT", "C_RIGHT")[i % 2]: 2}), seg(12, rel)]) for i in range(m)]
    return np.concatenate(rows)[:n]


class Rec:
    def __init__(self, actor, game, script, rng):
        self.actor, self.game, self.script, self.n, self.rng = actor, game, script, len(script), rng

    @property
    def t(self):
        return self.actor.t

    def play(self, rows, tag=None):
        k = min(len(rows), self.n - self.t)
        if k <= 0:
            raise StopIteration
        t0 = self.t
        self.script[t0 : t0 + k] = rows[:k]
        st = self.actor.run(k, pace=False)
        if tag:
            print(f"{tag}: t={t0}..{self.t} p50={st['p50']:.1f} p99={st['p99']:.1f} {self.actor.stats()}", flush=True)
        return t0

    def reset(self):
        self.game.reset()
        self.actor.reset_event()

    def door(self, route, stay_s, hz):
        r = dict(start=self.t)
        self.play(np.concatenate([seg(12, 5), cells(ROUTE)]))
        r["dialog"] = [self.t, self.t + N_TAPS * 7]
        self.play(np.tile(np.concatenate([seg(12, 1, A=1), seg(12, 6)]), (N_TAPS, 1)))
        r["forward"], r["entry"] = self.t, -1
        for _ in range(FWD_CAP):
            self.play(seg(FWD, 1))
            if self.game.rows[-1][1] == INSIDE:
                r["entry"] = self.t - 1
                break
        self.play(seg(FWD, AFTER_ENTRY))
        r["after"] = self.t - 1
        self.play(wander(stay_s * hz, self.rng), "inside")
        r["end"] = self.t
        route.append(r)
        print(f"door: {r}", flush=True)


def record(run, seed=1, n=None):
    cfg, run = load("sm64"), Path(run)
    rc, hz = cfg["runtime"], cfg["runtime"]["tick_hz"]
    hold, rel = rc["probe"]["hold_ms"] * hz // 1000, rc["probe"]["release_ms"] * hz // 1000
    n = n or 1800 * hz
    dev = torch.device(rc["actor_device"])
    torch.cuda.set_device(dev)
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    p1 = atap(probe.coldstart(SPEC, rc["probe"], hz, rng), rel)
    p1 = np.concatenate([p1, seg(12, 150 * hz - len(p1))])
    enc = Encoder(dev)
    game = Scored(run / "game", seed)
    replay = Replay(run / "replay", enc.P, len(SIZES), int(SIZES.sum()), n + 16)
    script = np.tile(NEUTRAL, (n, 1))
    clips, route = [], []
    try:
        student = Student(enc.P, enc.R, enc.C, SPEC.factors, cfg["student"]).to(dev).eval()
        actor = Actor(cfg, game, enc, student, replay, dev, run, "student", None, script)
        rec = Rec(actor, game, script, rng)
        try:
            rec.play(p1, "probe")
            rec.reset()
            rec.door(route, STAY_S, hz)
            rec.reset()
            for k in range(N_CLIPS):
                if k % 2 == 0:
                    rec.reset()
                for kind in ("camera", "walk"):
                    cell = int(rng.choice(CELLS))
                    rows = camera_clip(k, hold, rel, CLIP_S * hz) if kind == "camera" else seg(cell, CLIP_S * hz)
                    t0 = rec.play(rows)
                    ctl = None if kind == "walk" else "C_DOWN" if k % 4 == 3 else "C_LEFT/C_RIGHT"
                    clips.append(dict(t_start=t0, t_end=rec.t, kind=kind, camera_only=int(kind == "camera"), ctl=ctl))
            print(f"clips: t={rec.t} {actor.stats()}", flush=True)
            rec.reset()
            rec.door(route, STAY2_S, hz)
            rec.reset()
            while True:
                rec.play(seg(FWD, RUN_S * hz))
                rec.play(wander((RUN_EVERY_S - RUN_S) * hz, rng), "wander")
        except StopIteration:
            pass
        actor.close()
    finally:
        game.close()
        tel = np.array(game.rows)
        np.save(run / "telem.npy", tel)
        (run / "clips.json").write_text(json.dumps(clips, indent=1))
        (run / "route.json").write_text(json.dumps(route, indent=1))
    fl = tel[:, 3].astype(int)
    print(
        f"ticks={len(replay)} levels={np.unique(tel[:, 1]).tolist()} paused={int((fl & 1).sum())} "
        f"deaths={int((np.diff((fl & 2) > 0) == 1).sum())} lag={actor.n_lag} {actor.stats()}",
        flush=True,
    )


def twins(group, spans):
    return [q for a, b in spans for q in (dict(group=group, a=a, b=b), dict(group=group, a=b, b=a))]


def door_pairs(r, L):
    return [
        (
            [r["start"] + 10 * j, r["start"] + 10 * j + L],
            [r["entry"] + AFTER_ENTRY + 10 * j - L, r["entry"] + AFTER_ENTRY + 10 * j],
        )
        for j in range(6)
    ]


def spans(clips, route, n, hz, rng):
    L = CLIP_S * hz
    doors = [r for r in route if r["entry"] >= 0]
    cam, walk = [c for c in clips if c["kind"] == "camera"], [c for c in clips if c["kind"] == "walk"]
    zoom = []
    for c, w in zip(cam, walk, strict=True):
        a, b = ([c["t_start"], c["t_end"]], [w["t_start"], w["t_end"]])
        zoom.append(dict(group="a", a=a, b=b) if rng.random() < 0.5 else dict(group="a", a=b, b=a))
    rng.shuffle(zoom)
    w0 = max([r["end"] for r in route] + [c["t_end"] for c in clips] + [0])
    ws = rng.integers(w0, n - L, (12, 2)) if n - w0 > 2 * L else []
    wander_pairs = [([int(s), int(s) + L], [int(e), int(e) + L]) for s, e in ws]
    pairs = twins("b", door_pairs(doors[0], L)) if doors else []
    pairs += zoom + [q for r in doors[1:] for q in twins("b", door_pairs(r, L))] + twins("c", wander_pairs)
    pairs.sort(key=lambda p: max(p["a"][1], p["b"][1]))
    verify = [dict(before_t=r["start"], after_t=r["entry"] + AFTER_ENTRY, expected="yes") for r in doors]
    if route:
        verify.append(dict(before_t=route[0]["start"], after_t=route[0]["start"] + 3 * hz, expected="no"))
    return pairs, verify


def teach(run, url=URL):
    from couch.runtime.teacher_loop import main
    from couch.teacher.client import Client

    run = Path(run)
    if not Client(url).health():
        print(f"teacher server down; launch:\n{LAUNCH}")
        sys.exit(2)
    hz = load("sm64")["runtime"]["tick_hz"]
    clips = json.loads((run / "clips.json").read_text())
    route = json.loads((run / "route.json").read_text())
    n = len(Replay.open(run / "replay", "r"))
    pairs, verify = spans(clips, route, n, hz, np.random.default_rng(0))
    (run / "retro_pairs.json").write_text(json.dumps(pairs, indent=1))
    (run / "verify_jobs.json").write_text(json.dumps(verify, indent=1))
    seeded = [(p["a"], p["b"], GOAL) for p in pairs]
    jobs = [(v["before_t"], v["after_t"], GOAL, EVIDENCE) for v in verify]
    rep = main(run, url, True, seeded, jobs)
    print(
        f"teach: {rep['wall_s']:.0f} s wall, ticks={n} {json.dumps(rep['counts'])} validity={rep['json_validity']:.3f}"
    )
    return rep


def pct(xs, q):
    return float(np.percentile(xs, q)) if len(xs) else None


def rubric(control, effect):
    e = (effect or "").lower()
    if control in BUTTONS:
        pat = RUBRIC.get(control, NONE)
    else:
        pat = RUBRIC["stick_l"] + "|" + control.replace("half_", "").replace("_", "|")
    return bool(re.search(pat, e))


def controls_rows(c):
    return [dict(r, hit=rubric(r["control"], r.get("effect"))) for r in (c or {}).get("controls", [])]


def canon(a, b, pref, key):
    return PREF[pref] if a == key else {0: 1, 1: 0, 2: 2}[PREF[pref]]


def retro(pairs, cl, pl):
    bysp = {}
    for i, r in enumerate(cl):
        if r["kind"] == 0:
            bysp.setdefault((int(r["t_start"]), int(r["t_end"])), []).append(i)
    key = {}
    for p in pairs:
        key[frozenset([tuple(p["a"]), tuple(p["b"])])] = p["group"]
    answers, clip_ans = {}, {}
    for r in pl:
        a, b = cl[int(r["clip_a"])], cl[int(r["clip_b"])]
        sa, sb = (int(a["t_start"]), int(a["t_end"])), (int(b["t_start"]), int(b["t_end"]))
        k = frozenset([sa, sb])
        if k not in key:
            continue
        first = min(sa, sb)
        answers.setdefault(k, []).append(canon(sa, sb, int(r["preferred"]), first))
        for s, row in ((sa, a), (sb, b)):
            clip_ans.setdefault(s, []).append((int(row["end_state"]), int(row["within"])))
    dup = {k: v for k, v in answers.items() if key[k] in "bc" and len(v) >= 2}
    agree = [v[0] == v[1] for v in dup.values()]
    es = [v[0][0] == v[1][0] for v in clip_ans.values() if len(v) >= 2]
    wi = [v[0][1] == v[1][1] for v in clip_ans.values() if len(v) >= 2]
    return dict(
        pairs_seeded=len(pairs),
        pairs_answered=sum(len(v) for v in answers.values()),
        duplicates=len(dup),
        preferred_agree=int(sum(agree)),
        preferred_frac=float(np.mean(agree)) if agree else None,
        end_state_frac=float(np.mean(es)) if es else None,
        within_frac=float(np.mean(wi)) if wi else None,
        by_group={g: int(sum(1 for k in answers if key[k] == g)) for g in "abc"},
        gate=bool(agree) and float(np.mean(agree)) >= 0.75,
    ), bysp


def camera_only(clips, cl, bysp):
    out = {}
    for kind in ("camera", "walk"):
        rows = [bysp.get((c["t_start"], c["t_end"])) for c in clips if c["kind"] == kind]
        lab = [int(cl[r[0]]["camera_only"]) for r in rows if r]
        lab = [v for v in lab if v >= 0]
        out[kind] = dict(n=len(lab), true=int(sum(lab)), frac=float(np.mean(lab)) if lab else None)
    out["gate"] = out["camera"]["frac"] is not None and out["camera"]["frac"] >= 0.8
    return out


def root_gate(root, elems):
    star = []
    for e in elems:
        y1, x1, y2, x2 = e["box_2d"]
        if x1 + x2 >= 1600 and y1 + y2 <= 400 and ("star" in e["name"].lower() or e.get("progress")):
            star.append(e["name"])
    hit = any(s in r for r in root or [] for s in star)
    return dict(root_elems=root, star_elems=star, gate=hit, elements=elems)


def draw(im, text):
    for i, ln in enumerate(text.split("\n")[:4]):
        cv2.putText(im, ln[:52], (4, 14 + 13 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    return im


def frame(replay, i):
    return cv2.imdecode(np.frombuffer(replay.jpeg(i), np.uint8), cv2.IMREAD_COLOR)


def live_thumbs(run, replay, snap, t, live):
    if snap is None:
        return []
    named = [p["node"] for p in json.loads((run / "narrative.json").read_text())["places"]]
    alive = set(np.flatnonzero(snap.merged_into == -1).tolist())
    ids = [i for i in named if i in alive] + sorted(alive - set(named), key=lambda i: (-snap.visits[i], i))
    cur = int(replay.m["node_id"][t])
    return ([cur] if cur >= 0 else []) + [i for i in ids if i != cur][:live]


def sheet(run, replay, log, snap, route, clips, cl, bysp, live):
    n, tiles = len(replay), []
    lv = [ln for ln in log if ln["kind"] == "LIVE"]
    for i in live_thumbs(run, replay, snap, lv[-1]["t_query"], live) if lv else []:
        tiles.append(draw(frame(replay, int(snap.created_t[i])), f"thumb node {i} (last LIVE)"))
    if lv:
        tiles.append(draw(frame(replay, min(n - 1, int(lv[0]["t_query"]))), f"first LIVE t={lv[0]['t_query']}"))
    if route and route[0]["entry"] >= 0:
        tiles.append(draw(frame(replay, route[0]["start"]), "door before"))
        tiles.append(draw(frame(replay, route[0]["entry"] + AFTER_ENTRY), "door after"))
    for kind in ("camera", "walk"):
        for c in [c for c in clips if c["kind"] == kind][:4]:
            rows = bysp.get((c["t_start"], c["t_end"]), [])
            lab = f"{kind} t={c['t_end']}"
            if rows:
                r = cl[rows[0]]
                lab += f"\ncamera_only={int(r['camera_only'])} end={int(r['end_state'])} within={int(r['within'])}"
                lab += "\n" + r["caption"].decode(errors="replace")
            tiles.append(draw(frame(replay, min(n - 1, c["t_end"] - 1)), lab))
    tiles = (tiles + [np.zeros((240, 320, 3), np.uint8)] * 16)[:16]
    cv2.imwrite(str(run / "sheet.png"), np.vstack([np.hstack(tiles[k : k + 4]) for k in range(0, 16, 4)]))
    if route and route[0]["entry"] >= 0:
        vw = cv2.VideoWriter(str(run / "film.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
        for i in range(route[0]["start"], min(route[0]["end"], route[0]["entry"] + 100)):
            vw.write(frame(replay, i))
        vw.release()


def score(run):
    from couch.memory.replay import TABLES, Table
    from couch.memory.topomap import Snapshot

    run, cfg = Path(run), load("sm64")
    replay = Replay.open(run / "replay", "r")
    log = [json.loads(ln) for ln in (run / "teacher.log").read_text().splitlines() if ln.strip()]
    rep = json.loads((run / "teacher_report.json").read_text())
    clips = json.loads((run / "clips.json").read_text())
    route = json.loads((run / "route.json").read_text())
    pairs = json.loads((run / "retro_pairs.json").read_text())
    verify = json.loads((run / "verify_jobs.json").read_text())
    tab = {k: Table.open(run / "replay", k, "r").rows for k in TABLES}
    snap = Snapshot.load(run / "map" / "snapshot.npz") if (run / "map" / "snapshot.npz").exists() else None
    kinds = sorted({ln["kind"] for ln in log})
    val = {}
    for k in kinds + ["all"]:
        ls = [ln for ln in log if k == "all" or ln["kind"] == k]
        att, ab, ok = len(ls), sum(ln["aborted"] for ln in ls), sum(ln["ok"] for ln in ls)
        val[k] = dict(attempted=att, aborted=ab, ok=ok, frac=ok / (att - ab) if att > ab else None)
    svc = {}
    for k in kinds:
        s = [ln["seconds"] for ln in log if ln["kind"] == k and not ln["aborted"]]
        svc[k] = dict(p50=pct(s, 50), p90=pct(s, 90), n=len(s))
    ctl = controls_rows(rep.get("controls"))
    cr = rep.get("controls") or {}
    rs, bysp = retro(pairs, tab["clip_labels"], tab["pair_labels"])
    vans = {(int(r["before_t"]), int(r["after_t"])): int(r["answer"]) for r in tab["verify_labels"]}
    target = cfg["teacher"]["admission"]["util_target"]
    ut = [u for _, u in rep["utilization"]]
    ct, hl, root = (
        tab["contracts"],
        tab["hud_labels"],
        root_gate(rep["root_schema"]["elems"], rep.get("hud_schema") or []),
    )
    stars, star_acc = np.load(run / "telem.npy")[:, 5], None
    if root["star_elems"] and len(hl):
        s = [e["name"] for e in root["elements"]].index(root["star_elems"][0])
        ok = hl["mask"][:, s] == 1
        star_acc = dict(
            n=int(ok.sum()), acc=float((hl["vals"][ok, s] == stars[hl["t"][ok]]).mean()) if ok.any() else None
        )
    out = dict(
        ticks=len(replay),
        queries=len(log),
        wall_s=rep.get("wall_s"),
        json_validity=dict(val, gate=val["all"]["frac"] is not None and val["all"]["frac"] >= 0.99),
        controls=dict(
            rows=ctl,
            hits=int(sum(r["hit"] for r in ctl)),
            n=len(ctl),
            confirm=cr.get("confirm"),
            pause=cr.get("pause"),
            camera=cr.get("camera"),
            confirm_ok=cr.get("confirm") == "A",
            pause_ok=cr.get("pause") == "START",
            camera_ok=any(str(c).startswith("C_") for c in cr.get("camera") or []),
        ),
        pointing=dict(
            rep["pointing"], gate=(rep["pointing"]["pass_rate"] or 0) >= cfg["teacher"]["pointing_probe"]["pass_rate"]
        ),
        retro_self_agreement=rs,
        camera_only=camera_only(clips, tab["clip_labels"], bysp),
        service_s=dict(log=svc, admission=rep["service_s"]),
        utilization=dict(
            trace=rep["utilization"],
            max=max(ut) if ut else None,
            mean=float(np.mean(ut)) if ut else None,
            frac_over=float(np.mean(np.array(ut) > target)) if ut else None,
            raise_events=rep["raise_events"],
            gate=bool(ut) and float(np.mean(ut)) < target,
        ),
        delta_live=rep["delta_live"],
        strategy_windows=dict(windows=rep["strategy_windows"], skipped_live=rep["skipped_live"]),
        root=root,
        verify=[dict(v, answer=vans.get((v["before_t"], v["after_t"]))) for v in verify],
        hud=dict(
            labels=len(hl),
            hud_changed=int(hl["hud_changed"].sum()) if len(hl) else 0,
            schema_queries=val.get("HUD_SCHEMA", {}).get("attempted", 0),
            crops=len(tab["hud_crops"]),
            star_label_acc=star_acc,
        ),
        contracts=dict(
            rep["contracts"],
            rows=len(ct),
            first=[r["text"].decode(errors="replace") for r in ct[:3]],
            with_macro=int((ct["macro"] != b"").sum()) if len(ct) else 0,
        ),
        agreement=rep["agreement"],
        restart=rep["restart"],
        retro_pairs_left=rep["retro_pairs_left"],
        admission_counts=rep["admission_counts"],
    )
    sheet(run, replay, log, snap, route, clips, tab["clip_labels"], bysp, cfg["map"]["landmarks"]["live"])
    (run / "m2.json").write_text(json.dumps(out, indent=1, default=float))
    brief = {k: v for k, v in out.items() if k not in ("pointing", "utilization", "delta_live")}
    brief["pointing"] = {k: v for k, v in out["pointing"].items() if k != "points"}
    print(json.dumps(brief, indent=1, default=float))
    return out


if __name__ == "__main__":
    phase, run = sys.argv[1], sys.argv[2]
    if phase == "record":
        record(run, int(sys.argv[3]) if len(sys.argv) > 3 else 1, int(sys.argv[4]) if len(sys.argv) > 4 else None)
    elif phase == "teach":
        teach(run)
    else:
        score(run)
