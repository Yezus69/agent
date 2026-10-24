import json

import numpy as np
import torch

from couch.agent.chain import aim, load
from couch.agent.crl import Source
from couch.agent.loop import CHECK, SCHEMA, SHOTS, Loop, family, quads
from couch.agent.motor import ATTEMPT_OK, MILESTONE, H
from couch.agent.novelty import jpeg
from couch.agent.play import outcome_log
from couch.agent.scorer import GAMMA
from couch.agent.wm import L, prep
from couch.agent.wmp import tdlabels, window
from couch.tests.test_chain import BUTTONS, FACTORS
from couch.tests.test_wmp import synth

JUMP = [{"stick": "none", "tilt": "full", "buttons": [], "ticks": 2}, {"stick": "up", "tilt": "half", "buttons": ["A"], "ticks": 3}, {"stick": "none", "tilt": "full", "buttons": [], "ticks": 12}]
POUND = [{"stick": "none", "tilt": "full", "buttons": ["A"], "ticks": 2}, {"stick": "none", "tilt": "full", "buttons": [], "ticks": 3}, {"stick": "none", "tilt": "full", "buttons": ["Z"], "ticks": 2}]
POST, FRAME = [3, 3, 160, 100, 30, 50, 0, 0, 0, 0.3, 1], np.full((240, 320, 3), 90, np.uint8)
SLIVER = [3, 3, 170, 120, 2.5, 12.6, 0, 0, 0, 0.3, 1]
JPG, TOK = jpeg(FRAME), np.random.default_rng(0).integers(-100, 100, (15, 20, 64)).astype(np.int8)


def chain(tmp, until=2, jump=JUMP):
    p = tmp / "chain.json"
    p.write_text(json.dumps({"objective": "t", "entities": [{"id": 1, "phrase": "small man", "kind": "avatar"}, {"id": 2, "phrase": "biter", "kind": "enemy"}, {"id": 3, "phrase": "tall post", "kind": "object"}],
                             "waypoints": [{"id": "lawn", "phrase": "the lawn", "expect": "on the lawn"}, {"id": "base", "phrase": "the base of the post", "expect": "jumps onto the post top", "program": jump},
                                           {"id": "top", "phrase": "the post top", "expect": "the post sinks", "program": POUND, "entity": 3, "on": "top"}],
                             "practice": {"entity": 3, "relation": "on_top", "until": until, "expect": "lands on the post top"}}))
    return p


class Ptr:
    def __init__(self, path, n=1, k=1):
        _, self.wps, _ = load(path, BUTTONS, FACTORS)
        self.inside, self.k, self.got, self.busy, self.names, self.fired = np.ones(n, bool), np.full(n, k), [], np.zeros(n, int), list(BUTTONS), []

    def waypoint(self, i):
        w = self.wps[self.k[i]]
        return w | {"k": int(self.k[i])}

    def program(self, out, i, pads, kind):
        out[i] = ("program", pads, 1, [])
        self.fired.append((i, pads, kind))

    def goto(self, i, j):
        self.got.append(("goto", i, j))
        self.k[i] = j

    def reached(self, i, k, wid=None):
        self.got.append(("reached", i, k, self.k[i]))
        self.k[i] = k + 1


class Judge:
    def __init__(self, answer):
        self.answer, self.asked, self.ready, self.answers, self.took = answer, [], [], {}, {}

    def room(self, kind):
        return None

    def ask(self, kind, mid, i, t, frames, text, schema=None):
        self.asked.append({"kind": kind, "mid": mid, "t": t, "frames": frames, "text": text, "schema": schema})
        self.ready.append((mid, kind))
        return True

    def verdicts(self, kinds):
        out = [(m, k, None) for m, k in self.ready if k in kinds]
        for m, k, _ in out:
            self.answers[m] = self.answer(self.asked[[a["mid"] for a in self.asked].index(m)])
            self.took[m] = 2.0
        self.ready = [(m, k) for m, k in self.ready if k not in kinds]
        return out


def landed(q):
    if q["schema"] is CHECK:
        return {"yes": True, "object": "the tall post"}
    return {"target_visible": True, "landed": True, "miss": "", "evidence_frame": 4, "marked": True, "quadrant": sorted(quads([160, 100, 30, 50], (240, 320)))[0]}


def scene(feet, post=True, enemy=None):
    e = np.zeros((1, 8, 11), np.float32)
    e[0, 0] = [1, 1, feet[0], feet[1] - 12, 12, 24, 0, 0, 10, 0.9, 1]
    if post:
        e[0, 1] = POST if post is True else post
    if enemy is not None:
        e[0, 2] = [2, 2, *enemy[:2], *(enemy[2:4] or (40, 40)), 0, 0, 10, *(enemy[4:] or (0.8,)), 1]
    return e


def run(loop, ticks, feet=(200.0, 130.0), ptr=None, air=(), enemy=lambda t: None, hurt=(), post=True, t0=1, camera=False):
    outs, last = [], None
    for t in range(t0, ticks):
        e = scene(feet, post, enemy(t))
        e[0, 1, 8], e[0, 2, 8] = t, t
        up = t in air
        foot = np.array([[feet[0], feet[1], 1, 0 if up else 1, 1 if up else 0]], np.float32)
        still = (e if camera or last is None else last)[None, 0, :, 2:4]
        out, fams, _ = loop.step(t, e, foot, FRAME[None], [JPG], TOK[None], np.array([t in hurt]), np.array([False]), ptr, np.array([0.0]), np.array([True]), still)
        outs.append((t, out[0], fams[0]))
        last = e
    return outs


def events(tmp):
    return [r for r in map(json.loads, open(tmp / "events.jsonl")) if r["kind"] == "attempt"] if (tmp / "events.jsonl").exists() else []


def test_the_practice_goal_folds_into_its_waypoint_and_every_waypoint_has_a_relation(tmp_path):
    _, wps, _ = load(chain(tmp_path, until=3), BUTTONS, FACTORS)
    assert [(w["id"], w["entity"], w["on"], w["relation"], w["until"]) for w in wps] == [("lawn", None, "near", "near", 1), ("base", 3, "top", "on_top", 3), ("top", 3, "top", "on_top", 1)]
    assert wps[1]["expect"] == "lands on the post top" and wps[1]["pads"] is not None


def test_the_threat_term_backs_a_body_with_no_goal_away_from_an_approaching_enemy(tmp_path):
    loop = Loop(tmp_path, 1, chain(tmp_path), Judge(landed), FACTORS)
    outs = run(loop, 15, feet=(160.0, 200.0), post=False, enemy=lambda t: (40.0 + 8 * t, 190.0))
    back = [(t, o) for t, o, _ in outs if o is not None]
    assert back and all(o[0] == "back" and o[1] > 160 and o[3] > 1 for _, o in back) and back[0][0] == 6
    still = Loop(tmp_path / "cam", 1, chain(tmp_path), Judge(landed), FACTORS)
    assert all(o is None for _, o, _ in run(still, 15, feet=(160.0, 200.0), post=False, enemy=lambda t: (40.0 + 8 * t, 190.0), camera=True))
    slow = Loop(tmp_path / "slow", 1, chain(tmp_path), Judge(landed), FACTORS)
    assert all(o is None for _, o, _ in run(slow, 30, feet=(160.0, 200.0), post=False, enemy=lambda t: (90.0 + 2 * t, 190.0)))
    assert [r["kind"] for r in map(json.loads, open(tmp_path / "loop" / "log.jsonl"))] == ["back"]
    calm = run(loop, 60, feet=(160.0, 200.0), post=False, enemy=lambda t: (200.0, 190.0), t0=15)
    assert all(o is None for t, o, _ in calm if t >= 40)


def test_a_box_on_the_avatar_itself_or_an_unsure_one_is_not_a_threat_and_a_sure_one_is(tmp_path):
    for x0, size, threat in ((3.0, (14.0, 26.0, 0.8), False), (60.0, (40.0, 40.0, 0.25), False), (60.0, (40.0, 40.0, 0.8), True)):
        d = tmp_path / "_".join(map(str, size))
        d.mkdir()
        loop = Loop(d, 1, chain(d), Judge(landed), FACTORS)
        outs = run(loop, 30, feet=(160.0, 200.0), post=False, enemy=lambda t: (160.0 + max(0.0, x0 - 8.0 * t), 188.0, *size))
        assert any(o is not None for _, o, _ in outs) == threat


def test_a_salient_landing_near_the_goal_raises_exactly_one_claim_with_five_marked_frames(tmp_path):
    judge = Judge(landed)
    loop, ptr = Loop(tmp_path, 1, chain(tmp_path), judge, FACTORS), Ptr(chain(tmp_path))
    loop.yes[0].add((1, 0))
    outs = run(loop, 150, ptr=ptr, air=range(50, 54))
    assert [q["kind"] for q in judge.asked] == ["attempt", "attempt"] and judge.asked[0]["schema"] is SCHEMA and judge.asked[1]["schema"] is CHECK and judge.asked[0]["t"] == 50 + SHOTS[-1]
    s = judge.asked[1]
    assert len(s["frames"]) == 4 and not any((x == [255, 0, 255]).all(-1).any() for x in s["frames"]) and "ON TOP of the named object \"tall post\"" in s["text"] and "(small man)" in s["text"]
    f = judge.asked[0]["frames"]
    assert len(f) == 5 and (f[0] == [255, 0, 255]).all(-1).any() and not (f[1] == [255, 0, 255]).all(-1).any()
    assert "tall post" in judge.asked[0]["text"] and "lands on the post top" in judge.asked[0]["text"]
    goals = [o for t, o, _ in outs if o is not None]
    assert goals and all(o[0] == "goal" and o[1:3] == (160.0, 85.0) for o in goals)
    assert all(fm is not None and fm.shape == (4, H, len(FACTORS)) for t, _, fm in outs if t > 2)
    r = events(tmp_path)
    assert len(r) == 1 and r[0]["why"] == "landing" and r[0]["t0"] == 50 and r[0]["ticks"] == [50 + d for d in SHOTS] and r[0]["verdict"] == "landed" and r[0]["success"]
    assert r[0]["second"] == {"yes": True, "object": "the tall post"} and r[0]["refuse"] == [] and r[0]["minbox"] == [8.0, 16.0] and r[0]["secs"] == r[0]["secs2"] == 2.0


def test_the_verdict_prices_the_stored_row_and_until_successes_advance_the_waypoint(tmp_path):
    judge = Judge(landed)
    loop, ptr = Loop(tmp_path, 1, chain(tmp_path, until=2), judge, FACTORS), Ptr(chain(tmp_path, until=2))

    class Store:
        marks = []

        def mark(self, i, back, bit, col):
            self.marks.append((i, back, bit, col))
    st = Store()
    loop.yes[0].add((1, 0))
    for t in range(1, 520):
        run(loop, t + 1, ptr=ptr, air=list(range(50, 54)) + list(range(390, 394)), t0=t)
        outcome_log(tmp_path, st, [(int(i), "attempt_ok", ATTEMPT_OK, t, int(back)) for i, back in loop.marks])
        loop.marks.clear()
    r = events(tmp_path)
    assert [x["verdict"] for x in r] == ["landed", "landed"] and [x["wins"] for x in r] == [1, 0] and [x["done"] for x in r] == [False, True]
    assert ptr.got == [("reached", 0, 1, 1)] and r[0]["answer"]["evidence_frame"] == 4
    assert [(i, bit, col) for i, _, bit, col in st.marks] == [(0, ATTEMPT_OK, "ms")] * 2
    rows = [x for x in map(json.loads, open(tmp_path / "events.jsonl")) if x["kind"] == "attempt_ok"]
    assert [x["tick"] for x in rows] == [50 + SHOTS[3], 390 + SHOTS[3]]


def test_a_miss_and_an_unknown_price_nothing(tmp_path):
    for ans, v in ((lambda q: landed(q) | {"landed": False, "miss": "short"}, "miss"), (lambda q: {}, "none")):
        d = tmp_path / v
        d.mkdir()
        loop, ptr = Loop(d, 1, chain(d), Judge(ans), FACTORS), Ptr(chain(d))
        loop.yes[0].add((1, 0))
        run(loop, 150, ptr=ptr, air=range(50, 54))
        assert not loop.marks and [x["verdict"] for x in events(d)] == [v] and not ptr.got


def test_the_first_look_at_a_candidate_confirms_it_and_a_refusal_is_remembered_fleet_wide(tmp_path):
    for yes in (True, False):
        d = tmp_path / str(yes)
        d.mkdir()
        judge = Judge(lambda q: landed(q) if yes else {"target_visible": False, "landed": False, "miss": "a sign", "evidence_frame": 1, "marked": False, "quadrant": "none"})
        loop, ptr = Loop(d, 2, chain(d), judge, FACTORS), Ptr(chain(d), n=2)
        outs = []
        for t in range(1, 60):
            e = np.concatenate([scene((200.0, 130.0)), scene((200.0, 130.0))])
            e[:, 1, 8] = t
            foot = np.array([[200.0, 130.0, 1, 1, 0]] * 2, np.float32)
            out, _, _ = loop.step(t, e, foot, np.stack([FRAME] * 2), [JPG] * 2, np.stack([TOK] * 2), np.zeros(2, bool), np.zeros(2, bool), ptr, np.zeros(2), np.ones(2, bool))
            outs.append(out)
        assert [a["kind"] for a in judge.asked] == ["identify", "identify"] and [x["why"] for x in events(d)] == ["arrive", "arrive"]
        assert [x["identity"] for x in events(d)] == [yes, yes] and len(loop.mem) == 1 and loop.mem[0][1] is yes
        late = [o[0] for o in outs[30:]]
        assert all((o is not None and o[0] == "goal") == yes for o in late)
        loop2 = Loop(d, 1, chain(d), Judge(landed), FACTORS)
        assert len(loop2.mem) == 1 and loop2.recall(loop.mem[0][0]) is yes


def test_a_confirmed_stable_practice_object_seen_ahead_jumps_the_chain_to_its_goal_from_wherever_it_is_seen(tmp_path):
    for far, post, feet in ((False, True, (200.0, 130.0)), (True, [3, 3, 40, 40, 10, 20, 0, 0, 0, 0.3, 1], (300.0, 230.0))):
        d = tmp_path / str(far)
        d.mkdir()
        loop, ptr = Loop(d, 1, chain(d), Judge(landed), FACTORS), Ptr(chain(d), k=0)
        loop.yes[0].add((1, 0))
        outs = run(loop, 60, ptr=ptr, post=post, feet=feet)
        assert ptr.got == [("goto", 0, 1)] and ptr.k[0] == 1
        assert all(o is None for t, o, _ in outs if t < 2) and all(o is not None and o[0] == "goal" for t, o, _ in outs if t >= 2)
        assert all((fm is not None) != far for t, _, fm in outs if t >= 2)
        rows = list(map(json.loads, open(d / "loop" / "log.jsonl")))
        assert [(r["env"], r["tick"], r["frm"], r["to"], r["box"], r["score"]) for r in rows if r["kind"] == "goto"] == [(0, 2, 0, 1, [float(x) for x in (post if post is not True else POST)[2:6]], None)]
        assert [(r["tick"], r["wid"]) for r in rows if r["kind"] == "fam"] == ([] if far else [(2, "base")]) and all(r["gap"] >= 0 for r in rows if r["kind"] == "fam")


def test_an_unconfirmed_or_sliver_practice_object_seen_ahead_never_moves_the_chain_step(tmp_path):
    for yes, post in ((False, True), (True, SLIVER)):
        d = tmp_path / str(yes)
        d.mkdir()
        loop, ptr = Loop(d, 1, chain(d), Judge(landed), FACTORS), Ptr(chain(d), k=0)
        if yes:
            loop.yes[0].add((1, 0))
        outs = run(loop, 20, ptr=ptr, post=post)
        assert ptr.got == [] and ptr.k[0] == 0 and all(o is None for _, o, _ in outs)


def test_family_offsets_the_program_inside_one_chunk_and_the_scorer_puts_it_in_the_pool():
    from couch.agent.chain import compiled
    from couch.agent.motor import Chunks, Planner
    from couch.agent.scorer import Scorer
    import tempfile
    pads = compiled(JUMP, 1, BUTTONS, FACTORS)[0]
    f = family(pads, FACTORS)
    assert f.shape == (4, H, len(FACTORS)) and (f[1, :3, 0] == FACTORS[0] // 2).all() and (f[1, 3:3 + len(pads)] == pads).all() and (f[3, 10:] == pads[:H - 10]).all()
    with tempfile.TemporaryDirectory() as d:
        sc = Scorer(2, FACTORS, BUTTONS, ["A", "B", "Z"], d, 0, 0.0, ("C",))
        plan = Planner(2, Chunks(2, FACTORS, 0), 128)
        plan.score = sc
        sc.fams = [f, None]
        futs = sc.pool(plan, [0, 1], torch.zeros(2, 3, 5), torch.ones(2, 2) * 50, np.ones((2, 8), bool))
        a = len(plan.stops) + sc.m
        assert (futs[0, a:a + 4].numpy() == f).all() and not (futs[1, a:a + 4].numpy() == f).all() and sc.stats["fam_plans"] == 1
        sc.futs = futs
        (sc.run / "loop").mkdir()
        for t in (5, 9, 15):
            sc.tick = t
            sc.chose(plan, [0, 1], torch.tensor([a + 1, 3]))
        assert sc.stats["fam_picks"] == 3 and json.loads(json.dumps(sc.stats))["fam_picks"] == 3
        rows = [json.loads(x) for x in open(sc.run / "loop" / "log.jsonl")]
        assert [(r["kind"], r["tick"], r["env"], r["row"], r["pick"]) for r in rows] == [("pick", 5, 0, 1, a + 1), ("pick", 15, 0, 1, a + 1)]


def test_the_trainer_reads_the_attempt_bit_as_a_milestone_class_event_at_the_goal_share(tmp_path):
    root = synth(tmp_path)
    ms = np.memmap(root / "ms.bin", np.uint8, "r+", shape=(520, 6))
    ms[300, 0], ms[310, 1] = ATTEMPT_OK, MILESTONE
    ms.flush()
    (tmp_path / "loop.json").write_text(json.dumps({"share": 0.5}))
    s = prep(Source(root))
    assert s.ms[300, 0] == 1 and s.ms[310, 1] == 1 and s.msw[300, 0] == 0.5 and s.msw[310, 1] == 1.0 and s.sensed[3] and s.evs[300, 0, 3] == 1 and len(s.tm) == 1
    w0, p = 200, 75
    out = window(s, 0, w0, [p])
    k = list(out["qy"].shape)
    assert k[0] == 1 and np.isclose(out["qy"][0, 0, 3], 0.5 * GAMMA ** 5)
    e = np.zeros((L, 4), np.uint8)
    e[70, 3] = 1
    w = np.ones((L, 4), np.float32)
    w[70, 3] = 0.25
    r, _, _, _ = tdlabels(e, np.zeros(L, bool), np.zeros(L, np.int32), [40], ks=(20,), n=2, w=w)
    assert np.isclose(r[0, 0, 3], 0.25 * GAMMA ** 10)


def test_drive_plans_toward_the_loops_goals_with_the_programs_buttons_and_marks_its_successes(monkeypatch, tmp_path):
    from couch.agent import play
    from couch.agent.chain import compiled
    from couch.tests.test_play_post import HOLDS, Dyn, Env, Flow, Foot, Thinker, Tokens, setup
    calls = setup(monkeypatch, tmp_path)
    fam = family(compiled(JUMP, 1, BUTTONS, FACTORS)[0], FACTORS)

    class Fake:
        def __init__(self):
            self.marks, self.confirmed, self.got = [], np.zeros(2, bool), []

        def step(self, tick, ent, foot, frames, jpgs, tok, hurt, dead, ptr, gapx, has, still, patches=None):
            self.got.append((tick, len(jpgs), hurt.shape, has.copy()))
            out, fams = [None, None], [None, None]
            if 5 <= tick < 10:
                out[0] = ("back", 300.0, 200.0, 16)
            if 12 <= tick < 20:
                out[1], fams[1] = ("goal", 40.0, 60.0, 200), fam
            if tick == 15:
                self.marks.append((1, 4))
            return out, fams, [None, None]

        def stats(self):
            return {"loop_x": 1}

        def close(self):
            pass
    loop = Fake()
    pointer = Thinker(2, {1: [(i, ("goal", 250, 120, [], None, True, ["target"])) for i in range(2)]}, [])
    pointer.asked[:] = 0
    play.drive(Env(tmp_path, 2, 30), tmp_path, 5, Tokens(), Foot(), Flow(), Dyn(), pointer, device="cpu", film=0, loop=loop)
    assert loop.got and all(g[1] == 2 for g in loop.got) and not loop.got[0][3].any()
    away = [t for t, (idx, _, g) in enumerate(HOLDS) if 0 in idx and g[idx.index(0)].tolist() == [300.0, 200.0]]
    toward = [(idx, a) for (idx, a), (_, _, g) in zip(calls, HOLDS) if 1 in idx and g[idx.index(1)].tolist() == [40.0, 60.0]]
    assert len(away) >= 5 and [a[idx.index(1), BUTTONS.index("A")] for idx, a in toward][:8] == [True] * 8 and not any(a[idx.index(1), BUTTONS.index("A")] for idx, a in toward[8:])
    assert not any(a[idx.index(1), BUTTONS.index("B")] for idx, a in toward)
    ok = [r for r in map(json.loads, open(tmp_path / "events.jsonl")) if r["kind"] == "attempt_ok"]
    assert [(r["env"], r["tick"]) for r in ok] == [(1, 11)]


def test_the_trainer_resumes_a_policy_without_relation_heads_into_one_with_them(tmp_path):
    import importlib.util
    from pathlib import Path
    from couch.agent.wm import FACT
    from couch.agent.wmp import REL, Policy
    spec = importlib.util.spec_from_file_location("wm_policy", Path(__file__).resolve().parents[2] / "scripts/wm_policy.py")
    wp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wp)
    old, new = Policy(FACT, d=32, w=32), Policy(FACT, d=32, w=32, rel=REL)
    with torch.no_grad():
        old.critic[-1].weight.fill_(0.5)
    opt = torch.optim.AdamW(new.parameters())
    old.step = 77
    old.save(tmp_path / "p.pt", opt=torch.optim.AdamW(old.parameters()).state_dict())
    fresh = new.critic[-1].weight[4:].clone()
    wp.resume(new, opt, torch.load(tmp_path / "p.pt", weights_only=False))
    assert new.step == 77 and (new.critic[-1].weight[:4] == 0.5).all() and torch.equal(new.critic[-1].weight[4:], fresh) and new.critic[-1].bias[5] == 0 and not opt.state


def test_an_unconfirmed_practice_object_ahead_of_the_chain_is_looked_at_and_only_a_yes_jumps_the_chain_to_it(tmp_path):
    for yes in (True, False):
        d = tmp_path / str(yes)
        d.mkdir()
        judge = Judge(lambda q: landed(q) if yes else landed(q) | {"marked": False})
        loop, ptr = Loop(d, 1, chain(d), judge, FACTORS), Ptr(chain(d), k=0)
        outs = run(loop, 40, ptr=ptr)
        assert [a["kind"] for a in judge.asked] == ["identify"] and "lands on the post top" in judge.asked[0]["text"]
        r = events(d)
        assert [(x["why"], x["wid"], x["k"], x["identity"]) for x in r] == [("arrive", "base", 1, yes)]
        assert ptr.got == ([("goto", 0, 1)] if yes else []) and ptr.k[0] == int(yes) and all(o is None for t, o, _ in outs if t < r[0]["seen"])
        assert all((o is not None and o[0] == "goal") == yes for t, o, _ in outs if t >= r[0]["seen"])


def test_a_practice_object_candidate_ahead_takes_the_look_from_the_current_waypoints_entity_and_a_yes_jumps_the_chain_while_without_one_or_behind_the_waypoints_entity_keeps_it(tmp_path):
    for name, post, k in (("ahead", True, 0), ("none", False, 0), ("behind", True, 3)):
        d = tmp_path / name
        d.mkdir()
        c = json.loads(chain(d).read_text())
        c["waypoints"][0]["entity"] = 2
        c["waypoints"].append({"id": "star", "phrase": "the star", "expect": "touches the star", "entity": 2})
        (d / "chain.json").write_text(json.dumps(c))
        judge = Judge(lambda q: landed(q) | {"quadrant": "bottom_right"})
        loop, ptr = Loop(d, 1, d / "chain.json", judge, FACTORS), Ptr(d / "chain.json", k=k)
        outs = run(loop, 40, ptr=ptr, post=post, enemy=lambda t: [240.0, 120.0, 30.0, 30.0])
        r, ahead = events(d), name == "ahead"
        assert [a["kind"] for a in judge.asked] == ["identify"] and [(x["why"], x["entity"], x["wid"], x["k"], x["identity"]) for x in r] == [("arrive", 3, "base", 1, True) if ahead else ("arrive", 2, "star" if k else "lawn", k, True)]
        assert ptr.got == ([("goto", 0, 1)] if ahead else []) and ptr.k[0] == (1 if ahead else k)
        late = [o for t, o, _ in outs if t > r[0]["seen"]]
        assert late and all(o is not None and o[0] == "goal" and o[1:3] == (aim(POST[2:6], "top") if ahead else (240.0, 135.0)) for o in late)


class Proposer:
    answers = []

    def drop(self, i):
        pass


def test_a_confirmation_ahead_skips_the_real_chain_step_once_and_a_refusal_or_a_sliver_leaves_it(tmp_path):
    from couch.agent.chain import ChainPointer
    for name, ans, post in (("yes", landed, True), ("no", lambda q: landed(q) | {"marked": False}, True), ("sliver", landed, SLIVER)):
        d = tmp_path / name
        d.mkdir()
        path = chain(d)
        ptr = ChainPointer(path, 1, Proposer(), (240, 320), log=d, buttons=BUTTONS, factors=FACTORS)
        ptr.inside[0], ptr.k[0] = True, 0
        loop = Loop(d, 1, path, Judge(ans), FACTORS)
        if name == "sliver":
            loop.yes[0].add((1, 0))
        run(loop, 120, ptr=ptr, post=post)
        notes = [json.loads(x) for x in open(d / "chain.jsonl")] if (d / "chain.jsonl").exists() else []
        skips = [(x["frm"], x["to"]) for x in notes if x["kind"] == "skip"]
        assert (ptr.k[0], skips) == ((1, [("lawn", "base")]) if name == "yes" else (0, []))
        assert not [x for x in notes if x["kind"] == "advance" and x["why"] != "skip"]


def test_a_landed_verdict_on_a_sliver_box_is_unverified_and_writes_no_bit(tmp_path):
    judge = Judge(landed)
    loop, ptr = Loop(tmp_path, 1, chain(tmp_path), judge, FACTORS), Ptr(chain(tmp_path))
    loop.yes[0].add((1, 0))
    run(loop, 150, ptr=ptr, air=range(50, 54), post=SLIVER)
    r = events(tmp_path)
    assert [q["kind"] for q in judge.asked] == ["attempt"] and [(x["verdict"], x["refuse"], x["success"], x["minbox"]) for x in r] == [("unverified", ["box"], False, [8.0, 16.0])]
    assert not loop.marks and not ptr.got and json.loads((tmp_path / "loop.json").read_text())["minbox"] == [8.0, 16.0, 320, 240]


def test_a_landed_verdict_on_an_identity_seen_only_in_the_same_look_is_unverified_and_a_later_landing_counts(tmp_path):
    judge = Judge(landed)
    loop, ptr = Loop(tmp_path, 1, chain(tmp_path), judge, FACTORS), Ptr(chain(tmp_path))
    run(loop, 60, ptr=ptr)
    r = events(tmp_path)
    assert [q["kind"] for q in judge.asked] == ["identify"] and [(x["verdict"], x["refuse"], x["identity"], x["success"]) for x in r] == [("unverified", ["identity"], True, False)]
    assert not loop.marks and not ptr.got and (1, 0) in loop.yes[0]
    run(loop, 420, ptr=ptr, air=range(340, 344), t0=60)
    assert [q["kind"] for q in judge.asked] == ["identify", "attempt", "attempt"] and [(x["verdict"], x["success"]) for x in events(tmp_path)] == [("unverified", False), ("landed", True)] and len(loop.marks) == 1


def test_two_agreeing_looks_write_the_bit_and_a_disagreeing_strict_look_writes_unverified(tmp_path):
    for yes in (True, False):
        d = tmp_path / str(yes)
        d.mkdir()
        judge = Judge(lambda q: landed(q) if yes or q["schema"] is not CHECK else {"yes": False, "object": "a cannon"})
        loop, ptr = Loop(d, 1, chain(d), judge, FACTORS), Ptr(chain(d))
        loop.yes[0].add((1, 0))
        st = []
        for t in range(1, 150):
            run(loop, t + 1, ptr=ptr, air=range(50, 54), t0=t)
            st += [(i, back) for i, back in loop.marks]
            outcome_log(d, None, [(int(i), "attempt_ok", ATTEMPT_OK, t, int(back)) for i, back in loop.marks])
            loop.marks.clear()
        r = events(d)
        assert [q["kind"] for q in judge.asked] == ["attempt", "attempt"] and [q["mid"] for q in judge.asked][1] == judge.asked[0]["mid"] + ":s"
        assert [(x["verdict"], x["refuse"], x["success"], x["wins"], x["answer"]["landed"], x["second"]["yes"]) for x in r] == [("landed", [], True, 1, True, True) if yes else ("unverified", ["strict"], False, 0, True, False)]
        ok = [x for x in map(json.loads, open(d / "events.jsonl")) if x["kind"] == "attempt_ok"]
        assert len(st) == len(ok) == int(yes) and all(x["tick"] == 50 + SHOTS[3] for x in ok)


def test_a_look_at_a_candidate_does_not_spend_the_bodys_budget_at_the_confirmed_goal(tmp_path):
    judge = Judge(lambda q: landed(q) if "base" in q["mid"] or True else None)
    loop, ptr = Loop(tmp_path, 1, chain(tmp_path), judge, FACTORS), Ptr(chain(tmp_path))
    run(loop, 30, ptr=ptr)
    assert [a["kind"] for a in judge.asked] == ["identify"]
    run(loop, 120, ptr=ptr, air=range(50, 54), t0=30)
    assert [a["kind"] for a in judge.asked] == ["identify", "attempt", "attempt"] and [x["why"] for x in events(tmp_path)] == ["arrive", "landing"]


class Seen:
    def __init__(self, v):
        self.v, self.calls = np.asarray(v, np.float32), []

    def __call__(self, frames, boxes):
        self.calls.append([list(b) for b in boxes])
        return np.repeat(self.v[None], len(boxes), 0)


def proto(thr=0.5, fthr=0.6):
    from couch.perception.prototype import Prototype
    e0 = np.eye(8, dtype=np.float32)[0]
    return Prototype(e0[None], np.zeros(8), grid=e0[None], gmu=np.zeros(8), thr=thr, fthr=fthr, gfloor=0.5, ctx=0.1)


def test_a_candidate_below_the_prototype_threshold_gets_no_judge_look_and_one_above_gets_one_per_remembered_view(tmp_path):
    for above in (False, True):
        d = tmp_path / str(above)
        d.mkdir()
        judge = Judge(landed)
        loop, ptr = Loop(d, 1, chain(d), judge, FACTORS, proto=proto()), Ptr(chain(d))
        loop.look = Seen(np.eye(8)[0] if above else np.eye(8)[1])
        run(loop, 40, ptr=ptr)
        assert loop.look.calls[0] == [[160.0, 100.0, 30.0, 50.0]] and len(loop.look.calls) == 4
        assert [a["kind"] for a in judge.asked] == (["identify"] if above else []) and (loop.counts["proto_no"] > 0) != above
        if above:
            assert events(d)[0]["identity"] is True and len(loop.mem) == 1
            loop.reset(0, "left")
            run(loop, 80, ptr=ptr, t0=40, post=[3, 3, 160, 100, 30, 50, 0, 0, 0, 0.3, 1])
            assert [a["kind"] for a in judge.asked] == ["identify"] and loop.counts["memory_yes"] > 0


def test_the_finder_offers_the_target_where_the_detector_has_no_box_and_entities_track_it(tmp_path):
    from couch.perception.entities import Entities
    loop, ptr = Loop(tmp_path, 1, chain(tmp_path), Judge(landed), FACTORS, proto=proto()), Ptr(chain(tmp_path))
    loop.look = Seen(np.eye(8)[0])
    g = np.zeros((1, 300, 8), np.float32)
    g[0, :, 1] = 1
    g[0, 6 * 20 + 13, :2] = (1, 0)
    e = scene((200.0, 130.0), post=False)
    loop.step(1, e, np.array([[200.0, 130.0, 1, 1, 0]], np.float32), FRAME[None], [JPG], TOK[None], np.zeros(1, bool), np.zeros(1, bool), ptr, np.zeros(1), np.ones(1, bool), patches=g)
    assert [(i, eid) for i, eid, _, _ in loop.found] == [(0, 3)] * 1 and loop.found[0][2][:2] == [13 * 16 + 8, 6 * 16 + 8] and loop.found[0][3] >= 0.6
    loop.step(2, e, np.array([[200.0, 130.0, 1, 1, 0]], np.float32), FRAME[None], [JPG], TOK[None], np.zeros(1, bool), np.zeros(1, bool), ptr, np.zeros(1), np.ones(1, bool), patches=g)
    assert len(loop.found) == 1
    loop.look = Seen(np.eye(8)[1])
    loop.found.clear()
    loop.step(30, e, np.array([[200.0, 130.0, 1, 1, 0]], np.float32), FRAME[None], [JPG], TOK[None], np.zeros(1, bool), np.zeros(1, bool), ptr, np.zeros(1), np.ones(1, bool), patches=g)
    assert not loop.found

    class NoDet:
        def __call__(self, frames):
            return np.zeros((len(frames), 4, 3), np.float32), np.zeros((len(frames), 4, 4), np.float32)
    ros = [{"id": 1, "phrase": "small man", "kind": "avatar"}, {"id": 2, "phrase": "biter", "kind": "enemy"}, {"id": 3, "phrase": "tall post", "kind": "object"}]
    ents = Entities(ros, 1, "cpu", det=NoDet(), sync=True)
    p = torch.from_numpy(np.random.default_rng(0).normal(0, 1, (1, 15, 20, 64))).float()
    ents.step(FRAME[None], p)
    ents.offer(0, 3, [216.0, 104.0, 8.0, 16.0], 0.7)
    out = ents.step(FRAME[None], p)
    k = np.flatnonzero(out[0, :, 0] == 3)
    assert len(k) == 1 and np.allclose(out[0, k[0], 2:6], [216.0, 104.0, 8.0, 16.0]) and np.isclose(out[0, k[0], 9], 0.7) and ents.stats["det_lag"] == 0


def test_the_marked_frame_is_the_first_shot_that_holds_the_track_with_that_ticks_own_box(tmp_path):
    judge = Judge(landed)
    loop, ptr = Loop(tmp_path, 1, chain(tmp_path), judge, FACTORS), Ptr(chain(tmp_path))
    born = 20
    for t in range(1, 50):
        e = scene((200.0, 130.0), post=t >= born)
        if t >= born:
            e[0, 1, 2], e[0, 1, 8] = 120.0 + 5 * (t - born), t - born
        loop.step(t, e, np.array([[200.0, 130.0, 1, 1, 0]], np.float32), FRAME[None], [JPG], TOK[None], np.zeros(1, bool), np.zeros(1, bool), ptr, np.zeros(1), np.ones(1, bool))
    q = judge.asked[0]
    r = events(tmp_path)[0]
    claim = r["ticks"][0] + 6
    assert claim == born + 1 and r["mark"] == 3 and r["box0"][0] == 120.0 + 5 * (claim - born)
    assert (q["frames"][2] == [255, 0, 255]).all(-1).any() and not (q["frames"][0] == [255, 0, 255]).all(-1).any()
    assert "In frame 3 a magenta rectangle" in q["text"] and "{mark}" not in q["text"] and "the quadrant of frame 3" in q["text"]


def test_a_coached_body_that_confirms_the_objective_yields_the_coach_goal_to_the_objectives_waypoint(tmp_path):
    from couch.agent.chain import ChainPointer
    for k in (0, 1):
        d = tmp_path / str(k)
        d.mkdir()
        path = chain(d)
        ptr = ChainPointer(path, 1, Proposer(), (240, 320), log=d, buttons=BUTTONS, factors=FACTORS)
        ptr.inside[0], ptr.k[0] = True, k
        ptr.coach({"0": {"goal": {"phrase": "the far fence", "entity": None}}})
        assert ptr.over[0] is not None and ptr.cur(0)["id"].startswith("coach_")
        loop = Loop(d, 1, path, Judge(landed), FACTORS)
        loop.yes[0].add((1, 0))
        outs = run(loop, 20, ptr=ptr)
        notes = [json.loads(x) for x in open(d / "chain.jsonl")]
        assert ptr.over[0] is None and ptr.cur(0) is ptr.wps[1] and ptr.k[0] == 1
        assert [x["why"] for x in notes if x["kind"] == "uncoach"] == ["objective"] and len([x for x in notes if x["kind"] == "skip"]) == 1 - k
        assert all(o is not None and o[0] == "goal" for t, o, _ in outs if t >= 2)


TOWARD = [{"stick": "toward", "tilt": "full", "buttons": ["A"], "ticks": 3}, {"stick": "up", "tilt": "half", "buttons": [], "ticks": 2}, {"stick": "toward", "tilt": "half", "buttons": [], "ticks": 1}]


def fires(tmp):
    return [r for r in map(json.loads, open(tmp / "loop" / "log.jsonl")) if r["kind"] == "fire"] if (tmp / "loop" / "log.jsonl").exists() else []


def test_a_confirmed_target_within_two_avatar_heights_fires_the_waypoints_program_once_per_30_ticks(tmp_path):
    from couch.agent.chain import compiled
    loop, ptr = Loop(tmp_path, 1, chain(tmp_path), Judge(landed), FACTORS), Ptr(chain(tmp_path))
    loop.yes[0].add((1, 0))
    run(loop, 40, ptr=ptr)
    assert [(r["tick"], r["wid"], r["gap"], r["cycles"]) for r in fires(tmp_path)] == [(2, "base", 0.79, 1), (32, "base", 0.79, 1)]
    assert len(ptr.fired) == 2 and all((p == compiled(JUMP, 1, BUTTONS, FACTORS)[0]).all() and k == "fires" for _, p, k in ptr.fired)
    busy = Ptr(chain(tmp_path))
    busy.busy[0] = 10 ** 9
    d = tmp_path / "busy"
    loop = Loop(d, 1, chain(tmp_path), Judge(landed), FACTORS)
    loop.yes[0].add((1, 0))
    run(loop, 40, ptr=busy)
    assert busy.fired == [] and fires(d) == []


def test_no_firing_while_backing_off_airborne_far_or_unconfirmed(tmp_path):
    blind = {"target_visible": False, "landed": False, "miss": "", "evidence_frame": 1, "marked": False, "quadrant": "none"}
    for name, kw, judge, yes in (("back", {}, landed, True), ("air", {"air": range(1, 10)}, landed, True), ("far", {"feet": (300.0, 200.0)}, landed, True), ("unconfirmed", {}, lambda q: blind, False)):
        d = tmp_path / name
        d.mkdir()
        loop, ptr = Loop(d, 1, chain(d), Judge(judge), FACTORS), Ptr(chain(d))
        if yes:
            loop.yes[0].add((1, 0))
        if name == "back":
            loop.threat = lambda i, e, a, prev, c: np.array([260.0, 118.0])
        outs = run(loop, 20, ptr=ptr, **kw)
        got = [r["tick"] for r in fires(d)]
        assert got == ([10] if name == "air" else []), name
        if name == "back":
            assert all(o[0] == "back" for _, o, _ in outs)
        if name == "far":
            assert all(fm is not None for t, _, fm in outs if t >= 2)


def test_a_confirmed_target_near_on_screen_but_half_the_avatars_height_is_far_in_depth_logs_far_and_never_fires_while_one_1_2_tall_fires_with_its_ratio(tmp_path):
    for h in (12.0, 28.8):
        d = tmp_path / str(h)
        d.mkdir()
        loop, ptr = Loop(d, 1, chain(d), Judge(landed), FACTORS), Ptr(chain(d))
        loop.yes[0].add((1, 0))
        run(loop, 250, ptr=ptr, post=[3, 3, 154, 118, 20, h, 0, 0, 0, 0.3, 1])
        far = [(r["env"], r["tick"], r["wid"], r["gap"], r["ratio"]) for r in map(json.loads, open(d / "loop" / "log.jsonl")) if r["kind"] == "far"]
        if h < 24:
            assert far == [(0, t, "base", 1.25, 0.5) for t in (2, 102, 202)] and fires(d) == [] and ptr.fired == []
        else:
            assert far == [] and [(r["tick"], r["gap"], r["ratio"]) for r in fires(d)] == [(t, 1.25, 1.2) for t in range(2, 250, 30)] and len(ptr.fired) == 9


def test_toward_rows_point_at_the_targets_aim_point_and_the_rest_are_unchanged(tmp_path):
    from couch.agent.chain import compiled
    from couch.agent.player import looped
    for name, box, full, half in (("left", [160, 140, 30, 50], 10, 11), ("above", [200, 60, 30, 50], 22, 17)):
        d = tmp_path / name
        d.mkdir()
        loop, ptr = Loop(d, 1, chain(d, jump=TOWARD), Judge(landed), FACTORS), Ptr(chain(d, jump=TOWARD))
        loop.yes[0].add((1, 0))
        outs = run(loop, 5, ptr=ptr, post=[3, 3, *box, 0, 0, 0, 0.3, 1])
        (_, pads, _), = ptr.fired
        assert pads[:, 0].tolist() == [full] * 3 + [17] * 2 + [half] and pads[:3, 1].all() and not pads[3:, 1:].any(), name
        assert (outs[1][2][0, :len(pads)] == pads).all()
    up = compiled(TOWARD, 1, BUTTONS, FACTORS)[0]
    assert up[:, 0].tolist() == [22] * 3 + [17] * 3 and (looped(TOWARD, BUTTONS, FACTORS)[0] == up).all()
    assert looped(TOWARD, BUTTONS, FACTORS, d=(-40.0, -5.0))[0][:, 0].tolist() == [10] * 3 + [17] * 2 + [11]
    assert (family(up, FACTORS)[0, :len(up)] == up).all()


def unconfirms(tmp):
    return [(r["tick"], r["key"], r["why"], r["score"], r["box"], r["was"]) for r in map(json.loads, open(tmp / "loop" / "log.jsonl")) if r["kind"] == "unconfirm"]


def test_a_confirmed_target_whose_box_area_changes_past_2_5x_is_unconfirmed_with_no_goto_or_fire_and_gets_a_fresh_look_while_a_2x_change_stays_confirmed(tmp_path):
    big, grown = [3, 3, 160, 100, 60, 75, 0, 0, 0, 0.3, 1], [3, 3, 160, 100, 42, 71, 0, 0, 0, 0.3, 1]
    for k, t, post in ((0, 22, big), (1, 52, big), (1, 52, grown)):
        d = tmp_path / f"{k}_{post[4]}"
        d.mkdir()
        judge = Judge(lambda q: landed(q) | ({"marked": False} if q["t"] > 21 else {}))
        loop, ptr = Loop(d, 1, chain(d), judge, FACTORS), Ptr(chain(d), k=k)
        run(loop, t, ptr=ptr)
        assert loop.cbox[0] == ({(1, 0): POST[2:6]} if k else {}) and loop.yes[0] == ({(1, 0)} if k else set())
        run(loop, 90, ptr=ptr, post=post, t0=t)
        if post is grown:
            assert unconfirms(d) == [] and (1, 0) in loop.yes[0] and [r["tick"] for r in fires(d)] == [22, 52, 82]
            continue
        assert unconfirms(d) == [(t, [1, 0], "box", None, big[2:6], POST[2:6])]
        assert ptr.got == [] and [r["tick"] for r in fires(d)] == ([22] if k else []) and [a["kind"] for a in judge.asked] == ["identify"] * 2
        assert (1, 0) in loop.no[0] and not loop.yes[0] and loop.counts["unconfirm"] == 1


def test_a_confirmed_practice_object_is_rescored_and_unconfirmed_when_its_prototype_score_drops_below_the_threshold_and_stays_while_it_holds(tmp_path):
    for drop in (False, True):
        d = tmp_path / str(drop)
        d.mkdir()
        judge = Judge(landed)
        loop, ptr = Loop(d, 1, chain(d), judge, FACTORS, proto=proto()), Ptr(chain(d))
        loop.look = Seen(np.eye(8)[0])
        run(loop, 25, ptr=ptr)
        assert (1, 0) in loop.yes[0]
        if drop:
            loop.look = Seen(np.eye(8)[1])
        run(loop, 60, ptr=ptr, t0=25)
        assert unconfirms(d) == ([(31, [1, 0], "proto", 0.0, POST[2:6], POST[2:6])] if drop else [])
        assert ((1, 0) in loop.yes[0]) != drop and [r["tick"] for r in fires(d)] == ([22] if drop else [22, 52]) and len(loop.look.calls) == (3 if drop else 6)
        assert [a["kind"] for a in judge.asked] == ["identify"] and (1, 0) not in loop.no[0]
