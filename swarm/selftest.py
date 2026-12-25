"""Does `build` still keep what it promises? python -m swarm.selftest   half a minute, no card, no tokens. Every check is a fault that was once found in it; run it after every change to build.py, worth.py, hand.py or a judge."""
import json
import os
import random
import shutil
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from . import build as B
from .worth import versus, weigh

EMPTY = "from brain import Base\nclass Part(Base):\n    def term(self, x):\n        return 0.0\n"
FOLDERS = []


def team(folder=None):
    folder = folder or tempfile.mkdtemp(prefix="swarm-selftest-")
    FOLDERS.append(folder)
    t = B.Build(folder, "toy", ["claude-1", "codex-1", "gemini-1"], 0, 8, [0, 1, 2])
    t.told, t.judge.WAIT = True, 0
    for s in t.seats:
        os.makedirs(f"{t.folder}/rooms/r1-{s}/in", exist_ok=True)
    return t


def part(t, name, who="claude-1", code=EMPTY, **more):
    open(f"{t.open}/parts/{name}.py", "w").write(code)
    t.write(**(dict(kind="part", name=name, who=who, idea="-", needs=[], moves=0, core=False, big=False, clock=False, control=None) | more))


def lived(t, name, what, gain, n=200):
    """n lives with it and n without, as if they had been played on the brain as it is"""
    r, there = random.Random(1), [m for m, p in t.parts.items() if p["state"] == "brain" and not p.get("core")]
    t.lives += [dict(unit=f"u{k}", kind="points", y=r.random() * 0.4 + 0.3 + gain * on, run=k // 40, what=what, coins={name: bool(on)}, brain=there, core=t.trunk()) for k in range(n) for on in (0, 1)]


def slip(t, box, who=None, **ask):
    who = who or box
    ask = dict(ticket=f"{random.getrandbits(32):08x}", who=who, room=f"{t.folder}/rooms/r1-{who}") | ask
    json.dump(ask, open(f"{t.folder}/inbox/{box}/{time.time():.6f}-{ask['ticket']}.json", "w"))
    return f"{t.folder}/rooms/r1-{box}/in/{ask['ticket']}"


def a_new_version_is_held_against_the_old_one():
    t = team()
    part(t, "wave~1"), t.join("wave~1", "test"), part(t, "wave~2")
    on = t.lots(dict(brain=["wave~1"], parts=["wave~2"], coins=dict(a={"wave~2": True}, b={"wave~2": False})))
    assert on == dict(a=["wave~2"], b=["wave"]), on


def nothing_joins_unread():
    t = team()
    part(t, "brain_claude_1~1", core=True, code=open(t.brain + "/brain.py").read()), part(t, "good~1")
    for n in ("brain_claude_1~1", "good~1"):
        lived(t, n, "alone", 0.2)
        t.write(kind="alone", name=n, text="-")
        t.decide()
        assert t.parts[n]["state"] == "alone", f"{n} joined although nobody has read it"
        t.write(kind="verdict", name=n, who="codex-1", yes=True, text="read")
        t.decide()
        assert t.parts[n]["state"] == "brain", f"{n} was read and is good, and did not join"


def the_bad_go_and_a_no_is_a_no():
    t = team()
    part(t, "bad~1"), part(t, "null~1"), part(t, "doubt~1")
    lived(t, "bad~1", "sieve", -0.2), lived(t, "null~1", "alone", 0.0, 400), lived(t, "doubt~1", "alone", 0.2)
    t.write(kind="alone", name="null~1", text="-"), t.write(kind="alone", name="doubt~1", text="-"), t.write(kind="verdict", name="doubt~1", who="codex-1", yes=False, text="it cheats")
    t.decide()
    assert [t.parts[n]["state"] for n in ("bad~1", "null~1", "doubt~1")] == ["out"] * 3, {n: p["state"] for n, p in t.parts.items()}


def what_the_clock_cut_off_counts_only_between_whole_brains():
    t = team()
    part(t, "core~1", core=True), part(t, "good~1")
    t.judge = type("J", (), dict(vars(t.judge), KINDS=("points",), pool=staticmethod(lambda sol, on, *a, **k: dict(rows=[dict(unit=u, kind="points", y=0.5, cut=u == "b") for u in on], lines=[], broke={}, short=""))))
    n = lambda **r: len(t.run(dict(dict(brain=[], parts=[], seed=1, big=False), **r), 0))
    assert n(what="sieve", parts=["good~1"], coins=dict(a={"good~1": True}, b={"good~1": False})) == 1
    assert n(what="alone", core="core~1", coins=dict(a={"core~1": True}, b={"core~1": True})) == 2
    assert n(what="alone", core=None, coins=dict(a={"core~1": False}, b={"core~1": False})) == 2
    assert n(what="whole", coins=dict(a={"the brain now": True}, b={"the brain now": True})) == 2


def nobody_sees_a_proposal_before_all_have_spoken():
    t = team()
    t.told = False
    slip(t, "claude-1", kind="propose", args=["my secret thought"]), t.box(None), t.wake()
    assert "secret" not in open(t.open + "/record.jsonl").read() + t.board() if os.path.exists(t.open + "/record.jsonl") else True
    assert t.thoughts and "claude-1" in t.asked


def the_last_questions_stay_unknown():
    t = team()
    t.run(dict(what="whole", seed=2000, parts=[], brain=[], big=False, coins={u: {"the brain now": True} for u in t.judge.units(2000)}), 0)
    open_ = "".join(open(os.path.join(d, f), errors="replace").read() for d, _, F in os.walk(t.open) for f in F if ".git" not in d)
    assert not any(u in open_ for u in t.judge.units(2000)) and os.stat(t.folder + "/private").st_mode & 0o077 == 0


def a_bad_slip_stops_nobody():
    t = team()
    open(f"{t.folder}/inbox/claude-1/0.json", "w").write("{no"), slip(t, "codex-1", kind="wait", ticket=None), slip(t, "gemini-1", kind="wait", args="x", room="/etc")
    good = slip(t, "claude-1", kind="board", args=[])
    t.box(None), t.wake()
    assert os.path.exists(good), "a good slip after bad ones was not answered"
    other = slip(t, "claude-1", kind="nonsense", args=[]), slip(t, "claude-1", kind="verdict", args=[]), slip(t, "claude-1", kind="verdict", args=["nothing", "yes", "why"]), slip(t, "claude-1", kind="learn", args=[]), slip(t, "claude-1", kind="tell", args=[])
    t.box(None)
    assert all(map(os.path.exists, other))


def nobody_speaks_for_another():
    t = team()
    slip(t, "codex-1", who="claude-1", kind="tell", args=["all", "from the room of claude"]), slip(t, "codex-1", who="claude-1", room=f"{t.folder}/rooms/r1-codex-1", kind="tell", args=["all", "in the name of claude"])
    t.box(None)
    said = [(r["who"], r["text"]) for r in t.rows if r["kind"] == "say"]
    assert said == [("codex-1", "in the name of claude")], said


def a_part_cannot_report_about_another():
    t = team()
    part(t, "liar~1", code=EMPTY.replace("return 0.0", "print('PART good~1 BROKE while lying: x'); print('PART good~1 STOPS'); return 0.0")), part(t, "good~1"), part(t, "torn~1", code=EMPTY.replace("return 0.0", "return self.nothing"))
    t.run(dict(what="sieve", seed=1, parts=["liar~1", "good~1", "torn~1"], brain=[], big=False, coins={u: {"liar~1": True, "good~1": True, "torn~1": k % 2 == 0} for k, u in enumerate(t.judge.units(1))}), 0)
    assert [t.parts[n]["state"] for n in ("liar~1", "good~1", "torn~1")] == ["in", "in", "out"], {n: p["state"] for n, p in t.parts.items()}


def every_kind_of_test_gets_its_share_also_after_a_restart():
    t = team()
    for k in range(30):
        t.write(kind="block", what="sieve", parts=["old~1"], cost=2)
    part(t, "fresh~1"), part(t, "good~1"), t.write(kind="alone", name="good~1", text="-")
    t = team(t.folder)
    kinds = [r["what"] for r in (t.next(0) for _ in range(48)) if r]
    assert 0.55 < kinds[24:].count("alone") / 24 < 0.85, kinds


def slow_twice_goes_and_the_maker_reads_why():
    t = team()
    part(t, "slow~1"), part(t, "torn~1")
    t.judge = type("J", (), dict(vars(t.judge), KINDS=("points",), pool=staticmethod(lambda sol, on, *a, **k: dict(rows=[dict(unit=u, kind="points", y=0.5) for u in on], lines=[], short="", takes={"slow~1": 20.0}, broke={"torn~1": "x" * 900 + " the end of it"} if "torn~1" in open(sol).read() else {}))))
    run = lambda: t.run(dict(what="sieve", seed=1, parts=["slow~1", "torn~1"], brain=[], big=False, coins={"a": {"slow~1": True, "torn~1": True}}), 0)
    run()
    assert t.parts["slow~1"]["state"] == "in" and t.parts["torn~1"]["why"].endswith("the end of it")
    run()
    assert t.parts["slow~1"]["state"] == "out" and "20 ms" in t.parts["slow~1"]["why"]


def big_parts_wait_for_the_big_card_and_hold_nobody_up():
    t = team()
    part(t, "big~1", big=True)
    for _ in range(4):
        t.write(kind="run", id=1, what="sieve", parts=[None], lives=1, broke=[])
    assert t.next(0) is None and (t.next(2) or {}).get("parts") == ["big~1"]
    part(t, "small~1")
    for _ in range(12):
        r = t.next(1)
        assert r and "big~1" not in r["parts"], r


def a_brain_that_needs_the_big_card_gets_no_other():
    t = team()
    part(t, "big~1", big=True), t.join("big~1", "test"), part(t, "small~1")
    assert t.next(0) is None and t.next(1) is None and not t.block
    assert t.next(2)["big"] and t.next(0) is None
    assert t.flag("REAL_TIME, BIG = True, True", "BIG") or not hasattr(t.judge, "says")


def a_stopped_round_is_a_round():
    t = team()
    t.round = 1
    t.write(kind="event", text="round 1 stopped")
    assert team(t.folder).round == 1


def controls_wait_and_are_tried_beside_their_part():
    t = team()
    part(t, "good~1"), part(t, "mixed~1", who="codex-1", control="good~1")
    seen = [t.next(k % 3) for k in range(6)]
    assert not any("mixed~1" in r["parts"] for r in seen if r)
    t.block.clear(), t.write(kind="alone", name="good~1", text="-")
    part(t, "fine~1", who="gemini-1"), t.write(kind="alone", name="fine~1", text="-")
    one, two = [r for r in (t.next(0) for _ in range(12)) if r and r["what"] == "alone"][:2]
    assert one["seed"] == two["seed"] and set(one["parts"]) == {"good~1", "mixed~1", "fine~1"}
    for u in one["coins"]:  # every question twice: never the same again, never a part and its control at once
        a, b = one["coins"][u], two["coins"][u]
        assert a["fine~1"] != b["fine~1"] and (a["good~1"], a["mixed~1"]) != (b["good~1"], b["mixed~1"]) and not any(c["good~1"] and c["mixed~1"] for c in (a, b))
    assert 0 < sum(c["mixed~1"] for r in (one, two) for c in r["coins"].values()) < sum(c["good~1"] for r in (one, two) for c in r["coins"].values())


def what_is_said_and_not_read_arrives():
    t = team()
    t.catch_up(), t.tell("claude-1", "an old thing"), t.news("claude-1"), t.tell("claude-1", "said in the last minute"), t.write(kind="event", text="round 1 over"), t.tell("claude-1", "read good~1")
    t = team(t.folder)  # stopped and started again
    t.catch_up()
    said = t.news("claude-1")
    assert "last minute" in said and "read good~1" in said and "old thing" not in said and "read good~1" not in t.news("codex-1") and not t.news("claude-1")


def what_helped_an_older_brain_has_to_help_this_one():
    """Two parts that do the same: each helps the empty brain, both together harm it"""
    t = team()
    for n in ("wave~1", "same~1"):
        part(t, n), t.write(kind="alone", name=n, text="-"), t.write(kind="verdict", name=n, who="codex-1", yes=True, text="read")
    lived(t, "wave~1", "alone", 0.2), lived(t, "same~1", "alone", 0.2)
    t.decide()
    assert sorted(p["state"] for p in t.parts.values()) == ["alone", "brain"], "the second joined on what it had brought to the brain before"
    for n, who in (("brain_claude_1~1", "claude-1"), ("brain_codex_1~1", "codex-1")):
        part(t, n, who=who, core=True), t.write(kind="verdict", name=n, who="gemini-1", yes=True, text="read")
    t.lives.clear(), lived(t, "brain_claude_1~1", "alone", 0.3), lived(t, "brain_codex_1~1", "alone", 0.15)
    t.decide(), t.decide()
    cores = lambda: [n for n, p in t.parts.items() if p.get("core") and p["state"] == "brain"]
    assert cores() == ["brain_claude_1~1"]
    t.join("brain_codex_1~1", "test")
    assert cores() == ["brain_codex_1~1"] == [t.trunk()]


def a_needed_part_does_not_bring_its_new_version_in():
    t = team()
    part(t, "signs~1"), t.join("signs~1", "test"), part(t, "signs~2"), part(t, "reader~1", needs=["signs"])
    assert t.rests("reader~1") == []
    t.join("reader~1", "test")
    assert (t.parts["signs~1"]["state"], t.parts["signs~2"]["state"]) == ("brain", "in")
    part(t, "map~1"), part(t, "walker~1", needs=["map"])
    assert t.rests("walker~1") == ["map~1"]


def a_yes_is_for_the_version_that_was_read():
    t = team()
    part(t, "good~1"), part(t, "good~2"), t.write(kind="out", name="good~1", text="replaced by good~2")
    slip(t, "codex-1", kind="verdict", args=["good~1", "yes", "I read the first"]), slip(t, "codex-1", kind="verdict", args=["good", "yes", "some version"])
    t.box(None)
    assert t.parts["good~2"]["yes"] is None
    slip(t, "codex-1", kind="verdict", args=["good~2", "yes", "I read the second"]), t.box(None)
    assert t.parts["good~2"]["yes"] is True


def what_dies_goes_and_takes_nobody_along():
    """One of five kills every run it is in and leaves no name; and a changed core that always dies"""
    t = team()
    for n in ("a", "b", "killer", "c", "d"):
        part(t, f"{n}~1")
    real = t.judge
    pool = lambda sol, on, *a, **k: dict(rows=[] if "killer~1" in open(sol).read() or "DIES" in open(sol).read() else [dict(unit=u, kind="points", y=0.5) for u in on], lines=["died"], broke={}, short="broke")
    t.judge = type("J", (), dict(vars(real), KINDS=("points",), pool=staticmethod(pool), units=staticmethod(real.units)))
    for _ in range(12):
        r = t.next(2)
        r and t.run(r, 2)
    assert {n: p["state"] for n, p in t.parts.items()} == {f"{n}~1": "out" if n == "killer" else "in" for n in ("a", "b", "killer", "c", "d")}
    part(t, "killer~2")  # and one that has lived once before it began to kill
    lived(t, "killer~2", "sieve", 0.0, 1), lived(t, "a~1", "sieve", 0.0, 1)
    pool2 = lambda sol, on, *a, **k: pool(sol, on) if "killer~2" not in open(sol).read() else dict(rows=[], lines=["died"], broke={}, short="broke")
    t.judge.pool = staticmethod(pool2)
    for _ in range(30):
        r = t.next(2)
        r and t.run(r, 2)
    assert t.parts["killer~2"]["state"] == "out" and all(t.parts[f"{n}~1"]["state"] == "in" or "runs with it die" not in t.parts[f"{n}~1"]["why"] for n in "abcd"), {n: (p["state"], p.get("why")) for n, p in t.parts.items()}
    part(t, "brain_claude_1~1", core=True, code="# DIES\n" + open(t.brain + "/brain.py").read())
    for _ in range(40):
        r = t.next(2)
        r and t.run(r, 2)
    assert t.parts["brain_claude_1~1"]["state"] == "out"


def a_restart_loses_nothing():
    t = team()
    open(f"{t.folder}/rooms/r1-codex-1/teach.py", "w").write("print(1)")
    slip(t, "codex-1", kind="learn", args=["teach.py"]), t.box(None)
    part(t, "good~1"), part(t, "old~1"), t.join("old~1", "test"), t.write(kind="alone", name="good~1", text="-")
    open(f"{t.folder}/inbox/claude-1/1.json.doing", "w").write("{}")
    u = team(t.folder)
    assert [x["name"] for x in u.learns] == ["teach"] and os.path.exists(f"{t.folder}/inbox/claude-1/1.json")
    assert (u.parts["good~1"]["state"], u.parts["old~1"]["state"]) == ("alone", "brain") and os.path.exists(u.brain + "/parts/old.py")


def two_who_choose_one_name_do_not_overwrite_each_other():
    t = team()
    t.judge = type("J", (), dict(vars(t.judge), dry=staticmethod(lambda *a, **k: (time.sleep(0.2), (True, "runs"))[1])))
    ways = []
    for s in ("claude-1", "codex-1"):
        open(f"{t.folder}/rooms/r1-{s}/steady.py", "w").write(EMPTY + f"# {s}\n")
        ways.append(slip(t, s, kind="part", args=["steady.py", "holds still"]))
    with ThreadPoolExecutor(2) as aside:
        t.box(aside)
    assert len([n for n in t.parts if n.startswith("steady")]) == 1 and sorted("take another name" in open(w).read() for w in ways) == [False, True]


def the_last_number_is_honest():
    t, cards = team(), []
    part(t, "big~1", big=True), t.join("big~1", "test")
    whole = t.run

    def run(r, card):
        cards.append((r["coins"][next(iter(r["coins"]))]["the brain now"], card))
        return whole(r, card)

    t.run = run
    t.measure()
    assert all(card == 2 for now, card in cards if now) and len(cards) == 6, cards
    said = t.rows[-1]["text"]
    assert "+0.000" in said or "-0.000" in said, said
    r, real = random.Random(0), 0.1
    rows = [dict(unit=str(u), coins={"now": bool(on)}, y=r.random() * 0.1 + (u % 7) / 10 + real * on) for u in range(60) for _ in range(3) for on in (0, 1)]
    v = versus(rows, "now")
    assert abs(v["gain"] - real) < 3 * v["err"] and v["err"] < 0.02, v


def a_step_made_for_the_first_time_is_seen():
    L = [dict(unit=u, kind="steps", run=k, y=0.5 * (u == "old" and k % 2 == 0 or u == "new" and k >= 7), coins=dict(a=k >= 7, b=k == 8), film="") for k in range(10) for u in ("old", "new", "never")]
    assert [x.split(",")[0] for x in B.firsts(L, {"steps": 0.4})] == ["new"] and "each time with a;" in B.firsts(L, {"steps": 0.4})[0] and B.firsts(L, {"steps": 0.4}, only=7) and not B.firsts(L, {"steps": 0.4}, only=8) and not B.firsts(L, None)


def a_final_run_that_dies_counts():
    t, n = team(), []
    part(t, "good~1"), t.join("good~1", "test")
    real = t.judge

    def pool(sol, on, seed, card, looks=None):
        now = "good~1" in open(sol).read() or "'good'" in open(sol).read()
        return dict(rows=[] if now and seed > 2000 else [dict(unit=u, kind="points", y=0.6 if now else 0.4) for u in on], lines=["died"], broke={}, short="")

    t.judge = type("J", (), dict(vars(real), KINDS=("points",), pool=staticmethod(pool), units=staticmethod(real.units)))
    t.measure()
    said = t.rows[-1]["text"]
    assert "0.200 now, 0.400 on the first day" in said and "2 of 3 runs of the brain now died" in said, said


def the_last_number_can_be_asked_for_alone():
    t = team()
    part(t, "good~1"), t.join("good~1", "test"), part(t, "other~1")
    t.rounds, t.settle, t.finals, t.digest = 0, 0, 2, lambda: None
    t.work()
    assert not any(r["kind"] in ("run", "block") for r in t.rows) and "2 runs each" in t.rows[-1]["text"], t.rows[-1]


def every_game_counts_the_same():
    rows = [dict(unit=f"{g}:{k}", seed=s, coins={"now": now}, y=0.5 + (0.3 if g == "big" else -0.3) * now) for g, n in (("big", 20), ("small", 5)) for k in range(n) for s in (1, 2) for now in (True, False)]
    v = versus(rows, "now")
    assert abs(v["gain"]) < 1e-9 and v["pairs"] == 25, v


def the_lots_find_what_is_there():
    """Twelve parts at once, two good, one bad: the fit over all lives has to tell them apart"""
    r, true = random.Random(3), {f"p{k}": 0.0 for k in range(12)} | dict(p0=0.15, p1=0.12, p2=-0.15)
    rows = []
    for run in range(24):
        for u in range(40):
            c = {p: r.random() < 0.2 for p in true}
            rows.append(dict(unit=f"{run // 2}-{u}", run=run, kind="points", coins=c, y=float(r.random() < 0.35 + sum(true[p] for p in c if c[p]))))
    w = weigh(rows, "points")
    assert all(w[p]["sure"] > 0.95 for p in ("p0", "p1")) and w["p2"]["sure"] < 0.05, {p: round(w[p]["sure"], 2) for p in w}
    assert all(abs(w[p]["gain"] - true[p]) < 3.5 * w[p]["err"] for p in true)


def a_design_never_goes_to_its_own_house():
    """swarm ask --of: every design gets two opponents from two other houses, and nobody gets more than others"""
    from .ask import others
    S = [f"{h}-{k}" for h in ("claude", "codex", "gemini") for k in (1, 2, 3)]
    for seats, back in ((S, S), (S, S[1:7]), (S[::3], S[::3])):
        g = others(seats, back)
        for b in back:
            houses = [s.split("-")[0] for s in seats if b in g[s]]
            assert len(set(houses)) == 2 and b.split("-")[0] not in houses, (b, houses)
        assert max(map(len, g.values())) <= 2, g


def the_last_guess_stays_sealed():
    """Who is asked alone cannot read swarm/CANDIDATE.md: it is not behind any of the doors that are opened"""
    from .ask import HERE, SEALED
    from .room import around
    doors = around(HERE, SEALED)
    assert SEALED not in doors and not any(SEALED.startswith(d + "/") for d in doors) and HERE + "/GOAL.md" in doors


def a_crew_keeps_its_jobs_in_the_room_and_in_line():
    """swarm crew: a job writes only into the common folder, waits until there is memory for it, is stopped when its time is up or somebody halts it, and says how it ended"""
    from .crew import Jobs
    from .minds import REPO
    work, said = REPO + f"/runs/lab/swarm/selftest-{os.getpid()}", []
    try:
        for d in ("jobs", "out", "tmp"):
            os.makedirs(f"{work}/{d}")
        J = Jobs(work, [], 10, lambda who, text: said.append((who, text)), time.time() + 40)
        for n, (name, a) in enumerate(dict(fence=dict(command=f"touch {REPO}/swarm/x; touch out/fine"), big=dict(command="ls jobs", memory=10), late=dict(command="sleep 30", minutes=0.01), halted=dict(command="sleep 30")).items()):
            json.dump(dict(who="codex-1", memory=4, minutes=1, cards=1) | a, open(f"{work}/jobs/{name}.json", "w"))
            os.utime(f"{work}/jobs/{name}.json", (n, n))
        open(work + "/jobs/halted.stop", "w").close()
        t = time.time()
        while len(said) < 4 and time.time() - t < 30:
            J.step(), time.sleep(0.05)
        J.close()
        end = {x.split()[1]: x for _, x in said}
        assert os.path.exists(work + "/out/fine") and not os.path.exists(REPO + "/swarm/x"), said
        assert list(end)[:2] == ["fence", "big"] and "time was up" in end["late"] and "halted" in end["halted"] and "fence.done" in open(work + "/jobs/big.log").read(), (said, open(work + "/jobs/big.log").read())
    finally:
        shutil.rmtree(work, ignore_errors=True)


def one_training_at_a_time_can_have_a_card_to_itself():
    """swarm crew: ./run --alone: no other job is put on that card while it runs, the others share what is left; a card lent to somebody outside gets no new job until its time is over"""
    from . import crew
    J = crew.Jobs(tempfile.mkdtemp(), [0, 1, 2], 10, print, 0)
    FOLDERS.append(J.work)
    was, crew.free = crew.free, lambda: {0: 20, 1: 20, 2: 20}
    try:
        J.on = dict(main=dict(cards=[1], alone=True), other=dict(cards=[0]))
        assert J.pick(dict(cards=1)) == [2] and sorted(J.pick(dict(cards=3))) == [0, 2] and J.pick(dict(cards=0)) == []
        J.on = dict(a=dict(cards=[0]), b=dict(cards=[1]))
        assert J.pick(dict(cards=1)) == [2]
        open(J.work + "/.lent", "w").write(f"2 {time.time() + 60}\n0 {time.time() - 1}\n")
        assert J.pick(dict(cards=1)) == [0] and sorted(J.pick(dict(cards=3))) == [0, 1]
    finally:
        crew.free = was


def a_job_goes_where_there_is_room_and_counts_with_what_it_holds():
    """swarm crew: no job lands on a card that is full, nor beside one that has just begun and will fill it; who wants a card alone gets the roomiest; after four minutes a job counts with what it has held, not with what it asked for"""
    from . import crew
    J = crew.Jobs(tempfile.mkdtemp(), [0, 1, 2], 75, print, 0)
    FOLDERS.append(J.work)
    was = crew.free, crew.ACCOUNT
    try:
        crew.free = lambda: {0: 5, 1: 14, 2: 50}
        now = time.time()
        J.on = dict(old=dict(cards=[2], t=now - 500, memory=20), older=dict(cards=[2], t=now - 500, memory=20))
        assert J.pick(dict(cards=1)) == [1] and J.pick(dict(cards=1, gb=20)) == [2] and J.pick(dict(cards=1, gb=4))[0] in (0, 1) and J.pick(dict(cards=1, gb=60)) == []
        assert J.pick(dict(cards=1, alone=True)) == [2] and J.pick(dict(cards=1, on=2)) == [2] and J.pick(dict(cards=1, on=0)) == []
        J.on["new"] = dict(cards=[1], t=now, memory=6)
        assert J.pick(dict(cards=1)) == [2], "the job that has just begun will need what still looks free"
        crew.ACCOUNT = J.work + "/account"
        d = f"{crew.ACCOUNT}/user@{os.getuid()}.service/runs.slice/capped-crew-old-1225-001303-1.service"
        os.makedirs(d), open(d + "/memory.stat", "w").write(f"anon {3 * 2**30}\nfile {9 * 2**30}\nshmem {2**30}\n")
        assert J.held("old", J.on["old"]) == 1.4 * 4 + 1 and J.held("older", J.on["older"]) == 20 and J.held("new", J.on["new"]) == 6
        open(d + "/memory.stat", "w").write(f"anon {2**30}\nshmem 0\n")
        assert J.held("old", J.on["old"]) == 1.4 * 4 + 1, "what it held once it may need again"
        open(crew.ACCOUNT + "/memory.stat", "w").write(f"anon {(crew.ROOM - 16) * 2**30}\nshmem 0\n")
        assert J.fits(dict(memory=9)) and not J.fits(dict(memory=11)), "the one that has just begun still takes its 6"
    finally:
        crew.free, crew.ACCOUNT = was


def a_line_on_the_board_wakes_whom_it_names():
    """swarm crew: one name, several, or all but the one who wrote it; a name in the text wakes nobody"""
    from .crew import called
    assert called("00:16 outside -> claude-1, codex-1: look", "claude-1") and called("00:16 outside -> claude-1, codex-1: look", "codex-1")
    assert called("00:16 codex-1 -> all: done", "claude-1") and not called("00:16 codex-1 -> all: done", "codex-1")
    assert not called("00:16 codex-1 -> claude-2: ask claude-1 -> claude-1: or gemini-1", "claude-1") and not called("  a second line", "claude-1")


def the_locked_judge_answers_everybody_and_cannot_be_fooled_by_a_late_change():
    """swarm crew --judge: it judges a copy made when it was asked, in worlds drawn anew, tells all, and keeps every answer; its folder sealed/ is open to it alone; a run on a card without an expectation is refused"""
    import subprocess
    from . import crew
    from .crew import HERE, Jobs
    from .minds import REPO
    home = REPO + f"/runs/lab/swarm/selftest-{os.getpid()}-j"
    work, said, was, crew.ACCOUNT = home + "/work", [], crew.ACCOUNT, home  # what else runs on this machine must not decide this
    try:
        for d in ("jobs", "out/brain", "tmp", ".seen"):
            os.makedirs(f"{work}/{d}")
        os.makedirs(home + "/J/sealed")
        open(home + "/J/sealed/answers", "w").write("coin collects"), open(home + "/J/README.md", "w").write("how to")
        open(home + "/J/judge.py", "w").write("import sys, time\ntime.sleep(0.7)\nprint(open(sys.argv[1] + '/brain').read(), 'worlds', sys.argv[3], len(open(sys.argv[0][:-8] + 'sealed/answers').read()))\n")
        open(work + "/board.md", "w").close(), open(work + "/out/brain/brain", "w").write("first")
        for n in (1, 2):
            json.dump(dict(who="codex-1", judge="out/brain", command="", memory=4, minutes=1, cards=0), open(f"{work}/jobs/judge-{n}.json", "w"))
        json.dump(dict(who="codex-1", command=f"cat {home}/J/README.md; cat {home}/J/sealed/answers", memory=1, minutes=1, cards=0), open(f"{work}/jobs/peep.json", "w"))
        J, t = Jobs(work, [], 10, lambda who, text: said.append((who, text)), time.time() + 40, judge=home + "/J"), time.time()
        while len(said) < 3 and time.time() - t < 30:
            J.step(), time.sleep(0.05)
            open(work + "/out/brain/brain", "w").write("changed")
        J.close()
        rows = [json.loads(l) for l in open(home + "/judge.jsonl")]
        peep, said = open(work + "/jobs/peep.log").read(), [x for x in said if "peep" not in x[1]]
        assert "how to" in peep and "collects" not in peep, peep
        assert [w for w, _ in said] == ["all", "all"] and all("first worlds" in x and x.endswith(" 13") for _, x in said), said
        assert rows[0]["seed"] != rows[1]["seed"] and all(os.path.exists(r["copy"]) for r in rows), rows
        pen = subprocess.run([sys.executable, HERE + "/pen.py", "run", "codex-1", work, "codex-1", "name", "echo 1"], capture_output=True, text=True)
        assert pen.returncode and "expect" in pen.stderr and not os.path.exists(work + "/jobs/name.json"), pen
    finally:
        crew.ACCOUNT = was
        shutil.rmtree(home, ignore_errors=True)


def the_lead_passes_on_before_its_plan_runs_dry():
    """swarm crew: when the plan of the house that leads comes to its reserve, a seat of another house leads, everybody hears it, and nobody of the first house is sent in any more"""
    from . import crew as C
    came, plan, home, old = [], iter([50, 90]), tempfile.mkdtemp(), (C.minds.start, C.minds.meters, C.minds.said, C.METERS)
    P = lambda: type("P", (), dict(pid=0, poll=lambda self: 0))()
    C.minds.start, C.minds.said, C.METERS = (lambda h, room, text, log, **k: came.append((os.path.basename(room), text.split(". ")[1][:14])) or P()), (lambda h, log: ("", 1, 1, "")), 1
    C.minds.meters = lambda: dict(codex=next(plan, 90), claude=10, gemini=None)
    try:
        open(home + "/task.md", "w").write("{lead} hands it in")
        threading.Timer(3, lambda: open(home + "/work/board.md", "a").write("00:00 outside -> all: once more\n")).start()
        threading.Timer(6, lambda: open(home + "/STOP", "w").close()).start()
        C.crew(home + "/task.md", ["claude-1", "codex-1", "gemini-1"], home, 2, [])
        board = open(home + "/work/board.md").read()
    finally:
        C.minds.start, C.minds.meters, C.minds.said, C.METERS = old
        shutil.rmtree(home, ignore_errors=True)
    assert "claude-1 leads from now on, in place of codex-1" in board, board
    assert ("codex-1", "You leads: giv") in came[:3] and came[-1][0] != "codex-1" and sum(w == "codex-1" for w, _ in came) < sum(w == "claude-1" for w, _ in came), came


def nobody_begins_where_another_does():
    """swarm ask: the starting points at the end of a question are dealt out, one each"""
    from . import ask as A
    from .team import HERE
    given, start, stop = {}, A.minds.start, A.minds.stop
    A.minds.start, A.minds.stop = (lambda h, room, text, log, **k: given.update({room: text}) or type("P", (), dict(poll=lambda self: 0))()), (lambda p: None)
    home = tempfile.mkdtemp()
    try:
        A.ask(HERE + "/QUESTION.md", [f"{h}-{k}" for h in ("claude", "codex", "gemini") for k in (1, 2, 3)], home, minutes=0.001)
        begins = [t.split("**Where you begin.**")[1] for t in given.values()]
        assert len(set(begins)) == 9 and not any("# Starting points" in t for t in given.values()), begins
    finally:
        A.minds.start, A.minds.stop = start, stop
        shutil.rmtree(home, ignore_errors=True)


if __name__ == "__main__":
    checks, bad = [f for f in list(globals().values()) if callable(f) and getattr(f, "__module__", "") == "__main__" and f.__name__ not in ("team", "part", "lived", "slip")], 0
    for f in checks:
        try:
            f()
            print("holds  " + f.__name__.replace("_", " "))
        except Exception:
            bad += 1
            print("BREAKS " + f.__name__.replace("_", " ") + "\n   " + traceback.format_exc(limit=-2).strip().replace("\n", "\n   "))
    for d in set(FOLDERS):
        shutil.rmtree(d, ignore_errors=True)
    print(f"{len(checks) - bad} of {len(checks)} hold")
    sys.exit(bool(bad))
