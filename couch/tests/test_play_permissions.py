import numpy as np
import pytest
import torch

from couch.agent import play
from couch.agent.crl import CRL, Prop
from couch.agent.motor import H, Proposer
from couch.agent.chain import ChainPointer
from couch.agent.player import Notebook, Player
from couch.agent.scorer import ROW, XP, Scorer
from couch.tests.test_play_post import BUTTONS, EMPTY, FACT, Env, Eyes, Flow, Foot, Thinker, Tokens


class Dyn:
    factors = FACT
    h0 = torch.nn.Linear(1, 8)

    def rollout(self, tok3, prev, foot3, futs):
        pred = foot3[:, -1, None, None, :2].expand(*futs.shape[:3], 2).clone()
        pred[:, -2] = torch.tensor([250.0, 120.0])
        return pred


class Refresh:
    def __init__(self, kind):
        self.kind, self.marks = kind, []

    def step(self, tick, *args, **kwargs):
        return [(self.kind, 250.0, 120.0, 200)] * 2, [None] * 2, [None] * 2

    def close(self):
        pass


def proposal_scorer(tmp_path):
    model, head = CRL(FACT).eval(), Prop(FACT).eval()
    with torch.no_grad():
        head.out.weight.zero_()
        head.out.bias.fill_(-100)
        head.out.bias[FACT[0] // 2] = 100
        head.out.bias[FACT[0]:FACT[0] + 2] = 100
    return Scorer(2, FACT, BUTTONS, ["A", "B", "Z"], tmp_path, xp=0, model=model, structured=4, ctx=8, prop=1, phead=head)


@pytest.mark.parametrize("kind", ["goal", "back"])
@pytest.mark.parametrize("restricted", [False, True])
def test_loop_preserves_learned_proposal_permissions(tmp_path, monkeypatch, kind, restricted):
    monkeypatch.setattr(play, "Eyes", Eyes)
    env, scorer = Env(tmp_path, 2, 6), proposal_scorer(tmp_path)
    pointer = None
    if restricted:
        goals = [(i, ("goal", 250, 120, ["A"] if i == 0 else [], EMPTY, True, ["target"])) for i in range(2)]
        pointer = Thinker(2, {0: goals}, [])
        pointer.asked[:] = 0
    result = play.drive(env, tmp_path, 1, Tokens(), Foot(), Flow(), Dyn(), pointer=pointer, crl=scorer, loop=Refresh(kind), device="cpu", film=0, samples=16)
    sent = np.stack(env.sent[2:])
    assert scorer.stats["prop_picks"] == 2 * result["ticks"]
    assert (sent[..., 0] == FACT[0] // 2).all()
    assert not sent[..., 3:].any()
    if restricted:
        assert (sent[:, 0, 1] == 1).all()
        assert not sent[:, 0, 2].any()
        assert not sent[:, 1, 1:].any()
    else:
        assert (sent[..., 1:3] == 1).all()


@pytest.mark.parametrize("kind", ["goal", "back"])
def test_backoff_interrupts_program_and_preserves_learned_permissions(tmp_path, monkeypatch, kind):
    monkeypatch.setattr(play, "Eyes", Eyes)
    env, scorer = Env(tmp_path, 2, 6), proposal_scorer(tmp_path)
    program = np.tile([12, 0, 0, 1, 0, 0, 0, 0, 0], (H, 1))
    pointer = Thinker(2, {0: [(i, ("goal", 250, 120, ["A"], EMPTY, True, ["target"])) for i in range(2)],
                          1: [(i, ("program", program, False, ["target"])) for i in range(2)]}, [])
    pointer.asked[:] = 0
    play.drive(env, tmp_path, 1, Tokens(), Foot(), Flow(), Dyn(), pointer=pointer, crl=scorer, loop=Refresh(kind), device="cpu", film=0, samples=16)
    sent = np.stack(env.sent[2:])
    assert (sent[0, :, 1] == 1).all()
    want = [12, 1, 0, 0, 0, 0, 0, 0, 0] if kind == "back" else program[0]
    assert (sent[1:] == want).all()


def test_committed_experiment_has_separate_button_authority(tmp_path, monkeypatch):
    monkeypatch.setattr(play, "Eyes", Eyes)
    env = Env(tmp_path, 2, 6)
    scorer = Scorer(2, FACT, BUTTONS, ["A", "B", "Z"], tmp_path, xp=0, structured=4)
    experiment = torch.tensor([12, 0, 1, 0, 0, 0, 0, 0, 0]).expand(H, -1).clone()
    scorer.rc, scorer.rk[:], scorer.rl[:] = [experiment.clone(), experiment.clone()], XP, H
    pointer = Thinker(2, {0: [(i, ("goal", 250, 120, [], EMPTY, True, ["target"])) for i in range(2)]}, [])
    pointer.asked[:] = 0
    play.drive(env, tmp_path, 1, Tokens(), Foot(), Flow(), Dyn(), pointer=pointer, crl=scorer, loop=Refresh("goal"), device="cpu", film=0, samples=16)
    sent = np.stack(env.sent[2:])
    rows = np.fromfile(tmp_path / "plan.bin", ROW)
    assert (sent == experiment[0].numpy()).all()
    assert not rows["allow"].any()
    assert ((rows["flag"] & XP) != 0).all()


class ButtonDyn(Dyn):
    def __init__(self):
        self.candidates = []

    def rollout(self, tok3, prev, foot3, futs):
        self.candidates.append(futs.clone())
        pred = foot3[:, -1, None, None, :2].expand(*futs.shape[:3], 2).clone()
        pred[..., 0] += 159 * futs[:, :, :1, 1]
        return pred


class PointHead:
    def point(self, tok):
        return torch.tensor([5, 301]), torch.tensor([[319.0, 120.0], [319.0, 120.0]])


@pytest.mark.parametrize("wrapped", [False, True])
def test_distilled_goal_and_edge_submit_buttons_without_experiment_override(tmp_path, monkeypatch, wrapped):
    monkeypatch.setattr(play, "Eyes", Eyes)
    env, dyn, pointer = Env(tmp_path, 2, 6), ButtonDyn(), Proposer(PointHead(), 2)
    if wrapped:
        pointer = ChainPointer(None, 2, pointer, (240, 320), buttons=BUTTONS, factors=FACT)
    try:
        play.drive(env, tmp_path, 1, Tokens(), Foot(), Flow(), dyn, pointer=pointer, device="cpu", film=0, samples=64)
        sent = np.stack(env.sent[2:])
        assert (sent[..., 1] == 1).all()
        assert all(f[..., 1].any() for f in dyn.candidates)
    finally:
        if wrapped:
            pointer.pool.shutdown()


@pytest.mark.parametrize("kind", ["go", "edge"])
@pytest.mark.parametrize("use", [[], ["A"]])
def test_player_explicit_permissions_reach_scored_and_submitted_actions(tmp_path, monkeypatch, kind, use):
    monkeypatch.setattr(play, "Eyes", Eyes)
    player = Player(None, "BRIEF", 2, BUTTONS, FACT, Notebook(tmp_path / "book"))
    action = {"kind": kind, "x": 319, "y": 120, "use": use, "edge": "right", "then": [], "program": [], "cycles": 1}
    goals = [(i, player.decide(i, 0, 0, None, {"action": action, "intents": ["target"]})) for i in range(2)]
    pointer = Thinker(2, {0: goals}, [])
    pointer.asked[:] = 0
    if kind == "go":
        pointer.instant = True
    env, dyn = Env(tmp_path, 2, 6), ButtonDyn()
    play.drive(env, tmp_path, 1, Tokens(), Foot(), Flow(), dyn, pointer=pointer, device="cpu", film=0, samples=64)
    sent = np.stack(env.sent[2:])
    assert (sent[..., 1] == int(bool(use))).all()
    assert not sent[..., 2:].any()
    assert all(not f[..., 2:].any() for f in dyn.candidates)
    if not use:
        assert all(not f[..., 1:].any() for f in dyn.candidates)


class FrameDyn(Dyn):
    def goal(self, tok, foot):
        return torch.zeros(len(tok), 8)

    def init(self, *args):
        return None

    def reach(self, h, psi):
        return None

    def ticks(self, r):
        return torch.tensor(99.0), torch.tensor(1.0)


@pytest.mark.parametrize("act", [(), ("A", "B", "Z")])
def test_act_is_the_planners_own_button_set_for_goals_without_a_use_list(tmp_path, monkeypatch, act):
    from couch.tests.test_play_post import setup
    calls = setup(monkeypatch, tmp_path)
    frame = ("frame", torch.zeros(3, 15, 20, 64, dtype=torch.int8), torch.zeros(3, 5), 100)
    pointer = Thinker(2, {0: [(0, ("goal", 250, 120, None, EMPTY, True, ["target"])), (1, ("goal", 250, 120, ["C_UP"], EMPTY, True, ["target"]))], 10: [(0, frame)]}, [])
    pointer.asked[:] = 0
    play.drive(Env(tmp_path, 2, 20), tmp_path, 1, Tokens(), Foot(), Flow(), FrameDyn(), pointer=pointer, device="cpu", film=0, act=act)
    rows = lambda i, ts: [a[idx.index(i)].tolist() for t, (idx, a) in enumerate(calls) if i in idx and t in ts]
    assert len(calls) >= 16
    assert rows(0, range(10)) == [[not act or b in act for b in BUTTONS]] * 10
    assert rows(1, range(16)) == [[b == "C_UP" for b in BUTTONS]] * 16
    assert rows(0, range(10, 16)) == [[True] * len(BUTTONS)] * 6


class Fire:
    def __init__(self, pads, at):
        self.pads, self.at, self.marks = pads, at, []

    def step(self, tick, ent, foot, frames, jpgs, tok, hurt, dead, ptr, *args, **kwargs):
        runs = [None, None]
        if tick == self.at:
            ptr.program(runs, 0, self.pads, "fires")
        return [("goal", 250.0, 120.0, 200)] * 2, [None] * 2, runs

    def close(self):
        pass


def test_a_loop_firing_runs_the_program_through_the_chain_pointers_program_path(tmp_path, monkeypatch):
    from couch.agent.player import program
    from couch.tests.test_play_post import setup
    setup(monkeypatch, tmp_path)
    pads = program([{"stick": "left", "tilt": "full", "buttons": ["A"], "ticks": 1}, {"stick": "right", "tilt": "half", "buttons": ["Z"], "ticks": 1}, {"stick": "down", "tilt": "full", "buttons": ["B"], "ticks": 2}], BUTTONS, FACT)
    env, pointer = Env(tmp_path, 2, 12), ChainPointer(None, 2, Proposer(PointHead(), 2), (240, 320), buttons=BUTTONS, factors=FACT)
    try:
        res = play.drive(env, tmp_path, 1, Tokens(), Foot(), Flow(), Dyn(), pointer=pointer, device="cpu", film=0, loop=Fire(pads, 3))
    finally:
        pointer.pool.shutdown()
    sent = np.stack(env.sent)
    assert (sent[5:9, 0] == pads).all() and (sent[[4, 9], 0, 0] == 13).all() and not sent[[4, 9], 0, 1:].any()
    assert (sent[2:, 1, 0] == 13).all() and not sent[2:, 1, 1:].any()
    assert res["programs"] == 1 and pointer.counts["fires"] == 1 and pointer.busy[0] == 3 + len(pads) + 2
