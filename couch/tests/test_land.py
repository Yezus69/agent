import numpy as np
import torch
import torch.nn as nn

from couch.agent import land

F = [25, 2, 2, 2, 2, 2, 2, 2, 2]
W = 8


class Dyn(nn.Module):
    def __init__(self):
        super().__init__()
        self.factors, self.gru = F, nn.GRU(sum(F), W, batch_first=True)

    def init(self, tok3, prev, foot3):
        return torch.zeros(len(tok3), W)


class Foot:
    def __call__(self, tok3, img=None):
        n = len(tok3)
        return torch.cat([torch.zeros(n, 2), torch.ones(n, 2), torch.zeros(n, 1)], 1)


class Flow:
    def carry(self, px, a, b, prev):
        return px, torch.ones(px.shape[:2])


class Pointer:
    def __call__(self, t, idle, free=None):
        return [None] * len(idle)

    def drop(self, i):
        pass


def make(n=4, keep=1.0, learn=True):
    a = land.Lander(Dyn(), Foot(), Flow(), None, n, F, "cpu", samples=4, land=land.Head(w=W, hid=16), keep=keep, learn=learn)
    a.pointer = Pointer()
    return a


def tick(a, first=None):
    a.observe(torch.randint(-50, 50, (a.n, 15, 20, 64), dtype=torch.int8), None, None, None, np.zeros(a.n, bool) if first is None else first)
    a.act(None, None, None, None)


def test_each_state_is_labelled_by_successes_in_its_chunk_window():
    a = make()
    a.outcome(0, 50, True)
    a.outcome(3, 60, True)
    a.outcome(1, 55, False)
    for _ in range(203):
        tick(a)
    assert len(a.pos) == 22
    assert sum(y for _, y in a.evals) == 22 and len(a.evals) == 101
    assert a.negs == 3 * 101 - 22 == len(a.neg)


def test_a_reset_drops_the_states_whose_chunk_crosses_it():
    a = make()
    for k in range(203):
        tick(a, first=np.array([False, k == 70, False, False]))
    assert a.negs == 3 * 101 - 21


def test_frozen_arm_stores_nothing():
    a = make(learn=False)
    a.outcome(0, 50, True)
    for _ in range(203):
        tick(a)
    assert a.negs == 0 and a.pos == [] and a.evals == []


def test_update_learns_a_learnable_outcome_and_stays_calibrated():
    a = make()
    g = torch.Generator().manual_seed(0)
    a.pos = [(torch.randn(3 * W, generator=g) + 1).half() for _ in range(50)]
    a.neg.extend((torch.randn(3 * W, generator=g) - 1).half() for _ in range(500))
    a.negs = 500
    for _ in range(400):
        assert a.update()
    with torch.no_grad():
        pp = torch.sigmoid(a.land(torch.randn(200, 3 * W, generator=g) + 1))
        pn = torch.sigmoid(a.land(torch.randn(2000, 3 * W, generator=g) - 1))
    assert land.auc(torch.cat([pp, pn]).numpy(), [True] * 200 + [False] * 2000) > 0.95


def test_without_a_signal_the_estimate_converges_to_the_true_rate_not_the_batch_mix():
    a = make()
    g = torch.Generator().manual_seed(1)
    a.pos = [torch.randn(3 * W, generator=g).half() for _ in range(50)]
    a.neg.extend(torch.randn(3 * W, generator=g).half() for _ in range(500))
    a.negs = 500
    for _ in range(600):
        a.update()
    with torch.no_grad():
        p = torch.sigmoid(a.land(torch.randn(1000, 3 * W, generator=g))).mean()
    assert abs(float(p) - 50 / 550) < 0.04


def test_the_bonus_moves_the_choice_only_when_the_head_discriminates(monkeypatch):
    a = make(n=1)
    a.h0 = torch.zeros(1, W)
    monkeypatch.setattr(land, "pooled", lambda dyn, h0, futs: futs[..., 1].float().sum(-1, keepdim=True).expand(-1, -1, 3 * W))
    futs = torch.zeros(1, 4, 20, len(F), dtype=torch.long)
    futs[0, 2, :10, 1] = 1
    d = torch.zeros(1, 4)
    flat = land.Score(a).cost([0], None, None, None, futs, d.clone(), None)
    assert float(flat.max() - flat.min()) == 0.0
    a.land = lambda z: z[..., 0] - 3.0
    assert int(land.Score(a).cost([0], None, None, None, futs, d.clone(), None).argmin()) == 2


def test_a_learning_arm_starts_its_trainer_thread_and_stops_it():
    a = make()
    a.start()
    assert a.thread is not None and a.thread.is_alive()
    a.stop()
    assert not a.thread.is_alive()
    frozen = make(learn=False)
    frozen.start()
    assert frozen.thread is None


def test_the_chunk_head_reads_the_rollout_states_it_would_have_recomputed():
    from couch.agent.motor import Dyn
    torch.manual_seed(0)
    dyn = Dyn(F).eval()
    B, S = 2, 5
    tok3 = torch.randint(-60, 60, (B, 3, 15, 20, 64), dtype=torch.int8)
    prev = torch.randint(0, 2, (B, 2, len(F)))
    foot3 = torch.rand(B, 3, 5) * 100
    futs = torch.randint(0, 2, (B, S, 20, len(F)))
    dyn.rollout(tok3, prev, foot3, futs)
    with torch.no_grad():
        h0 = dyn.init(tok3, torch.cat([land.onehot(prev[:, 0], F), land.onehot(prev[:, 1], F)], -1), foot3)
        a, b = land.pooled(dyn, dyn.last[1], futs, dyn.last[2]), land.pooled(dyn, h0, futs)
    assert dyn.last[0] is futs and torch.allclose(a, b, atol=1e-5)
