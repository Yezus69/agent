from types import SimpleNamespace

import torch

from couch.configs import load
from couch.learn import trainer as training
from couch.learn.trainer import AC_LAB, COLS, SEM_LAB, WIN, WM_LAB, Trainer


def test_imagination_seeds_use_resolved_goals_and_exclude_terminal_masked_suffix(monkeypatch):
    B, T, bi = 2, 6, 4
    tr = Trainer.__new__(Trainer)
    tr.lc, tr.params, tr.device = dict(T=T, burnin=bi), [], torch.device("cpu")
    tr.S, tr.w_im, tr.pending = 1.0, 1.0, {}
    tr.counters = dict(imagined_updates=0, imagined_starts=0)
    tr.plan = lambda *args: (torch.zeros(B, T + 1, 3), torch.zeros(B, T + 1, 1), torch.zeros(B, T + 1))

    def graphed(name, fn, params, d):
        if name == "ac":
            return dict(actor=torch.ones(()), S=torch.ones(()))
        return dict(hz=torch.zeros(B, T + 1, 2), s_prime=torch.zeros(B, T + 1, 3), gctx=d["g_in"])

    tr.graphed = graphed
    win = {k: torch.zeros(B, bi + T + 1, 1) for k in WIN}
    win["a"] = win["a"].long()
    lab = {k: torch.zeros(B, T + 1) for k in set(WM_LAB + SEM_LAB + AC_LAB) | {"mask"}}
    lab["mask"][0, :2] = 1
    for k, t in (("completion", 2), ("life_lost", 3), ("reset", 4)):
        lab[k][0, t] = 1
    lab["completion"][1, 2] = 1
    valid = torch.ones(B, T + 1, dtype=torch.bool)
    valid[1, 3:] = False
    b = dict(
        d=win,
        lab=lab,
        rows=dict(
            {k: torch.zeros(B, T) for k in COLS + ("r_rl",)},
            seg_id=torch.tensor([[0, 0, 0, 1, 2, 3, 3], [0, 0, 0, 1, 1, 1, 1]]),
        ),
        wm_seg_id=torch.zeros(B, T + 1),
        local_valid=valid,
        critic_weight=torch.ones(B, T + 1),
        g=-torch.ones(B, T + 1, 1),
        g_sem=torch.ones(B, T + 1, 1),
        n_loop=1,
    )
    calls = []

    def inspect(trainer, seeds):
        calls.append(seeds)
        assert seeds["goal"] is b["g"]
        assert torch.nonzero(seeds["valid"][:, :T]).tolist() == [[0, 5], [1, 0], [1, 1]]
        return dict(actor_im=torch.ones(()), critic_im=torch.ones(()))

    monkeypatch.setattr(training, "imagine", inspect)
    assert "actor_im" in Trainer.main(tr, b, {})
    assert tr.counters == dict(imagined_updates=1, imagined_starts=3)
    tr.w_im = 0
    assert "actor_im" not in Trainer.main(tr, b, {}) and len(calls) == 1


def test_gate_decision_is_applied_before_snapshot_approval(monkeypatch):
    tr = Trainer.__new__(Trainer)
    tr.cfg = load()
    tr.lc = tr.cfg["learn"]
    tr.lc["imagination"]["every"] = tr.cfg["anchors"]["check_every_updates"] = 1
    tr.step, tr.w_im, tr.H_eff, tr.skill_probe_t, tr.recovery = 0, 0.0, 0, 0, None
    tr.lambda_prior = 1.0
    tr.replay, tr.metrics, tr.counters, tr.pending = [], {}, {}, {}
    tr.S, tr.S_H, tr.stream, tr.batch = 1.0, 1.0, None, {"sentinel": True}
    tr.sample, tr.h2d = lambda: {"sentinel": True}, lambda x: x
    tr.pool = SimpleNamespace(submit=lambda fn: SimpleNamespace(result=fn))
    tr.device = torch.device("cpu")
    tr.parts, tr.w = lambda _: dict(actor=torch.ones((), requires_grad=True)), dict(actor=1.0)

    def step():
        tr.step += 1
        return {}

    approved = []
    tr.step_groups, tr.evaluate_idm, tr.evaluate = step, lambda: None, lambda: None
    tr.anchor_check = lambda: approved.append(
        (tr.step, tr.H_eff, tr.w_im, tr.lambda_prior, tr.metrics["qh_calibrated"])
    )
    decisions = iter([dict(H_eff=4, w_im=1.0), dict(H_eff=0, w_im=0.0)])

    def calibrate(trainer):
        trainer.lambda_prior = 0.5 if trainer.step == 1 else 1.0
        return dict(qh_calibrated=trainer.step == 1)

    monkeypatch.setattr(training.overfit, "measure", lambda _: {})
    monkeypatch.setattr(training.qh, "measure", calibrate)
    monkeypatch.setattr(training.gate, "measure", lambda _: next(decisions))
    Trainer.update(tr)
    Trainer.update(tr)
    assert approved == [(1, 4, 1.0, 0.5, True), (2, 0, 0.0, 1.0, False)]
