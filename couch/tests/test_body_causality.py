import numpy as np
import pytest
import torch

from couch.agent import body, play
from couch.agent.motor import Dyn
from couch.tests.test_body import FACT, Eyes, Hud, Tokens, Words, make, synth
from couch.tests.test_play_learner import Env


def inputs():
    torch.manual_seed(137)
    dyn, heads = Dyn(FACT).eval(), body.Heads().eval()
    heads.C = body.MLP(body.NX, len(body.CONS), zero=False).eval()
    return dyn, heads, torch.zeros(2, 256), torch.zeros(2, body.K, 20, len(FACT), dtype=torch.long)


def check_boundaries(features):
    dyn, heads, h0, pads = inputs()
    early = [i for i, name in enumerate(body.CONS) if name.endswith("10")]
    late = [i for i in range(len(body.CONS)) if i not in early]
    with torch.no_grad():
        before = heads.consequences(features(dyn, h0, pads))
        for end, columns in ((10, early), (20, late)):
            later = pads.clone()
            later[..., end - 1:, 1] = 1
            after = heads.consequences(features(dyn, h0, later))
            assert torch.equal(before[..., columns], after[..., columns])
            earlier = pads.clone()
            earlier[..., end - 2, 1] = 1
            changed = heads.consequences(features(dyn, h0, earlier))
            assert (before[..., columns] - changed[..., columns]).abs().max() > 1e-6


def test_outcome_cannot_read_pads_sent_at_or_after_its_frame():
    check_boundaries(body.consequence_features)


@pytest.mark.parametrize("cutoffs", [(20, 20), (10, 20)])
def test_falsifier_detects_legacy_future_shortcut_and_same_tick_leak(cutoffs):
    def broken(dyn, h0, pads):
        return torch.stack([body.feat(dyn, h0, pads[..., :end, :]) for end in cutoffs], -2)

    with pytest.raises(AssertionError):
        check_boundaries(broken)


def test_full_candidate_summary_is_unchanged():
    _, _, _, pads = inputs()
    pads[..., 0] = torch.randint(0, FACT[0], pads.shape[:-1])
    pads[..., 1:] = torch.randint(0, 2, pads[..., 1:].shape)
    stick = pads[..., 0]
    x = torch.cat([torch.stack([(stick % 5 - 2).float() / 2, (stick // 5 - 2).float() / 2], -1), pads[..., 1:].float()], -1)
    torch.testing.assert_close(body.summary(pads, FACT), x.unflatten(-2, (4, 5)).mean(-2).flatten(-2), rtol=0, atol=0)


def test_production_loop_observes_and_labels_before_send_and_stages_choices(tmp_path, monkeypatch):
    monkeypatch.setattr(play, "Eyes", Eyes)
    a, _ = make(tmp_path, n=1, think=False)
    events, decisions = [], []
    observe, label, decide = a.observe, a.label, a.decide

    def observed(*args):
        events.append((a.t, "observe"))
        return observe(*args)

    def labelled(t):
        events.append((t, "label"))
        return label(t)

    def decided(idx, t, prev, new):
        decide(idx, t, prev, new)
        decisions.append((t, new.copy()))

    class OrderedEnv(Env):
        def send(self, pads):
            if self.sent:
                events.append((a.t - 1, "send"))
            super().send(pads)

    a.observe, a.label, a.decide = observed, labelled, decided
    env = OrderedEnv(tmp_path, 1, 27)
    play.live(env, tmp_path, 1, Tokens(), a, Hud(), film=0, device="cpu")
    assert events == [(t, kind) for t in range(26) for kind in ("observe", "label", "send")]
    assert len(decisions) >= 2
    for t, chosen in decisions:
        np.testing.assert_array_equal(env.sent[t + 2], chosen)


def test_training_heldout_and_candidate_scores_share_the_temporal_boundary(tmp_path, monkeypatch):
    monkeypatch.setattr(body, "CAPACITY", 512)
    a, _ = make(tmp_path, n=8, learn=True, think=False, words=Words(), dev="cpu")
    handles = []
    try:
        synth(a, 400)
        v = a.data[:a.ndata]
        v["h0"] = 0
        v["exe"][:, :9] = 0
        v["futs"][:, :, :9] = 0
        v["y"], v["did"], v["gmask"] = -1, -1, False
        captured = []
        handles.append(a.live.C.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach().clone())))
        assert a.update()
        x = captured[-1]
        torch.testing.assert_close(x[:, 0], x[:1, 0].expand_as(x[:, 0]), rtol=0, atol=0)
        assert (x[:, 1] - x[:1, 1]).abs().max() > 1e-3
        a.live.C = body.MLP(body.NX, len(body.CONS), zero=False).eval()
        a.live.eval()
        ev = v[:32].copy()
        ev["cons"] = np.nan
        ev["cons"][:, body.CONS.index("air10")] = np.arange(len(ev)) % 2
        changed = ev.copy()
        changed["exe"][:, 9:, 1] = 1 - changed["exe"][:, 9:, 1]
        changed["futs"][:, :, 9:, 1] = 1 - changed["futs"][:, :, 9:, 1]
        with torch.no_grad():
            assert a.heldout(a.live, ev)["C"] == a.heldout(a.live, changed)["C"]
            np.testing.assert_array_equal(a.scores(a.live, ev)["air"], a.scores(a.live, changed)["air"])
    finally:
        for handle in handles:
            handle.remove()
        a.disk.shutdown(wait=True)
