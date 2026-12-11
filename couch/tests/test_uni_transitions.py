from types import SimpleNamespace

import numpy as np
import torch

from couch.brain.uni import UniNet, trainer


class _Env:
    n = 1

    def __init__(self):
        self.pads = []

    def initial_frames(self):
        return np.full((1, 1, 1, 3), len(self.pads), dtype=np.uint8)

    def step(self, pad):
        self.pads.append(pad[0].copy())
        return self.initial_frames()

    def dones(self):
        return np.array([len(self.pads) in (8, 24)])


def _eye(frames, first=None):
    t = int(frames[0, 0, 0, 0])
    p = torch.full((1, 1, 768), t, dtype=torch.float16)
    depth = torch.zeros(1, 15, 20)
    return dict(
        p=p, dp=torch.zeros_like(p) if first is None or first[0] else torch.ones_like(p),
        cls=p[:, 0], depth_map=depth[:, None].expand(-1, 4, -1, -1), depth_n=depth, depth_raw=depth,
        is_fade=np.array([False]), sim4=np.array([0.96]), depth_mot=np.ones(1),
    )


def _outcome(frames, obs, first):
    return dict(prog_pos=frames[:, 0, 0, 0], obj_pos=[0], hurt=[0], dead=[False], text_box=[False])


class _Policy(UniNet):
    def __init__(self, n_buttons, n_stick, **kwargs):
        super().__init__(n_buttons, n_stick, ch=8, h_dim=8, z_dim=4)

    def encode_wm_target(self, cls, p, mean):
        return cls[:, :self.wm_tgt_dim]

    def forward(self, p, dp, cls, depth, h, **kwargs):
        return dict(
            h_next=h + 1, stick_logits=self.stick_head(h), hold_logit=h[:, 0] * 0,
            btn_logits=torch.full((1, 1), 100.0), v_ext=torch.zeros(1), v_int=torch.zeros(1),
        )


def test_rollout_observes_next_frame_and_executed_pad(monkeypatch, tmp_path):
    env = _Env()
    monkeypatch.setattr(trainer, "time", SimpleNamespace(perf_counter=lambda: len(env.pads) / 10))
    monkeypatch.setattr(trainer, "TriEye", lambda *a, **kw: SimpleNamespace(step=_eye, encode_static=_eye))
    monkeypatch.setattr(trainer, "UniNet", _Policy)
    actor, world = {}, {}

    def policy_loss(net, ema, roll, allowed, **kwargs):
        t = int(roll["p"][0, 0, 0, 0])
        actor[t] = roll
        return net.btn_head.bias.sum() * 0, None, {}

    def world_loss(net, h, cells, btns, dz, rewards, valid):
        if torch.is_grad_enabled():
            world[len(env.pads) // 16] = (btns[0, :, 0], rewards[0], valid[0])
        return 0, torch.zeros_like(rewards), {}

    monkeypatch.setattr(trainer, "compute_awr_rl_loss", policy_loss)
    monkeypatch.setattr(trainer, "compute_wm_loss", world_loss)
    learner = trainer.UniTrainer(env, tmp_path, ("A",), [True], _outcome, "", torch.device("cpu"), babble_ticks=0)
    assert learner.run(minutes=33 / 600)["updates"] == 2

    for i, t in enumerate((0, 16), start=1):
        roll = actor[t]
        done, returns, dp = roll["done"][0], roll["ret_ext"][0], roll["dp"][0, :, 0, 0]
        buttons, rewards, valid = world[i]
        expected = torch.arange(t + 1, t + 17).float()
        expected[7] = 0
        torch.testing.assert_close(rewards, expected)
        assert done.nonzero().flatten().tolist() == [7]
        assert returns[7] == 0 and returns[-1] == t + 16
        assert dp[8] == 0 and dp[0] == int(t > 0)
        assert not valid[5:8].any() and valid[8]
        sent = np.stack(env.pads[t:t + 16])[:, 1]
        assert sent[8:14].tolist() == [1, 1, 1, 1, 0, 1]
        np.testing.assert_array_equal(buttons, sent)
        # The policy always presses. Every release was forced and must be masked from PPO.
        np.testing.assert_array_equal(roll["btn_free"][0, :, 0], sent)


def test_forced_buttons_have_no_policy_gradient():
    net = UniNet(n_buttons=2, n_stick=2, ch=8, h_dim=8, z_dim=4)
    roll = dict(
        p=torch.zeros(2, 1, 300, 768), dp=torch.zeros(2, 1, 300, 768),
        cls=torch.zeros(2, 1, 768), dep=torch.zeros(2, 1, 4, 15, 20),
        prev_act=torch.zeros(2, 1, 4), cell=torch.zeros(2, 1), held=torch.zeros(2, 1),
        can_hold=torch.zeros(2, 1), btn=torch.ones(2, 1, 2), old_lp_move=torch.zeros(2, 1),
        old_lp_btn=torch.zeros(2, 1, 2), btn_free=torch.tensor([[[False, True]], [[False, False]]]),
        adv=torch.tensor([[1.0], [-1.0]]), ret_ext=torch.zeros(2, 1), ret_int=torch.zeros(2, 1),
        done=torch.zeros(2, 1), beta=torch.zeros(2, 1), h0=torch.zeros(2, 8),
    )
    loss, _, _ = trainer.compute_awr_rl_loss(net, None, roll, torch.ones(2, dtype=torch.bool))
    loss.backward()
    grad = net.btn_head.bias.grad
    assert grad[0] == 0 and grad[1] < 0
