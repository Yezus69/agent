import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from couch.configs import load
from couch.learn.imagine import imagine, returns, rollout
from couch.student.heads import ActorHead, Critic, twohot
from couch.student.model import Student


def test_imagined_termination_matches_real():
    reward = torch.tensor([[0.0, 1.0, 100.0], [1.0, 100.0, 100.0], [-0.5, 100.0, 100.0]])
    cont = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
    value = torch.zeros(3, 4)
    value[:, -1] = 1000
    target, weight = returns(reward, cont, value, 0.997, 1.0)
    torch.testing.assert_close(target[:, 0], torch.tensor([0.997, 1.0, -0.5]))
    torch.testing.assert_close(weight, torch.tensor([[1.0, 0.997, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    target, weight = returns(torch.full((1, 12), 0.4), torch.full((1, 12), 0.6), torch.zeros(1, 13), 1, 1)
    torch.testing.assert_close(target[0, 0], torch.tensor(1 - 0.6**12))
    torch.testing.assert_close((weight * 0.4).sum(), target[0, 0])


def test_imagined_lambda_return_bootstraps_min_twin():
    reward, cont = torch.tensor([[1.0, 2.0]]), torch.tensor([[0.5, 0.25]])
    value = torch.minimum(torch.tensor([[9.0, 5.0, 7.0]]), torch.tensor([[2.0, 3.0, 4.0]]))
    target, _ = returns(reward, cont, value, 0.9, 0.8)
    last = 2 + 0.9 * 0.25 * 4
    torch.testing.assert_close(target, torch.tensor([[1 + 0.9 * 0.5 * (0.2 * 3 + 0.8 * last), last]]))


class Dynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def imagine(self, h, z, a):
        return (a[:, :1].float() - 1) * self.scale, z


class Reward(nn.Module):
    def forward(self, x):
        return twohot(x[..., 0]).clamp_min(1e-20).log()


class Toy(nn.Module):
    sample, logprob, entropy, policy = Student.sample, Student.logprob, Student.entropy, Student.policy

    def __init__(self):
        super().__init__()
        self.d_h, self.unimix = 1, 0.01
        self.rssm, self.aux, self.r_l = Dynamics(), nn.Identity(), Reward()
        self.goal, self.d_goal, self.c_phys = nn.Linear(1, 1), nn.Linear(3, 1), nn.Linear(2, 1)
        self.actor = ActorHead([("btn", "tap_hold", 1)], 6, 16, 1, (0, 0, 0))
        self.v1, self.v2 = Critic(6, 16, 1), Critic(6, 16, 1)
        with torch.no_grad():
            self.goal.weight.fill_(1)
            self.goal.bias.zero_()
            self.d_goal.weight.zero_()
            self.d_goal.bias.fill_(-100)
            self.c_phys.weight.zero_()
            self.c_phys.bias.fill_(100)


@pytest.fixture
def example():
    torch.manual_seed(9)
    st = Toy()
    tr = SimpleNamespace(
        student=st,
        v1_ema=copy.deepcopy(st.v1),
        v2_ema=copy.deepcopy(st.v2),
        cfg=load(),
        lc=load()["learn"],
        H_eff=3,
        w_im=1.0,
        gamma=0.997,
        lam=0.95,
        S=1.0,
    )
    d = dict(hz=torch.zeros(32, 2, 2), goal=torch.ones(32, 2, 1), valid=torch.ones(32, 2, dtype=torch.bool))
    d.update({k: torch.zeros(32, 2, 1) for k in ("s_prime", "p", "flags", "pause_mask")})
    d["critic_weight"] = torch.ones(32, 2)
    return tr, d


def test_imagined_gradient_ownership_and_hindsight_weight(example):
    tr, d = example
    for key in ("hz", "s_prime", "p", "goal", "flags"):
        d[key].requires_grad_()
    torch.manual_seed(10)
    loss = imagine(tr, d)
    loss["actor_im"].backward()
    for module in (tr.student.actor, tr.student.goal):
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    for module in (tr.student.rssm, tr.student.d_goal, tr.student.c_phys, tr.student.v1, tr.student.v2):
        assert all(p.grad is None for p in module.parameters())
    assert all(d[k].grad is None for k in ("hz", "s_prime", "p", "goal", "flags"))
    tr.student.zero_grad(set_to_none=True)
    torch.manual_seed(10)
    d["critic_weight"].fill_(0.5)
    half = imagine(tr, d)
    torch.testing.assert_close(half["critic_im"], loss["critic_im"] / 2)
    torch.testing.assert_close(half["actor_im"], loss["actor_im"])
    half["critic_im"].backward()
    for module in (tr.student.v1, tr.student.v2):
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    assert all(p.grad is None for p in tr.student.goal.parameters())
    assert all(p.grad is None for p in tr.student.actor.parameters())
    assert all(p.grad is None for p in tr.v1_ema.parameters())


def test_rollout_uses_current_heads_and_masks_pause(example):
    tr, d = example
    st = tr.student
    st.unimix = 0
    with torch.no_grad():
        st.actor.out.weight.zero_()
        st.actor.out.bias.copy_(torch.tensor([-100.0, -100.0, 100.0]))
    fields = [d[k][:, 0] for k in ("hz", "s_prime", "p", "goal", "flags", "pause_mask")]
    _, action, reward, cont = rollout(st, *fields, 3, 1)
    assert action.eq(2).all() and cont.eq(1).all()
    torch.testing.assert_close(reward[0], torch.tensor([0.0, 1.0, 1.0]), atol=1e-5, rtol=0)
    fields[-1] = torch.ones_like(fields[-1])
    _, action, reward, _ = rollout(st, *fields, 3, 1)
    assert action.eq(0).all()
    torch.testing.assert_close(reward[0], torch.tensor([0.0, -1.0, -1.0]), atol=1e-5, rtol=0)


def test_imagination_learns_action_consequences(example):
    tr, d = example
    st = tr.student
    opt = torch.optim.Adam([*st.actor.parameters(), *st.goal.parameters()], lr=0.01)

    def good_probability():
        x = torch.cat([d["hz"], d["s_prime"], d["p"], st.goal(d["goal"]), d["flags"]], -1)
        return st.actor(x)[0].softmax(-1)[..., 2].mean().item()

    before = good_probability()
    for _ in range(60):
        opt.zero_grad(set_to_none=True)
        imagine(tr, d)["actor_im"].backward()
        opt.step()
    assert good_probability() > max(0.9, before + 0.5)
    d["valid"].zero_()
    assert all(x == 0 for x in imagine(tr, d).values())
