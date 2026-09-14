import json
import math

import pytest
import torch
from torch import nn

from couch.learn.plasticity import _rank, layers, observe, recycle, reset_heads
from couch.student.heads import ActorHead, Critic


def setup():
    student = nn.Module()
    student.actor = ActorHead([("stick", "grid", 5), ("button", "tap_hold", 2)], 4, 4, 2, (0, -4, -4))
    student.v1, student.v2, student.goal = Critic(4, 4, 2, 5), Critic(4, 4, 2, 5), nn.Linear(4, 4)
    opt = {
        "ACTOR": torch.optim.AdamW([*student.actor.parameters(), *student.goal.parameters()], amsgrad=True),
        "CRITIC": torch.optim.AdamW([*student.v1.parameters(), *student.v2.parameters()], amsgrad=True),
    }
    for optimizer in opt.values():
        for group in optimizer.param_groups:
            for p in group["params"]:
                optimizer.state[p] = dict(
                    step=torch.tensor(11.0),
                    exp_avg=torch.ones_like(p),
                    exp_avg_sq=torch.full_like(p, 2),
                    max_exp_avg_sq=torch.full_like(p, 3),
                )
    return student, opt


def snapshot(student, opt):
    return (
        {p: (p.clone(), id(p), p.data_ptr()) for p in student.parameters()},
        {p: {k: v.clone() for k, v in state.items()} for o in opt.values() for p, state in o.state.items()},
    )


def verify(student, opt, before, changes):
    parameters, states = before
    for p in student.parameters():
        old, identity, pointer = parameters[p]
        assert id(p) == identity and p.data_ptr() == pointer
        changed = changes.get(p, torch.zeros_like(p, dtype=torch.bool))
        assert torch.equal(p[~changed], old[~changed])
        state = next(o.state[p] for o in opt.values() if p in o.state)
        assert torch.equal(state["step"], states[p]["step"])
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            assert torch.equal(state[key][~changed], states[p][key][~changed])
            assert not state[key][changed].any()


def test_observe_zero_layers_are_dormant():
    student, opt = setup()
    with torch.no_grad():
        for p in student.parameters():
            p.zero_()
    before = snapshot(student, opt)
    masks, metrics = observe(student, torch.zeros(3, 4, requires_grad=True), 0.01)
    assert set(masks) == set(layers(student)) == {f"{head}.{i}" for head in ("actor", "v1", "v2") for i in (0, 3)}
    assert all(mask.all() and not mask.requires_grad for mask in masks.values())
    assert metrics == dict(
        plasticity_dormant=1.0,
        plasticity_rank=0.0,
        plasticity_layers={name: 1.0 for name in masks},
        plasticity_samples=3,
    )
    json.dumps(metrics, allow_nan=False)
    verify(student, opt, before, {})


def test_observe_measures_activations_after_normalization():
    student, _ = setup()
    with torch.no_grad():
        for incoming, norm, _ in layers(student).values():
            incoming.weight.zero_()
            incoming.bias.fill_(1)
            norm.weight.fill_(1)
        student.actor.trunk[2].weight[1] = 0
    masks, metrics = observe(student, torch.zeros(5, 4), 0.01)
    assert masks["actor.0"].tolist() == [False, True, False, False]
    assert sum(int(mask.sum()) for mask in masks.values()) == 1
    assert metrics["plasticity_dormant"] == 1 / 24
    assert metrics["plasticity_rank"] == pytest.approx(1, abs=1e-5)
    assert all(not module._forward_hooks for module in student.modules())


@pytest.mark.parametrize("head", ["actor", "v1", "v2"])
def test_nonfinite_activation_does_not_enter_svd(head, monkeypatch):
    student, _ = setup()
    incoming = layers(student)[f"{head}.0"][0]
    with torch.no_grad():
        incoming.weight[0].fill_(float("nan"))

    def fail(x):
        pytest.fail("SVD must not run after a nonfinite activation")

    monkeypatch.setattr(torch.linalg, "svdvals", fail)
    masks, metrics = observe(student, torch.ones(5, 4), 0.01)
    assert math.isnan(metrics["plasticity_rank"])
    assert metrics["plasticity_samples"] == 5
    assert all(mask.dtype == torch.bool for mask in masks.values())
    assert math.isnan(_rank(torch.tensor([[float("inf")]])))
    assert math.isnan(_rank(torch.tensor([[float("nan")]])))


@pytest.mark.parametrize("scale", [1e-20, 1.0, 1e20])
def test_effective_rank_uses_normalized_singular_values(scale):
    spectrum = torch.tensor([4.0, 2.0, 1.0, 0.0], dtype=torch.float64)
    expected = math.exp(-sum(p * math.log(p) for p in (4 / 7, 2 / 7, 1 / 7)))
    assert _rank(torch.diag(spectrum) * scale) == pytest.approx(expected, rel=1e-6)
    assert _rank(torch.zeros(3, 4)) == 0


def test_recycle_is_local_and_preserves_adjacent_outgoing_zeros():
    student, opt = setup()
    masks = {"actor.0": torch.tensor([False, True, False, False]), "actor.3": torch.tensor([False, False, True, False])}
    masks["v1.0"] = torch.tensor([True, False, False, False])
    before, changes = snapshot(student, opt), {}
    for name, mask in masks.items():
        incoming, norm, outgoing = layers(student)[name]
        for p in (incoming.weight, incoming.bias, norm.weight):
            changes.setdefault(p, torch.zeros_like(p, dtype=torch.bool))[mask] = True
        changes.setdefault(outgoing.weight, torch.zeros_like(outgoing.weight, dtype=torch.bool))[:, mask] = True
    assert recycle(student, opt, masks) == 3
    verify(student, opt, before, changes)
    for name, mask in masks.items():
        incoming, norm, outgoing = layers(student)[name]
        assert incoming.weight[mask].abs().max() <= incoming.in_features**-0.5
        assert not incoming.bias[mask].any() and (norm.weight[mask] == 1).all()
        assert not outgoing.weight[:, mask].any()
    assert student.actor.trunk[3].weight[2, 1] == 0


def test_reset_last_two_linears_restores_head_initialization_only():
    student, opt = setup()
    actor_bias = student.actor.out.bias.detach().clone()
    with torch.no_grad():
        for p in student.parameters():
            p.fill_(7)
    before, changes = snapshot(student, opt), {}
    for head in (student.actor.trunk, student.v1, student.v2):
        for module in (head[3], head[5]):
            changes.update({p: torch.ones_like(p, dtype=torch.bool) for p in module.parameters()})
    for output in (student.actor.out, student.v1[-1], student.v2[-1]):
        changes.update({p: torch.ones_like(p, dtype=torch.bool) for p in output.parameters()})
    assert reset_heads(student, opt, 2, actor_bias) == 6
    verify(student, opt, before, changes)
    assert torch.equal(student.actor.out.bias, actor_bias)
    assert not student.v1[-1].bias.any() and not student.v2[-1].bias.any()
    for head in (student.actor.trunk, student.v1, student.v2):
        assert head[3].weight.abs().max() <= 0.5 and head[3].bias.abs().max() <= 0.5
        assert (head[5].weight == 1).all()
    for output in (student.actor.out, student.v1[-1], student.v2[-1]):
        assert 0.003 < output.weight.std() < 0.02


def test_empty_interventions_leave_weights_and_moments_unchanged():
    student, opt = setup()
    before = snapshot(student, opt)
    assert recycle(student, opt, {}) == 0
    assert reset_heads(student, opt, 0, student.actor.out.bias) == 0
    verify(student, opt, before, {})
    with pytest.raises(ValueError, match="last_layers"):
        reset_heads(student, opt, -1, student.actor.out.bias)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_captured_actor_reads_recycled_and_reset_parameters():
    with torch.cuda.device(0):
        student, _ = setup()
        student.to("cuda:0")
        actor_bias = student.actor.out.bias.clone()
        x = torch.randn(8, 4, device="cuda:0")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                student.actor(x)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = torch.cat(student.actor(x), -1)
        graph.replay()
        before = output.clone()
        mask = torch.tensor([False, True, False, False], device="cuda:0")
        assert recycle(student, {}, {"actor.0": mask, "actor.3": mask}) == 2
        graph.replay()
        assert torch.equal(output, torch.cat(student.actor(x), -1))
        assert not torch.equal(output, before)
        assert reset_heads(student, {}, 2, actor_bias) == 6
        graph.replay()
        assert torch.equal(output, torch.cat(student.actor(x), -1))
