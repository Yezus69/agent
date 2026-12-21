import pytest
import torch

from couch.brain.capability_graph import CapabilityGraph
from couch.brain.skill_inventory import SkillInventory


def graph():
    # Two alternative effects at the same observation. Only one enables a further change.
    x = torch.tensor([[0.0], [0.0], [0.0], [1.0], [1.0]])
    y = torch.tensor([[0.0], [1.0], [-1.0], [1.0], [3.0]])[:, None].expand(-1, 2, -1)
    a = torch.tensor([0, 1, 2, 0, 1])
    inv = SkillInventory.fit(x, y, a, n_actions=3, n_skills=3, n_contexts=2)
    return CapabilityGraph.fit(inv, x, y, a), x, y, a


def test_replans_from_actual_consequences_and_retains_request(tmp_path):
    g, x, y, a = graph()
    # Only requests for observed states can be valued.
    positive = (g.contexts[:, 0] > 0).float()
    v = torch.stack((positive, 1 - positive))
    p = g.plan(x[:2], v, budget=2)
    assert p.effect[0] > 0 and p.effect[1] == 0
    assert p.target[0] > 0
    m = g.new_memory(2)
    failed = g.update(m, x[:2], p.effect, y[[0, 0]])
    assert not failed.any()
    assert not m.tried[1].any()
    assert g.plan(x[:2], v, budget=2, memory=m).reliability[0] < p.reliability[0]
    assert g.plan(x[:2], v, budget=2).reliability[0] == p.reliability[0]
    g.save(tmp_path / "graph.pt")
    loaded = CapabilityGraph.load(tmp_path / "graph.pt")
    assert torch.equal(loaded.plan(x[:2], v, budget=2).effect, p.effect)
    with pytest.raises(ValueError):
        CapabilityGraph.fit(g.inventory, x, y, a.roll(1))


def test_no_reward_for_uncontrollable_observation_or_no_evidence():
    g, x, y, a = graph()
    assert not g.plan(x, torch.zeros(len(g.contexts)), budget=8).effect.any()
    same = torch.zeros_like(a)
    inv = SkillInventory.fit(x, y, same, n_actions=3, n_skills=3, n_contexts=2)
    empty = CapabilityGraph.fit(inv, x, y, same)
    assert not empty.lift.any()


def test_reach_a_goal_through_an_enabling_effect():
    pre = torch.tensor([[0.0], [0.0], [1.0], [1.0], [3.0], [3.0]])
    post = torch.tensor([0.0, 1.0, 1.0, 3.0, 3.0, 3.0])[:, None, None].expand(-1, 2, 1)
    actions = torch.tensor([0, 1, 0, 1, 0, 1])
    inv = SkillInventory.fit(pre, post, actions, n_actions=2, n_skills=2, n_contexts=3)
    model = CapabilityGraph.fit(inv, pre, post, actions)
    v = (model.contexts[:, 0] == 3).float()
    assert model.plan(pre[:1], v, budget=1).effect.item() == 0
    assert model.plan(pre[:1], v, budget=2).target.item() == pytest.approx(1)
    memory = model.new_memory(1)
    result = model.plan(pre[:1], v, budget=2)
    assert model.update(memory, pre[:1], result.effect, post[1:2]).item()
    assert model.plan(pre[2:3], v, budget=1, memory=memory).target.item() == pytest.approx(3)


def test_equal_outcomes_never_invoke_a_skill():
    g, _, _, _ = graph()
    # Regression for imprecise float32 destination probabilities on real replay.
    g.destination.mul_(1 + torch.finfo(torch.float32).eps)
    assert g.lift.any()
    values = torch.tensor([3.5, -1.2])[:, None].expand(2, len(g.contexts))
    plan = g.plan(g.contexts, values, budget=8)
    assert not plan.effect.any()
    assert not plan.scores.any()
