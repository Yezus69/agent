from pathlib import Path

import numpy as np
import pytest
import torch

from couch.adapter.sm64 import stick_xy
from couch.agent.one import STICK, fit_state
from couch.agent.steer_goal import fit_token_goal, token_goal_scores
from scripts.one import load_net


@torch.no_grad()
def test_native_token_goal_reload_refit_and_legacy():
    plan = Path(__file__).resolve().parents[2] / "runs/lab/Astra/20261117/plan"
    files = [plan / "learn1/learn/net_rl.pt", plan / "action_effect/rct.npz",
             plan / "action_effect/token_goal/indices.npy", plan / "action_effect/token_goal/tokens.npy"]
    if not all(path.is_file() for path in files):
        pytest.skip("requires recorded One token maps and their original controller observations")
    net, checkpoint = load_net(files[0], "cpu")
    index = np.load(files[2])
    raw = np.load(files[3], mmap_mode="r")
    with np.load(files[1]) as data:
        active = data["assignment"] < STICK
        rows = np.flatnonzero((data["actor"][active] == 0) & (index[:, 2:4] >= 0).all(1))[:24]
        h = torch.tensor(data["h"][active][rows]).float()
        eff = torch.tensor(data["ef_network"][active][rows]).float().flatten(1)
        acts = torch.tensor(data["assignment"][active][rows])
    start, goal = (torch.from_numpy(raw[index[rows, k]]) for k in (2, 3))
    destination = net.gemb(goal)
    policy, original = net.act(h, eff), net.gout(h, destination)
    assert torch.equal(net.gout(h, destination, current_tokens=start, goal_tokens=goal), original)

    vectors = torch.tensor([stick_xy(i) for i in range(STICK)])
    fit_token_goal(net, start, goal, acts, vectors)
    weights = {k: v.clone() for k, v in net.state_dict().items() if k.startswith("steer_grid_")}
    corrected = net.gout(h, destination, current_tokens=start, goal_tokens=goal)
    assert torch.equal(corrected[:, STICK:], original[:, STICK:])
    assert torch.equal(net.gout(h, destination), original) and torch.equal(net.act(h, eff), policy)
    assert torch.equal(corrected[:, :STICK], token_goal_scores(net, start, goal))
    assert not torch.equal(corrected[:, :STICK], token_goal_scores(net, start, goal.roll(1, 0)))
    with pytest.raises(ValueError, match="both current and goal"):
        net.gout(h, destination, current_tokens=start)
    with pytest.raises(ValueError, match="outside the controller range"):
        fit_token_goal(net, start, goal, acts + STICK, vectors)
    fit_token_goal(net, start, goal, acts, vectors)
    assert all(torch.equal(t, net.state_dict()[k]) for k, t in weights.items())
    partial = dict(checkpoint["net"], **weights)
    del partial["steer_grid_actions"]
    assert "steer_grid_actions" in fit_state(net, partial)[1]
    assert not fit_state(net, checkpoint["net"])[1] and not net.steer_grid_count
    assert torch.equal(net.gout(h, destination, current_tokens=start, goal_tokens=goal), original)

@torch.no_grad()
def test_frozen_grid_goal_depends_on_proposal_and_uses_only_the_desired_picture(tmp_path):
    from types import SimpleNamespace
    from couch.agent.one import CHUNK
    from couch.agent.steer_goal import imagined_tokens
    from scripts.one import Steering

    lab = Path(__file__).resolve().parents[2] / "runs/lab/Astra/20261117/plan/action_effect"
    checkpoint = lab / "token_goal/native/command.pt"
    if not checkpoint.is_file():
        pytest.skip("requires the frozen own-play image-goal fit")
    net, _ = load_net(checkpoint, "cpu")
    with np.load(lab / "rct.npz") as r:
        take = np.flatnonzero((r["actor"] == 2) & (r["assignment"] < STICK))[:5]
        h = torch.from_numpy(r["h"][take]).float()
        e = torch.from_numpy(r["e0"][take]).float()
        past = r["prior_pad"][take, -1].copy()
        proposal = past.copy()
        proposal[:, 0] = r["assignment"][take]
        rows = np.searchsorted(np.flatnonzero(r["assignment"] < STICK), take)
    ids = np.load(lab / "token_goal/indices.npy")[rows, 2]
    tokens = torch.from_numpy(np.load(lab / "token_goal/tokens.npy", mmap_mode="r")[ids])
    args = SimpleNamespace(frozen=True, plan="off", rl_pool="", envs=len(ids), seed=24, steer_trials="")
    control = Steering(args, net, torch.device("cpu"), tmp_path, grid_ticks=6 * CHUNK)
    life = np.zeros(len(h), int)
    control.lid[:] = life
    light = np.ones(len(h), bool)
    pad = proposal.copy()
    control.step(0, net, None, e, h, None, life, light, past, pad, ~light, light.copy(),
                 life.copy(), executed=past, tokens=tokens)
    expected = imagined_tokens(net, h, torch.from_numpy(proposal), 6 * CHUNK)
    torch.testing.assert_close(control.grid_goal, expected)
    np.testing.assert_array_equal(pad[:, 0], token_goal_scores(net, tokens, expected, e).argmax(1).numpy())
    np.testing.assert_array_equal(pad[:, 1:], proposal[:, 1:])
    saved = control.grid_goal.clone()
    alternate = proposal.copy()
    alternate[:, 0] = (alternate[:, 0] + 1) % STICK
    control.step(CHUNK, net, None, e, h, None, life, light, pad, alternate, ~light,
                 light.copy(), life.copy(), executed=pad, tokens=tokens)
    torch.testing.assert_close(control.grid_goal, saved)
