from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from couch.agent.one import STICK, fit_state
from couch.agent.steer import fit_native_intent


def test_invalid_fit_and_unmarked_refit_leave_native_actor_untouched():
    head = nn.Linear(3, STICK + 7)
    net = SimpleNamespace(pi=nn.Sequential(nn.Linear(4, 3), nn.GELU(), head), eff=nn.Linear(56, 3),
                          intent_stick=torch.zeros(3, STICK, 4), intent_folded=torch.tensor(False))
    hidden, history = torch.zeros(2, 4), torch.zeros(2, 56)
    goals, gate, table = torch.zeros(2, 2), torch.ones(2), torch.zeros(STICK, 2)
    weight, bias = head.weight.clone(), head.bias.clone()
    for args, error in [
        ((hidden, history[:, :-1], goals, gate, table), "button_histories"),
        ((hidden, history, goals, gate, table.T), "stick_outcomes"),
        ((hidden, history, goals, gate * 2, table), "support_gate"),
        ((hidden, history, goals, gate * 0, table), "automatic scale"),
        ((hidden, history, goals + torch.nan, gate, table), "finite"),
    ]:
        with pytest.raises(ValueError, match=error):
            fit_native_intent(net, *args)
    assert not net.intent_stick.any()
    net.intent_stick[0, 0, 0] = 1
    with pytest.raises(ValueError, match="previous_delta"):
        fit_native_intent(net, hidden, history, goals, gate, table)
    with pytest.raises(ValueError, match="previous_delta"):
        fit_native_intent(net, hidden, history, goals, gate, table, previous_delta=torch.zeros(STICK))
    assert net.intent_stick.count_nonzero() == 1
    assert net.intent_stick[0, 0, 0] == 1
    assert torch.equal(head.weight, weight) and torch.equal(head.bias, bias)


def test_recorded_goal_refit_preserves_intervening_policy_updates_and_retries(tmp_path):
    from scripts.one import load_net

    lab = Path(__file__).resolve().parents[2] / "runs/lab"
    corpus = lab / "Astra/20261117/king"
    states = corpus / "vision/long_path/certified.npz"
    motor = corpus / "intent/visual_motor.npz"
    checkpoints = [lab / f"J1-follow/20261117/g{i}/learn/net_rl.pt" for i in (5, 6)]
    if not all(p.is_file() for p in [states, motor, *checkpoints]):
        pytest.skip("requires archived One play and its two native policy checkpoints")
    with np.load(states) as data:
        h = torch.from_numpy(data["h"][:, 0].copy()).float()
        history = torch.from_numpy(data["pad"][:, 2:10, 1:].copy()).flatten(1).float()
        goals = torch.from_numpy(data["bearing"].copy()).float()
        scores = data["meta"][:, 5]
        gate = torch.from_numpy((scores >= np.median(scores)).astype(np.float32))
    with np.load(motor) as data:
        outcomes = torch.from_numpy(data["expected"].copy())
    goals[:, 1].neg_()
    net, source = load_net(checkpoints[1], "cpu")
    native, _ = load_net(checkpoints[1], "cpu")
    old = torch.load(checkpoints[0], map_location="cpu", mmap=True, weights_only=False)["net"]
    fit_native_intent(net, h, history, goals, gate, outcomes, scale=2)
    assert net.intent_folded
    assert not torch.equal(source["net"]["pi.2.weight"], old["pi.2.weight"])
    with torch.no_grad():
        for name in ("pi.0.weight", "pi.2.weight", "pi.2.bias", "eff.weight", "fast_b"):
            recorded_update = source["net"][name] - old[name]
            net.get_parameter(name).add_(recorded_update)
            native.get_parameter(name).add_(recorded_update)
    checkpoint = tmp_path / "conditioned.pt"
    torch.save({"cfg": net.cfg, "net": net.state_dict(), "opt": "keep"}, checkpoint)
    net, reloaded = load_net(checkpoint, "cpu")
    assert net.intent_folded and reloaded["opt"] == "keep"
    goal_two = goals.roll(1, dims=0)
    assert not torch.equal(goals, goal_two)
    before_goal_change = net.pi[2].weight.clone()
    fit_native_intent(native, h, history, goal_two, gate, outcomes, scale=2)
    fit_native_intent(net, h, history, goal_two, gate, outcomes, scale=2)
    assert not torch.equal(net.pi[2].weight[:STICK], before_goal_change[:STICK])
    assert torch.equal(net.pi[2].weight[STICK:], before_goal_change[STICK:])
    torch.testing.assert_close(net.pi[2].weight, native.pi[2].weight, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(net.pi[2].bias, native.pi[2].bias, atol=1e-6, rtol=1e-6)
    assert torch.equal(net.intent_stick, native.intent_stick)
    before = [t.clone() for t in (net.pi[2].weight, net.pi[2].bias, net.intent_stick)]
    fit_native_intent(net, h, history, goal_two, gate, outcomes, scale=2)
    assert all(torch.equal(a, b) for a, b in zip(before, (net.pi[2].weight, net.pi[2].bias, net.intent_stick),
                                                  strict=True))
    legacy = net.state_dict()
    del legacy["intent_folded"]
    torch.save({"cfg": net.cfg, "net": legacy, "opt": "keep"}, checkpoint)
    migrated, legacy_checkpoint = load_net(checkpoint, "cpu")
    assert not migrated.intent_folded and legacy_checkpoint["opt"] == "keep"
    with pytest.raises(ValueError, match="previous_delta"):
        fit_native_intent(migrated, h, history, goal_two, gate, outcomes, scale=2)
    fit_native_intent(migrated, h, history, goal_two, gate, outcomes, scale=2, previous_delta=-net.intent_stick[0])
    assert migrated.intent_folded and torch.equal(migrated.pi[2].weight, net.pi[2].weight)
    _, bad = fit_state(migrated, source["net"])
    assert not bad and not migrated.intent_folded and not migrated.intent_stick.any()


def test_screen_effect_accumulates_recorded_actions_and_preserves_actor():
    from couch.agent.steer_goal import fit_screen_effect, rollout_change
    from scripts.one import load_net

    root = Path(__file__).resolve().parents[2]
    source = root / "runs/lab/J1-follow/20261117/g6/learn/net_rl.pt"
    observations = root / "runs/lab/Astra/20261117/plan/action_effect/native/observations.npz"
    if not source.is_file() or not observations.is_file():
        pytest.skip("requires recorded One screen changes and native outgoing controller sequences")
    net, original = load_net(source, "cpu")
    with np.load(observations) as archive:
        arrays = [archive[k][:160] for k in ("hidden_states", "start", "end", "pads")]
    current, old = fit_screen_effect(net, *arrays)
    _, first = fit_screen_effect(net, *(x[:80] for x in arrays))
    resumed, state = fit_screen_effect(net, *(x[80:] for x in arrays), first)
    assert state["n"] == old["n"] == 160
    torch.testing.assert_close(current["screen_delta"], resumed["screen_delta"], atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(current["steer_metric"], resumed["steer_metric"], atol=2e-2, rtol=1e-3)
    assert int(resumed["steer_chunks"]) == 4
    assert torch.equal(net.pi[2].weight, original["net"]["pi.2.weight"])
    pads = arrays[-1]
    changed = np.any(pads[:, 0] != pads[:, -1], axis=1)
    h = torch.as_tensor(arrays[0][changed]).float()
    actual, reversed_pads = (torch.as_tensor(x.copy()) for x in (pads[changed], pads[changed, ::-1]))
    assert len(h) and not torch.allclose(rollout_change(net, h, actual), rollout_change(net, h, reversed_pads))
    with pytest.raises(ValueError, match="horizon"):
        fit_screen_effect(net, *arrays[:-1], pads[:, :3], first)


def test_feedback_renews_from_the_policy_and_remembers_the_pad_the_game_received(tmp_path):
    from couch.agent.steer_goal import stick_effects
    from scripts.one import NOPAD, Steering, load_net

    lab = Path(__file__).resolve().parents[2] / "runs/lab/Astra/20261117/plan/action_effect"
    checkpoint, receipt = lab / "native/calibrated.pt", lab / "rct.npz"
    if not checkpoint.is_file() or not receipt.is_file():
        pytest.skip("requires the calibrated One checkpoint and its recorded controller trials")
    net, _ = load_net(checkpoint, "cpu")
    with np.load(receipt) as data:
        actual = data["pad"][0].copy()
        h = torch.from_numpy(data["h"][:1]).float()
        e = torch.from_numpy(data["e0"][:1]).float()
        sticks = np.unique(data["assignment"][data["assignment"] < STICK])
    args = SimpleNamespace(frozen=True, plan="off", rl_pool="", envs=1, seed=1, steer_trials="")
    steering = Steering(args, net, torch.device("cpu"), tmp_path)
    previous = NOPAD[None].copy()
    first, alternate = sticks[0], sticks[-1]
    for t in range(steering.span + 1):
        fresh = np.array([t <= 1])
        pad = previous.copy()
        if fresh[0]:
            pad[0, 0] = first if t == 0 else alternate
        sent = actual[max(t - 1, 0)][None]
        steering.step(t, net, None, e, h, None, np.array([0]), np.array([True]), previous, pad,
                      ~fresh, fresh, np.zeros(1, int), executed=sent)
        previous = pad.copy()
    np.testing.assert_array_equal(steering.past[0], actual)
    assert steering.nominal[0, 0] == alternate
    expected = stick_effects(net, h, torch.from_numpy(actual[None]))
    torch.testing.assert_close(steering.goal, e + expected[:, alternate])
    assert not torch.allclose(steering.goal, e + expected[:, first])
