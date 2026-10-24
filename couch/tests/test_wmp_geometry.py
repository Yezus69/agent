import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from couch.agent import wmp
from couch.agent.motor import H
from couch.agent.wm import CTX, FACT, L, MOVE
from couch.tests.test_wmp import still_dyn, tiny


def trainer():
    spec = importlib.util.spec_from_file_location("wm_policy_geometry", Path(__file__).resolve().parents[2] / "scripts/wm_policy.py")
    wp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wp)
    return wp


def source():
    size = L + 20
    foot = np.zeros((size, 1, 5), np.float32)
    foot[..., :3] = [100, 120, 1]
    return SimpleNamespace(evs=np.zeros((size, 1, 4), np.uint8), ustop=np.zeros((size, 1), bool), seg=np.zeros((size, 1), np.int32), ent=None,
                           y=np.zeros((size, 1, len(MOVE), 2), np.float32), labels=True, foot=foot, pad=np.zeros((size, 1, len(FACT)), np.int64),
                           wsens=np.ones(4), frames=lambda b, w0, length, out: np.zeros_like(out))


def batch(s):
    row = wmp.window(s, 0, 1, np.array([20]))
    return {k: torch.from_numpy(v[None]) for k, v in row.items()}


def test_hindsight_is_the_logged_chunk_endpoint_in_the_anchor_camera():
    wp, s = trainer(), source()
    s.y[21, 0, MOVE.index(H)] = [20, -10]
    s.foot[21 + H, 0, :2] = [70, 150]
    bt = batch(s)
    _, _, _, hind, ok = wp.goals(bt, bt["pos"], np.random.default_rng(0), torch.device("cpu"))
    assert torch.equal(hind, torch.tensor([[120.0, 110.0]])) and ok.item() == 1
    s.foot[21 + H, 0, :2] = [220, 20]
    shifted = batch(s)
    got = wp.goals(shifted, shifted["pos"], np.random.default_rng(0), torch.device("cpu"))
    assert torch.equal(got[3], hind) and torch.equal(got[4], ok)


@pytest.mark.parametrize("invalid", ["missing", "reset", "invisible", "unlabelled"])
def test_hindsight_does_not_invent_a_target_when_flow_or_episode_evidence_is_missing(invalid):
    wp, s = trainer(), source()
    s.y[21, 0, MOVE.index(H)] = [20, -10]
    if invalid == "missing":
        s.y[21, 0, MOVE.index(H)] = np.inf
    elif invalid == "reset":
        s.seg[22:] = 1
    elif invalid == "invisible":
        s.foot[21, 0, 2] = 0
    else:
        s.labels = False
    bt = batch(s)
    rng = SimpleNamespace(random=lambda n: np.full(n, 0.1), uniform=lambda a, b, shape: np.zeros(shape))
    f0, goal, has, hind, ok = wp.goals(bt, bt["pos"], rng, torch.device("cpu"))
    assert torch.isnan(bt["move"][0, 0, MOVE.index(H)]).all()
    assert has.item() == ok.item() == 0 and torch.equal(hind, f0[:, :2]) and torch.isfinite(goal).all()


def test_camera_motion_cannot_reverse_navigation_ranking(monkeypatch):
    wm, pol = tiny()
    mem = torch.zeros(1, 6, 32)
    pads = torch.zeros(1, 2, H, len(FACT), dtype=torch.long)
    foot0, goal = torch.tensor([[100.0, 120.0]]), torch.tensor([[120.0, 120.0]])
    raw = torch.tensor([-30.0, 30.0])

    def roll(model, memory, actions, ks):
        fo = torch.zeros(2, 1, 2, len(ks), 5)
        fo[..., 0] = raw[None, None, :, None] / 60
        return torch.zeros(1, 2, len(ks), 64), fo, torch.zeros(2, 1, 2, len(ks), 4)

    monkeypatch.setattr(wmp, "roll", roll)
    xy = foot0[:, None, None].expand(1, 2, H, 2).clone()
    xy[0, :, :, 0] += torch.tensor([1.0, -1.0])[:, None] * torch.arange(1, H + 1)
    args = (wm, pol, mem, pads, foot0, goal, torch.ones(1), torch.zeros(1, 4))
    c, info = wmp.cost(*args, tcost=3.0, beta=0, anchor_xy=xy)
    dist = (xy - goal[:, None, None]).norm(dim=-1)
    expected = (dist[..., [4, 9, 19]] + 3 * torch.tensor([5, 10, 20])).min(-1).values + dist[..., -1]
    assert torch.equal(c, expected) and c.argmin(1).item() == 0
    assert (foot0[:, 0, None] + raw - goal[:, 0, None]).abs().argmin(1).item() == 1
    raw.mul_(-20)
    changed, _ = wmp.cost(*args, tcost=3.0, beta=0, anchor_xy=xy)
    assert torch.equal(c, changed) and torch.equal(info["gc"], c)
    with pytest.raises(ValueError, match="camera-compensated"):
        wmp.cost(*args)
    harm, _ = wmp.cost(wm, pol, mem, pads, foot0, goal, torch.zeros(1), torch.zeros(1, 4))
    assert torch.equal(harm, torch.zeros_like(harm))


def test_dyn_history_uses_the_executed_action_alignment_and_respects_resets():
    wp, s = trainer(), source()
    for t in range(len(s.pad)):
        s.pad[t, 0, 0] = t % FACT[0]
        s.foot[t, 0, 0] = t
    bt = batch(s)
    bt["tok"] = torch.arange(CTX, dtype=torch.int8)[None, :, None, None, None].expand(1, CTX, 15, 20, 64)
    tok, prev, foot = wp.dynstate(bt, FACT)
    assert tok[0, :, 0, 0, 0].tolist() == [18, 19, 20]
    assert foot[0, :, 0].tolist() == [19, 20, 21] and prev[0, :, 0].tolist() == [19, 20]
    assert bt["pad"][0, bt["pos"][0, 0] + 1, 0].item() == 21
    bt["seg"][:, 19:] = 1
    tok, prev, foot = wp.dynstate(bt, FACT)
    assert tok[0, :, 0, 0, 0].tolist() == [19, 19, 20]
    assert prev[0, :, 0].tolist() == [12, 20]
    bt["seg"][:, 20:] = 2
    tok, prev, foot = wp.dynstate(bt, FACT)
    assert tok[0, :, 0, 0, 0].tolist() == [20, 20, 20]
    assert torch.equal(prev[0], wmp.neutral(FACT, "cpu").expand(2, -1))


def test_trainer_masks_missing_hindsight_and_preserves_existing_policy_state(tmp_path):
    wp, s = trainer(), source()
    s.labels = False
    bt = batch(s)
    wm, pol = tiny()
    wm.requires_grad_(False)
    a = SimpleNamespace(samples=2, random=1, temp=1.0, tcost=3.0, beta=1.0, tau=0.5)
    from couch.agent.motor import Chunks
    losses, metrics = wp.step_losses(wm, pol, bt, a, np.random.default_rng(0), Chunks(1, FACT, 0), torch.zeros(1, 4), torch.device("cpu"), dyn=still_dyn())
    assert losses["bc"].item() == metrics["hindsight_rows"] == 0
    assert all(torch.isfinite(v) for v in losses.values())
    opt = torch.optim.AdamW(pol.parameters(), lr=1e-3)
    sum(losses.values()).backward()
    opt.step()
    pol.step = 7
    path = tmp_path / "old.pt"
    pol.save(path, opt=opt.state_dict())
    saved = torch.load(path, map_location="cpu", weights_only=False)
    restored = wmp.Policy(**pol.cfg)
    optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    wp.resume(restored, optimizer, saved)
    assert restored.step == 7 and optimizer.state_dict()["param_groups"] == opt.state_dict()["param_groups"]
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in pol.state_dict().items())
    for k, state in opt.state_dict()["state"].items():
        assert all(torch.equal(v, optimizer.state_dict()["state"][k][name]) if torch.is_tensor(v) else v == optimizer.state_dict()["state"][k][name] for name, v in state.items())
