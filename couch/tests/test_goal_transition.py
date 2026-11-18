from pathlib import Path

import numpy as np
import pytest
import torch

from couch.agent.goal_transition import apply, fit, fit_observations
from couch.agent.one import NB, STICK, Net, fit_state


ARCHIVE = Path(__file__).resolve().parents[2] / "runs/lab/Astra/20261117/plan/announcements/transitions"


@pytest.fixture(scope="module")
def real():
    if not (ARCHIVE / "native_assembly.npz").is_file():
        pytest.skip("native controller development recordings are not installed")
    rows = np.load(ARCHIVE / "native_fit_inputs.npz")
    bank = np.load(ARCHIVE / "native_assembly.npz")
    return bank, [rows[k] for k in ("start_gid", "end_gid", "previous_pad", "drawn_pad")], rows["stick_vectors"]


def test_real_draw_fit_and_shuffled_rows(real):
    bank, rows, axes = real
    for prefix in ("", "sham_"):
        fitted = fit(*rows, body=bank["train_body"], stick_vectors=axes, shuffle=bool(prefix), seed=48216)
        for key, result in zip(("edges", "stick", "buttons"), fitted, strict=True):
            torch.testing.assert_close(result, torch.from_numpy(bank[prefix + key]), atol=1e-6, rtol=1e-6)
    assert not np.array_equal(bank["stick"], bank["sham_stick"])
    start, end, before, drawn = rows
    edges, sticks, buttons = fit(start, end, before, drawn, body=np.zeros_like(start), stick_vectors=axes)
    assert (edges.shape, sticks.shape, buttons.shape) == ((0, 2), (0, STICK, STICK), (0, NB, 2, 2))


def test_native_lookup_respects_unknown_current_and_missing_edges():
    read = torch.tensor([[0., 0., .5], [1., 0., 0.], [0., 1., 0.]])
    h = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 0.]])
    gid = torch.tensor([1, 0, 0, 1])
    edges = torch.tensor([[0, 1]])
    stick = torch.arange(STICK * STICK).reshape(1, STICK, STICK).float()
    buttons = torch.zeros(1, NB, 2, 2)
    buttons[0, 0] = torch.tensor([[.3, 1.1], [1.7, -.1]])
    buttons[0, 1] = torch.tensor([[1., 0.], [-1., 3.]])
    previous = torch.zeros(4, NB + 1, dtype=torch.long)
    previous[-1, :2] = torch.tensor([17, 1])
    logits = torch.linspace(-1, 1, 4 * (STICK + NB)).reshape(4, -1)
    changed, recognized = apply(logits, h, previous, gid, read, edges, stick, buttons)
    assert recognized.tolist() == [False, True, False, True]
    assert torch.equal(changed[:3], logits[:3])
    torch.testing.assert_close(changed[3, :STICK], logits[3, :STICK] + stick[0, 17])
    torch.testing.assert_close(changed[3, STICK:] - logits[3, STICK:], torch.tensor([-1.8, -1., 0., 0., 0., 0., 0.]))
    plain, mask = apply(logits, h, previous, 1, read, edges[:0], stick[:0], buttons[:0])
    assert torch.equal(plain, logits) and mask.tolist() == [False, False, True, False]
    with pytest.raises(ValueError):
        apply(logits, h, previous, gid[:, None], read, edges, stick, buttons)


def test_goal_growth_keeps_ids_embeddings_and_optimizer_parameters():
    from scripts.one import tell
    net = Net("S", ctx=8)
    opt = torch.optim.AdamW(net.say.parameters())
    params = tuple(opt.param_groups[0]["params"])
    old_capacity = len(net.words)
    names = [str(i) for i in range(2 * old_capacity)]

    def encode(names, brief):
        return torch.tensor([int(s) + 1 for s in names])[:, None].expand(-1, net.words.shape[1])

    known, _ = tell(net, [], names[:old_capacity], "", encode)
    old = net.words.clone()
    known, ids = tell(net, known, [*names[old_capacity:], names[0]], "", encode)
    assert ids.tolist() == [*range(old_capacity, len(names)), 0] and known == names
    assert torch.equal(net.words[:old_capacity], old)
    assert all(a is b for a, b in zip(params, net.say.parameters(), strict=True))
    wanted = net.told(torch.tensor([len(names)-1])).detach()
    elder = Net("S", ctx=8)
    missing, bad = fit_state(elder, net.state_dict())
    assert not missing and not bad and torch.equal(elder.words, net.words)
    torch.testing.assert_close(elder.told(torch.tensor([len(names)-1])), wanted, atol=0, rtol=0)
    elder.set_words(old)
    assert len(elder.words) == old_capacity and torch.equal(elder.words, old)


def test_incremental_read_keeps_unobserved_goal_without_any_edges(real):
    bank, _, _ = real
    path = ARCHIVE.parent / "native/own.npz"
    if not path.is_file():
        pytest.skip("natural announcement observations are not installed")
    net = Net("S", ctx=8)
    prior = torch.from_numpy(bank["read"][:2])
    net.set_transitions(prior, net.steer_task_edges, net.steer_task_stick, net.steer_task_buttons)
    with np.load(path) as data:
        labels = data["observed_goal"]
        selected = np.concatenate([np.flatnonzero(labels == label)[:512] for label in (-1, 1)])
        steps = (data["start_gid"] == 1) & (data["end_gid"] == 1)
        pack = {k: data[k][steps] for k in ("body", "previous_pad", "drawn_pad")}
        pack.update(start_gid=data["start_gid"][steps]-1, end_gid=data["end_gid"][steps]-1,
                    stick_vectors=data["stick_vectors"], hidden_states=data["hidden_states"][selected],
                    observed_goal=np.minimum(labels[selected], 0), names=data["names"][1:], goal_words=data["goal_words"][1:])
        known = [data["names"][0], *(str(i) for i in range(len(net.words)-1))]
        net.words[0].copy_(torch.from_numpy(data["goal_words"][0]))
    first_word = net.words[0].clone()
    names = fit_observations(net, known, pack)
    assert names == [*known, pack["names"][0]] and len(net.words) == len(names)
    assert torch.equal(net.words[0], first_word) and torch.equal(net.words[-1], torch.from_numpy(pack["goal_words"][0]))
    assert torch.equal(net.steer_task_read[:2], prior) and not torch.equal(net.steer_task_read[-1], prior[0])
    assert not len(net.steer_task_edges)
