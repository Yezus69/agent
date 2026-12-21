import numpy as np

from couch.brain.consequences import Binding, Observer, Player, learn_effects
from couch.brain.motor_probe import Probe, motor_basis


def test_exploration_has_no_tape_or_hidden_buttons():
    pads, prior = basis = motor_basis(3, 1, [True, False, True])
    assert len(pads) == 5 and np.isclose(prior.sum(), 1)
    assert not pads[:, 2].any()
    assert np.all((pads[:, 1:].sum(1) == 0) | (pads[:, 0] == 1))
    probe = Probe(basis, 9, 4)
    probe.reset(16)
    first = probe.act(range(16))
    for _ in range(3):
        assert np.array_equal(first, probe.act(range(16)))
    assert not np.array_equal(first, probe.act(range(16)))


def test_fit_never_counts_last_to_next_start():
    obs = np.array([[0, 0, 0], [1, 1, 1]])
    actions = np.array([[0, 0, 1], [1, 1, 0]])
    a = learn_effects(obs, actions, 2, 2)
    b = learn_effects(obs[::-1], actions[::-1], 2, 2)
    np.testing.assert_allclose(a, b)
    assert (a > 0).all()
    np.testing.assert_allclose(a.sum(-1), 1)
    # Final action is unobserved, so changing it must have no effect.
    actions[:, -1] = 1 - actions[:, -1]
    np.testing.assert_allclose(a, learn_effects(obs, actions, 2, 2))


def test_binding_credits_only_issued_control_and_uses_local_observation():
    effects = np.broadcast_to(np.array([[0.5, 0.5], [0.99, 0.01], [0.01, 0.99]]), (2, 2, 3, 2))
    b = Binding(effects, [1, 2], 2)
    b.observe(np.eye(2))
    np.testing.assert_allclose(b.forecast(), 0.5)
    b.issued(np.array([2, 2]))
    b.observe(np.eye(2))
    prediction = b.forecast()
    np.testing.assert_allclose(prediction[:, :2], 0.5)
    assert prediction[0, 2, 0] > 0.95 and prediction[1, 2, 1] > 0.95
    b.issued(np.array([1, 1]))
    b.observe(np.eye(2), update=False)
    np.testing.assert_allclose(b.forecast(), prediction)


def test_request_changes_motor_choice_and_reset_erases_experience():
    model = Observer(2)
    basis = motor_basis(3, 1, [True, True])
    effects = np.zeros((2, 2, 5, 2))
    effects[:, :, :2, 0] = 1
    effects[:, :, 2:, 1] = 1
    player = Player(model, effects, basis, [3, 4], 99, 4)
    pixels = np.zeros((2, 60, 80, 3), np.uint8)
    player.reset(2)
    first = player.act(pixels, np.eye(2))
    assert first[0, 0] in (0, 1) and (first[1, 0] == 2 or first[1, 1:].any())
    player.memory.logp.fill(-7)
    player.reset(2)
    assert not player.memory.logp.any() and player.memory.predictions is None
    assert np.array_equal(first, player.act(pixels, np.eye(2)))
    assert not any(p.grad is not None for p in model.parameters())


def test_shuffled_layout_and_pair_requests_stay_outside_player():
    from scripts.effect_practice import make_conditions
    from scripts.effect_realtime import assignments

    layout, goals = assignments(12, 6)
    assert len(set(map(tuple, layout[:12]))) == 12
    assert not set(map(tuple, make_conditions(16)[0])) & set(map(tuple, layout[:12]))
    assert (layout[12:] == np.arange(layout.shape[1])).all()
    assert (layout[:, 0] == 0).all()
    assert (np.sort(layout) == np.arange(layout.shape[1])).all()
    assert (goals.reshape(18, 6, 2).sum(-1) == 1).all()


def test_pair_grading_charges_failed_starts():
    from scripts.effect_grading import compare

    goals = np.tile([0, 1], (2, 6))
    scores = np.stack([goals, goals])
    scores[:, 1] = 2
    scores[1, 0, 1::2] = 0
    table = compare(scores, goals, ["adaptive", "no_memory"])
    assert table["adaptive"]["pair_count"] == 12
    assert table["adaptive"]["by_start"] == [6, 0]
    assert table["no_memory"]["by_start"] == [0, 0]
    assert table["no_memory"]["wins_ties_losses"] == [1, 1, 0]
    assert table["no_memory"]["drop_largest_difference"] == 0
