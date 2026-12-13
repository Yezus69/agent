import numpy as np
import pytest
import torch

from couch.adapter.base import STICK
from couch.brain.action_effects import center
from couch.brain.cawl_schema import Schedule, alternatives, design, validate
from couch.brain.intervention_value import estimate, relative_effect
from scripts.fit_interventions import Ridge, fit_nuisance, labels, treatment
from scripts.train_effects import contexts, rows


def test_control_is_reactive_and_only_changed_action_is_held():
    editable = np.array([True, False])
    scheduler = Schedule(2, editable, np.random.default_rng(1), (3,))
    log = []

    def choose(ix, hold, options):
        log.append((ix, hold, options))
        return np.array([0, options.shape[1]-1])

    raw = np.zeros((4, 2, 3), np.uint8)
    raw[:, :, 0] = np.arange(4)[:, None]
    actual = np.stack([scheduler.step(x, np.full(2, i == 0), np.full(2, i == 0), choose) for i, x in enumerate(raw)])
    assert len(log) == 1
    assert np.array_equal(actual[:, 0], raw[:, 0])
    assert (actual[:3, 1] == [0, 1, 0]).all()
    assert np.array_equal(actual[3, 1], raw[3, 1])
    data = dict(pad=actual, offered=raw, first=np.zeros((5, 2), bool), tick=np.zeros(2, int),
                body=log[0][0], hold=log[0][1], candidates=log[0][2], mu=design(2, editable, .5),
                action=np.array([0, log[0][2].shape[1]-1]))
    data["first"][0] = True
    validate(data)
    actual[1, 1] = 0
    with pytest.raises(ValueError, match="commands differ"):
        validate(data)


def test_assignment_distribution_and_weighted_center():
    pads = np.array([[STICK["forward"], 0, 1], [STICK["center"], 1, 0]], np.uint8)
    editable = np.array([True, False])
    mu = torch.tensor(design(2, editable, .3))
    bank = alternatives(pads, editable)
    assert bank.shape[:2] == mu.shape
    assert (bank[:, :, 2] == pads[:, None, 2]).all()
    assert (bank[:, -1, 1] == 1-pads[:, 1]).all()
    torch.testing.assert_close(mu[:, 0], torch.tensor([.7, .7]))
    score = center(torch.randn(*mu.shape, 7), mu)
    torch.testing.assert_close((score*mu[..., None]).sum(1), torch.zeros(2, 7), atol=1e-6, rtol=1e-5)


def test_future_pads_and_other_lives_cannot_enter_history():
    idx = np.arange(9)[:, None]
    first = np.zeros_like(idx, bool)
    first[[0, 4]] = True
    pad = np.zeros((8, 1, 2), np.uint8)
    pad[:, 0, 0] = np.arange(8)
    data = dict(first=first, pad=pad)
    i, u = contexts(idx, data, np.array([3, 5]), np.zeros(2, int), 4)
    assert i.tolist() == [[0, 1, 2, 3], [4, 4, 4, 5]]
    assert u[..., 0].tolist() == [[0, 1, 2], [STICK["center"], STICK["center"], 4]]
    data.update(tick=np.array([3, 5]), body=np.zeros(2, int), hold=np.array([1, 2]),
                candidates=np.empty((2, 1, 2)), action=np.zeros(2, int), mu=np.ones((2, 1)))
    trial = rows(idx, data, 4, True)
    assert trial["row"].tolist() == [1]
    assert trial["future"].tolist() == [7]


def test_persistent_hit_must_be_entirely_post_action_and_new():
    hit = np.zeros((9, 2, 3), bool)
    hit[5, 0, 0] = True
    hit[6, 0, 1] = True
    hit[[3, 6], 0, 2] = True
    hit[8, 1, 2] = True
    assert labels(hit, np.array([3, 3]), np.array([0, 1]), 3).tolist() == [[False, True, False], [False, False, True]]


def test_deletion_residual_matches_actual_refits():
    x = torch.randn(9, 5, dtype=torch.float64)
    y = torch.randn(9, 3, dtype=torch.float64)
    full = Ridge(x @ x.T, y, .7)
    for i in range(len(x)):
        keep = torch.arange(len(x)) != i
        fit = Ridge(x[keep] @ x[keep].T, y[keep], .7)
        torch.testing.assert_close(full.residual[i], y[i] - x[i] @ x[keep].T @ fit.a)


def test_conditional_effect_recovers_opposing_consequences():
    # Each input has zero average benefit. Its effect reverses with the observed state.
    n = 40
    controls = torch.ones(n, 1, dtype=torch.float64)
    visual = torch.tensor([1., -1., -1., 1.], dtype=torch.float64).repeat(10)[:, None]
    edits = torch.tensor([0., 1.], dtype=torch.float64).reshape(1, 2, 1).expand(n, -1, -1)
    mu = torch.full((n, 2), .5, dtype=torch.float64)
    a = torch.arange(n) % 2
    y = .5 + visual * (a[:, None] - .5)
    v, residual, _ = fit_nuisance(torch.cat([controls, visual], 1), y)
    model, _ = treatment(visual, controls, edits, mu, a, residual, signs=torch.randn(4, n, dtype=y.dtype))
    model["base"] = v
    base, blind, gain = estimate(visual, controls, edits, mu, model)
    assert blind.abs().max() < 1.e-5
    assert (gain[:, 1, :] * visual > 0).all()
    assert ((base + gain[torch.arange(n), a] > .5) == y.bool()).all()
    deviations = relative_effect(visual, controls, edits, model)
    assert deviations.shape == (n, 2, 1, 4)
    assert not deviations[:, 0].any()


def test_joint_assignment_counts_duplicate_arms_and_rechecks_lower_bound():
    from scripts.compare_interventions import alternatives_by_arm, assign_alternatives

    bases = torch.zeros(4, 3, 1)
    effects = torch.zeros_like(bases)
    effects[:, 2] = 1
    noise = torch.zeros(4, 3, 1, 3)
    noise[1, 2] = 2
    choices, lcb = alternatives_by_arm(bases, effects, noise, 1.645)
    assert choices.tolist() == [[2, 0, 0, 2], [0, 0, 0, 0]]
    assert lcb[:, 0].eq(0).all()
    group, assigned, mu = assign_alternatives(choices.numpy(), 3, np.random.default_rng(12))
    np.testing.assert_allclose(mu, [[.5, 0., .5], [1., 0., 0.]])
    np.testing.assert_array_equal(assigned, choices[np.arange(2), group].numpy())


def test_pixel_event_report_separates_eligibility_from_randomization():
    from scripts.judge_interventions import tally

    arm = np.tile(np.arange(4), 4)
    hits = arm == 0
    enrolled = np.repeat([True, True, False, True], 4)
    result = tally(arm, hits, enrolled)
    assert result["conditional"]["hits"] == result["conditional"]["n"] == 3
    assert result["continue"]["difference"] == 1


def test_control_uses_target_and_loses_evidence_when_hidden():
    from couch.brain.control import respond

    goals = torch.tensor([[1., 0., 0.], [-1., 0., 0.]])
    move = goals[None, :, None].expand(2, -1, -1, -1)
    weights = torch.zeros(2, 16)
    strength = torch.ones(2)
    scores, ready = respond(weights, move, goals, 1, strength, strength, torch.zeros(2, 2), torch.zeros(2))
    assert scores.argmax(1).tolist() == [0, 1]
    for _ in range(3):
        scores, ready = respond(weights, move, -goals, 1, -strength, strength, scores, ready)
    assert scores.argmax(1).tolist() == [0, 1]
    assert (ready < 0).all()


def test_tied_outcomes_carry_no_signal_and_lone_win_preserves_diversity():
    from scripts.learn_control import update

    mean, scale = np.zeros(2), np.ones(2)
    options = np.eye(2)[[0, 0, 0, 1]]
    result = update(mean, scale, options, np.zeros(4))
    assert np.array_equal(result[0], mean) and np.array_equal(result[1], scale)
    revised, spread = update(mean, scale, options, np.arange(4) == 3)
    assert .25 < revised[1] < 1 and (spread > 0).all()


def test_interaction_priors_do_not_read_other_columns_or_the_next_row():
    from scripts.learn_contact import conditions

    x = np.ones((4, 7, 9))
    x[..., 1] = np.arange(28).reshape(4, 7)
    logged = np.concatenate([x, np.full((4, 7, 2), -1e4)], axis=2)
    rules = dict(stop=dict(feature="distance", prefer="low"),
                 use=dict(feature="distance", prefer="low", actuation="press"))
    rule = conditions(x, rules, 28, 11)
    np.testing.assert_array_equal(rule, conditions(logged, rules, 28, 11))
    assert (rule[:, :, 1] < 0).all() and (rule[:, 1, 7] < 0).all()


def test_impact_windows_include_only_current_and_previous_measurements():
    from scripts.learn_terrain import risk_examples

    body, obj = torch.zeros(8, 2, 6), torch.zeros(8, 2, 10)
    obj[..., 7] = torch.arange(8)[:, None]
    obj[:, 1, 7] += 10
    hit = torch.zeros(8, 2, dtype=torch.bool)
    hit[3, 0] = True
    x, y = risk_examples(body, obj, hit, 2)
    assert y.view(6, 2).nonzero().tolist() == [[1, 0], [2, 0]]
    assert x[0, 5] == 0 and x[1, 5] == 10
    assert x[4, 5] == 2 and x[4, 35] == 1.5 and x[4, 65] == 1
    obj[3:] += 3
    other, _ = risk_examples(body, obj, hit, 2)
    torch.testing.assert_close(x[:6], other[:6])


def test_steering_credit_excludes_a_lone_unreplicated_improvement():
    from scripts.learn_terrain import reinforce

    z = np.eye(10)
    with pytest.raises(ValueError, match="repeated"):
        reinforce(z, np.arange(10) == 9)
    score = np.r_[np.arange(7)*.01, [1., 1.01, 1.02]]
    w = reinforce(z, score)
    assert w[-3:].sum() > .9 and torch.isclose(w.sum(), torch.tensor(1.))
