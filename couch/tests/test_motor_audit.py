import numpy as np
import pytest

from couch.agent.land import auc
from scripts.motor_audit import decomposition, execution


def check_auc(score):
    for y in ([0, 0, 1, 1], [1, 1, 0, 0], [0, 1, 0, 1]):
        assert score(np.zeros(4), y) == 0.5
    p, y = np.array([0, 1, 1, 2, 2, 2]), np.array([0, 0, 1, 1, 0, 1])
    positive, negative = p[y == 1, None], p[y == 0][None]
    expected = ((positive > negative) + 0.5 * (positive == negative)).mean()
    for order in (np.arange(6), np.arange(6)[::-1], np.array([2, 5, 0, 3, 1, 4])):
        assert score(p[order], y[order]) == pytest.approx(expected)


def test_auc_ties_and_row_order_match_pairwise_definition():
    check_auc(auc)
    assert auc([0, 1], [0, 1]) == 1
    assert auc([1, 0], [0, 1]) == 0
    assert auc([0, 1], [1, 1]) is None


def test_falsifier_rejects_legacy_double_argsort():
    def legacy(p, y):
        y = np.asarray(y, bool)
        r = p.argsort().argsort() + 1.0
        return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))

    with pytest.raises(AssertionError):
        check_auc(legacy)


def test_decomposition_distinguishes_state_prediction_from_action_information():
    y, pick = np.array([0, 1, 0, 1]), np.array([0, 1, 0, 1])
    state = 4 * (2 * y - 1)
    same = decomposition(np.zeros((4, 2)), state, pick, y)
    assert same["state_bce"] < 0.02
    assert same["full_bce"] == same["state_bce"] == same["candidate_permuted_bce"]
    assert same["rank_auc"] == 0.5
    good = decomposition(np.tile([-2., 2.], (4, 1)), np.zeros(4), pick, y)
    bad = decomposition(np.tile([2., -2.], (4, 1)), np.zeros(4), pick, y)
    assert good["full_bce"] < good["state_bce"] < bad["full_bce"]
    assert good["rank_auc"] == 1 and bad["rank_auc"] == 0
    assert good["candidate_permuted_bce"] > good["full_bce"]


def test_execution_measurement_detects_one_tick_shift_and_unexecuted_suffix():
    from couch.agent.body import dec_dtype

    rows = np.zeros(3, dec_dtype(2))
    rows["pick"] = 1
    rows["futs"][:, 1, :, 0] = np.arange(20)
    rows["exe"] = rows["futs"][:, 1]
    rows["exe"][1, 10:, 1] = 1
    rows["exe"][2] = np.roll(rows["exe"][2], 1, axis=0)
    r = execution(rows)
    assert r["n"] == 3 and r["first10_exact"] == 2 and r["all20_exact"] == 1
    assert r["first3_exact"] == 2
