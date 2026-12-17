import numpy as np
import pytest

from couch.brain.rivals import choose, posterior, rules


def test_inclusive_thresholds_and_repeated_distances():
    limits, pred = rules([[0, 0], [1, 0], [0, 3], [1, 3], [1, 3]])
    np.testing.assert_array_equal(limits, [[0, 0], [0, 3], [1, 0], [1, 3]])
    np.testing.assert_array_equal(pred, [[1, 1, 1, 1], [0, 0, 1, 1], [0, 1, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]])


def test_integrated_noise_weights_are_symmetric():
    pred = np.array([[1, 1, 0], [0, 1, 1]], bool)
    np.testing.assert_allclose(posterior(pred, [1, 0]), np.array([2, 1, 2]) / 5)
    np.testing.assert_allclose(posterior(pred[:0], []), 1 / 3)
    with pytest.raises(ValueError):
        posterior(pred, [1, np.nan])


def test_batch_avoids_redundant_observations_and_excludes_reserved_rows():
    pred = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1]], bool)
    ids = choose(pred, np.full(4, 0.25), [0, 1, 2], 2, np.random.default_rng(4572))
    assert 2 in ids and (0 in ids or 1 in ids)


def test_batch_skips_zero_mass_groups():
    pred = np.eye(3, dtype=bool)
    rng = np.random.default_rng(7)
    ids = choose(pred, np.array([1., 0., 0.]), [0, 1, 2], 3, rng)
    np.testing.assert_array_equal(np.sort(ids), [0, 1, 2])
    with pytest.raises(ValueError):
        choose(pred, np.full(3, 1 / 3), [1, 1], 2, rng)


def test_clock_hypothesis_with_repeated_observations():
    from couch.brain.rivals import displacement, split

    signal = np.array([[1, 2, 4, 6, 1, 7, 8], [1, 2, 4, 6, 2, 6, 9]])
    reference = np.array([1, 0, 2, 0, 0, 0, 4, 0, 6, 0, 0])
    assert split([0, 0, 3, 3]) == 2
    assert displacement(signal[..., None], reference[:, None], 2) == (2, 2)
    with pytest.raises(ValueError):
        split([2, 2, 2])
