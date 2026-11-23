import numpy as np

from scripts.teach import K, line


def test_the_line_is_fitted_to_the_rise_over_each_judged_stretch_and_a_shuffled_judgement_gives_none():
    rng = np.random.default_rng(0)
    n, d = 400, 48
    true = rng.normal(size=d)
    start = rng.normal(size=(n, 1, d))
    hm = start + np.cumsum(rng.normal(size=(n, K, d)), 1) + 3.0 * rng.normal(size=(1, 1, d))
    rise = (hm[:, -1] - hm[:, 0]) @ true
    gain = np.clip(np.round(rise / rise.std()), -2, 2).astype(np.float32)
    w = line(hm[:300], gain[:300], 10.0)
    said = (hm[300:, -1] - hm[300:, 0]) @ w
    sure = gain[300:] != 0
    assert w.shape == (d,) and w.dtype == np.float32 and (np.sign(said[sure]) == np.sign(gain[300:][sure])).mean() > 0.9
    assert float(np.abs(((hm[300:, -1] + 7.0) - (hm[300:, 0] + 7.0)) @ w - said).max()) < 1e-3
    lost = line(hm[:300], rng.permutation(gain[:300]), 10.0)
    assert (np.sign((hm[300:, -1] - hm[300:, 0]) @ lost)[sure] == np.sign(gain[300:][sure])).mean() < 0.65
