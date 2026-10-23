import numpy as np
import torch

from couch.perception.prototype import CELL, Look, Prototype, crop, near, unit

D = 32


def views(rng, c, n, s=0.15):
    return unit(c + s * rng.standard_normal((n, D)))


def test_seed_like_views_pass_and_lookalikes_fail():
    rng = np.random.default_rng(0)
    a, b, mu = unit(rng.standard_normal(D)), unit(rng.standard_normal(D)), np.zeros(D, np.float32)
    P = Prototype.fit(views(rng, a, 40), mu, views(rng, b, 20), K=4)
    sa, sb = P.score(views(rng, a, 200)), P.score(views(rng, b, 200))
    P.thr = float(np.quantile(sa, 0.45))
    assert (sa >= P.thr).mean() > 0.5 and (sb >= P.thr).mean() == 0
    x = views(rng, b, 50)
    assert np.allclose(P.score(x, np.ones(50)) - P.score(x), P.ctx)


def test_negative_prototypes_push_down_views_closer_to_a_refused_view():
    rng = np.random.default_rng(1)
    a, b = unit(rng.standard_normal(D)), unit(rng.standard_normal(D))
    mid = unit(0.45 * a + 0.55 * b)[None]
    with_neg = Prototype.fit(views(rng, a, 30), np.zeros(D), views(rng, b, 30), K=2).score(mid)
    without = Prototype.fit(views(rng, a, 30), np.zeros(D), K=2).score(mid)
    assert with_neg < without


def test_save_load_keeps_scores_and_thresholds(tmp_path):
    rng = np.random.default_rng(2)
    a = unit(rng.standard_normal(D))
    P = Prototype.fit(views(rng, a, 20), np.zeros(D), views(rng, -a, 10), views(rng, a, 30), views(rng, -a, 30), np.zeros(D), thr=0.4, fthr=0.5, gfloor=0.2)
    P.save(tmp_path / "p.npz")
    Q = Prototype.load(tmp_path / "p.npz")
    x = views(rng, a, 5)
    assert np.allclose(P.score(x), Q.score(x)) and (Q.thr, Q.fthr, Q.gfloor) == (0.4, 0.5, 0.2)


def grid(rng, a, at, gy=15, gx=20):
    g = rng.standard_normal((gy, gx, D)).astype(np.float32)
    for y, x in at:
        g[y, x] = a + 0.05 * rng.standard_normal(D)
    return g


def test_finder_proposes_the_matching_cells_where_the_detector_has_no_box():
    rng = np.random.default_rng(3)
    a = unit(rng.standard_normal(D))
    P = Prototype.fit(views(rng, a, 10), np.zeros(D), cols=views(rng, a, 30, 0.05), gmu=np.zeros(D), gfloor=0.8)
    g = grid(rng, a, [(6, 13), (7, 13)])
    c = P.cells(g)
    assert c and (int(c[0][0] // CELL), int(c[0][1] // CELL)) in [(13, 6), (13, 7)]
    assert len(c) == 2 and all(s >= 0.8 for _, _, s in c)
    det = [13 * CELL + 8, 7 * CELL, 12, 2 * CELL]
    assert all(int(x // CELL) != 13 for x, _, _ in P.cells(g, [det]))
    w = P.windows(c[:1])
    assert [b[3] for b in w] == [16, 32, 64] and all(b[2] == b[3] / 2 for b in w)
    assert not P.windows(c[:1], a=[c[0][0], c[0][1], 200, 200])


def test_context_counts_a_sure_enemy_beside_the_box_but_not_one_on_the_avatar():
    b, av = [100, 100, 10, 20], [200, 100, 12, 24]
    assert near(b, [[118, 100, 20, 20, 0.5]]) == 1.0
    assert near(b, [[118, 100, 20, 20, 0.1]]) == 0.0
    assert near(b, [[200, 100, 12, 24, 0.9]], av, R=10) == 0.0
    assert near(b, [[300, 100, 20, 20, 0.9]]) == 0.0


def test_crop_centres_the_box_and_look_pools_the_centre():
    f = np.zeros((240, 320, 3), np.uint8)
    f[90:110, 196:204] = 255
    c = crop(f, [200, 100, 8, 20], k=2.0, lo=32, out=224)
    assert c[100:124, 100:124].mean() > 200 and c[:30, :30].mean() < 10

    class M(torch.nn.Module):
        def forward(self, pixel_values):
            x = pixel_values.float().mean(1)
            p = torch.nn.functional.avg_pool2d(x[:, None], 16).flatten(1)
            h = torch.cat([torch.zeros(len(x), 5, 768), p[..., None].expand(-1, -1, 768)], 1)
            return type("O", (), {"last_hidden_state": h})()
    d = Look(M(), "cpu")([f, f], [[200, 100, 8, 20], [40, 40, 8, 20]])
    assert d.shape == (2, 768) and d[0, 0] > d[1, 0]
