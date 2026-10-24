import numpy as np
import torch

from couch.agent.map import Map, unit

P, D, STAY = 40, 64, 3


def world(seed, bodies, laps, base):
    rng = np.random.default_rng(seed)
    rows = []
    for b in bodies:
        t = 0
        for _ in range(laps):
            for k in range(P):
                k = (k + 7 * b) % P
                for _ in range(STAY):
                    rows.append((b, t, k, unit(torch.from_numpy(base[k] + 0.12 * rng.standard_normal(D)).float())))
                    t += 10
    rows.sort(key=lambda r: (r[1], r[0]))
    return [np.array([r[i] for r in rows]) for i in range(3)] + [torch.stack([r[3] for r in rows]).half()]


def walk(m, body, tick, x, grow):
    out = []
    for t in np.unique(tick):
        k = np.flatnonzero(tick == t)
        out += m.step(body[k], tick[k], x[k], ["in"] * len(k), grow)
    return out


def built():
    base = np.random.default_rng(0).standard_normal((P, D))
    body, tick, place, x = world(1, range(4), 2, base)
    m = Map("cpu")
    m.calibrate("in", x, body, tick, np.zeros(len(body), np.int64))
    walk(m, body, tick, x, True)
    m.refit("in")
    owner = [np.bincount([place[np.flatnonzero((body == b) & (tick == t))[0]] for b, t in mem], minlength=P).argmax() for mem in m.mem]
    return m, base, owner


def test_heldout_frames_localise_to_nodes_of_their_own_place_and_reload_identically(tmp_path):
    m, base, owner = built()
    assert m.prov["calibration"]["in"]["radius"] > m.prov["calibration"]["in"]["far_q"][2]
    body, tick, place, x = world(2, [9], 2, base)
    hyp = walk(m, body, tick, x, False)
    assert len(m.lv) < sum(map(len, m.mem)) / 2 and all(abs(sum(p for _, p in h) - 1) < 1e-3 for h in hyp)
    top = [h[0][0] for h in hyp]
    hit = [owner[n] == k for n, k in zip(top, place) if isinstance(n, int)]
    assert len(hit) > len(top) / 2 and np.mean(hit) > 0.9
    m.save(tmp_path / "map")
    r = Map.load(tmp_path / "map", "cpu")
    assert [h[0][0] for h in walk(r, body, tick, x, False)] == top


def test_death_is_a_failure_of_the_last_node_and_the_body_relocalises():
    m, base, owner = built()
    body, tick, place, x = world(3, [7], 1, base)
    walk(m, body[:6], tick[:6], x[:6], True)
    last = m.at[7][0]
    m.reset(7, int(tick[6]), "death")
    assert m.fail[last][0]["death"] == 1 and m.localise(7) == ([("ev:death", 1.0)], 0.0)
    h = m.step(body[8:9], tick[8:9], x[8:9], ["in"], False)[0]
    assert isinstance(h[0][0], int) and owner[h[0][0]] == place[8]


def test_paths_follow_observed_traversals_and_the_frontier_lists_dead_ends_first():
    m, base, owner = built()
    a = max((n for n in range(len(m.lv)) if owner[n] == 0), key=lambda n: len(m.mem[n]))
    b = max((n for n in range(len(m.lv)) if owner[n] == 3), key=lambda n: len(m.mem[n]))
    p = m.path(a, b)
    seen = [owner[n] for n in p["nodes"]]
    assert seen[0] == 0 and seen[-1] == 3 and set(seen) <= {0, 1, 2, 3} and p["time"] > 0
    assert all(h["count"] > 0 for h in p["hops"])
    f = m.frontier()
    assert [r[1] for r in f] == sorted(r[1] for r in f)
