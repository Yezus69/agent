import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location("one_script", ROOT / "scripts" / "one.py")
O = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(O)


def args(tmp, k=0, **kw):
    a = dict(genomes=2, pop_proc=k, pop_dir=str(tmp / "pop"), seed=5, genome_scale=0.6, genome_qscale=0.15, breed=2, breed_shuffle=0, breed_min_age=0.01,
             mutate=0.0, jitter=0.0, pop_from="", pop_offset=0)
    return SimpleNamespace(**(a | kw))


def events(run):
    return [json.loads(l) for l in open(run / "events.jsonl")]


def test_a_star_copies_the_star_takers_genome_over_the_oldest_starless_genomes_and_nothing_else(tmp_path):
    P = O.Population(args(tmp_path), 6, 16, "cpu")
    P.born[:] = [0, -9000, -5000, -100, -8000, 0]
    P.t = 2000
    keep = [P.V[i].clone() for i in range(6)]
    win, roots = P.id[3], P.root.copy()
    P.on_star(3, 2000, tmp_path)
    assert P.stars.tolist() == [0, 0, 0, 1, 0, 0]
    for j in (1, 4):
        assert torch.equal(P.V[j], keep[3]) and P.parent[j] == win and P.root[j] == roots[3] and P.age(j) == 0
    for j in (0, 2, 3, 5):
        assert torch.equal(P.V[j], keep[j])
    assert P.id[3] == win and len(set(P.id.tolist())) == 6
    assert [e["kind"] for e in events(tmp_path)] == ["pop_star", "birth", "birth"]


def test_the_control_copies_a_random_other_bodys_genome_on_each_star(tmp_path):
    P = O.Population(args(tmp_path, breed=1, breed_shuffle=1), 8, 16, "cpu")
    P.born[:] = -np.arange(8) * 1000
    P.t = 100
    keep = [P.V[i].clone() for i in range(8)]
    srcs = set()
    for s in range(6):
        P.born[:] = -np.arange(8) * 1000
        P.on_star(0, 100, tmp_path)
        b = [e for e in events(tmp_path) if e["kind"] == "birth"][-1]
        srcs.add(b["src"][1])
        assert b["src"][1] != 0 and b["body"] not in (0, b["src"][1]) and torch.equal(P.V[b["body"]], keep[b["src"][1]]) and b["why"] == "shuffle"
        keep[b["body"]] = P.V[b["body"]].clone()
    assert len(srcs) >= 2


def test_a_genome_crosses_processes_through_the_shared_directory_and_a_young_target_is_spared(tmp_path):
    A, B = O.Population(args(tmp_path, k=0, breed=1), 3, 16, "cpu"), O.Population(args(tmp_path, k=1, breed=1, seed=6), 3, 16, "cpu")
    A.born[:], B.born[:] = [-500, -500, -500], [-400, -90000, -400]
    A.t = B.t = 100
    B.dump()
    A.on_star(0, 100, tmp_path)
    got = list((tmp_path / "pop" / "births" / "p1").glob("*.pt"))
    assert len(got) == 1
    B.poll(100, tmp_path)
    assert torch.equal(B.V[1], A.V[0]) and B.parent[1] == A.id[0] and B.age(1) == 0
    assert len(list((tmp_path / "pop" / "births" / "p1" / "applied").glob("*.pt"))) == 1 and not list((tmp_path / "pop" / "births" / "p1").glob("*.pt"))
    B.dump()
    A.born[1:] = A.t
    A.on_star(0, 100, tmp_path)
    assert A.births == 0 and len(list((tmp_path / "pop" / "births" / "p1").glob("*.pt"))) == 1
    B.born[0] = B.t
    B.poll(100, tmp_path)
    assert B.parent.tolist() == [-1, A.id[0], A.id[0]] and B.age(2) == 0


def test_genomes_survive_dump_and_load_and_a_read_plays_them_by_offset(tmp_path):
    A, B = O.Population(args(tmp_path, k=0), 3, 16, "cpu"), O.Population(args(tmp_path, k=1, seed=9), 3, 16, "cpu")
    A.stars[1] = 2
    A.dump(), B.dump()
    R = O.Population(args(tmp_path, pop_dir="", pop_from=str(tmp_path / "pop"), pop_offset=2, breed=0), 3, 16, "cpu")
    for i, (src, j) in enumerate([(A, 2), (B, 0), (B, 1)]):
        assert torch.equal(R.V[i], src.V[j]) and torch.equal(R.U[i], src.U[j]) and R.id[i] == src.id[j]
    R2 = O.Population(args(tmp_path, pop_dir="", pop_from=str(tmp_path / "pop"), pop_offset=1, breed=0), 1, 16, "cpu")
    assert R2.stars[0] == 2
    R.on_star(0, 10, tmp_path)
    assert R.births == 0


def test_a_continuing_process_keeps_its_genomes_ages_and_stars(tmp_path):
    A = O.Population(args(tmp_path), 3, 16, "cpu")
    A.t, A.stars[2] = 5000, 1
    A.dump()
    C = O.Population(args(tmp_path), 3, 16, "cpu")
    assert torch.equal(C.V, A.V) and C.age().tolist() == A.age().tolist() and C.stars[2] == 1
    C.fresh(0)
    assert C.id[0] not in A.id.tolist()


def test_the_champion_is_the_genome_with_most_stars_then_the_richest_lineage(tmp_path):
    import champion as CH
    p = {"stars": np.array([1, 2, 2, 0]), "root": np.array([7, 8, 9, 9]), "age": np.array([5, 1, 9, 3])}
    assert CH.champion(p) == 2
    p["stars"] = np.array([1, 2, 2, 3])
    assert CH.champion(p) == 3


def test_temperament_is_each_flag_at_zero_stays_in_bounds_and_is_copied_with_the_genome(tmp_path):
    a = args(tmp_path, temper=0.5, temper_jitter=0.0, kappa=2.0, still=0.25, cdmg=0.1, plan_death_cost=1.0, tail=3, q_mix=0.5, q_temp=0.2, pw=1.0, opt=-1.0,
             win_ev=0.7, practise=30.0, moved=2.0, try_p=0.7)
    k0 = O.knobs(a, np.zeros((2, O.NT)), 0.5)
    for name, _, lo, hi in O.TEMPER:
        assert np.allclose(k0[name], getattr(a, name)), name
    big = O.knobs(a, np.full((2, O.NT), 40.0) * np.array([[1], [-1]]), 0.5)
    for name, _, lo, hi in O.TEMPER:
        assert big[name].min() >= lo and big[name].max() <= hi, name
    assert big["tail"].dtype.kind == "i"
    P = O.Population(a, 6, 16, "cpu")
    assert np.abs(P.T).sum() > 0 and P.knobs()["practise"].std() > 0
    P.born[:] = [0, -9000, -5000, -100, -8000, 0]
    P.t = 2000
    T3 = P.T[3].copy()
    P.on_star(3, 2000, tmp_path)
    assert np.array_equal(P.T[1], T3) and np.array_equal(P.T[4], T3) and not np.array_equal(P.T[0], T3)
    P.dump()
    R = O.Population(args(tmp_path, pop_dir="", pop_from=str(tmp_path / "pop"), breed=0, temper=0.5, temper_jitter=0.0), 6, 16, "cpu")
    assert np.array_equal(R.T, P.T)
    st = torch.load(tmp_path / "pop" / "state_0.pt", weights_only=False)
    assert st["K"].shape == (6, O.NT) and np.allclose(st["K"][:, [n for n, *_ in O.TEMPER].index("practise")], P.knobs()["practise"])
    del st["T"]
    torch.save(st, tmp_path / "old.pt")
    old = O.Population(args(tmp_path, pop_dir="", pop_from=str(tmp_path / "old.pt"), breed=0), 6, 16, "cpu")
    assert not old.T.any()


def test_a_star_window_holds_the_last_ticks_of_the_star_taker_first_in_time_order_and_never_raises(tmp_path):
    H = O.History(tmp_path, 4, 3, 5, seed=1)
    for t in range(12):
        H.add(np.full((4, 3), t, np.float32) + np.arange(4)[:, None] * 100, np.full((4, 8), t % 7, np.uint8), np.full(4, t // 6), np.ones(4, bool))
    w = H.window(2)
    assert w["ticks"].tolist() == [7, 8, 9, 10, 11] and w["bodies"][0] == 2 and 2 not in w["bodies"][1:] and len(set(w["bodies"].tolist())) == 3
    assert w["h"][:, 0, 0].tolist() == [207, 208, 209, 210, 211] and w["h"][:, 1, 0].tolist() == [100 * w["bodies"][1] + t for t in range(7, 12)]
    assert w["lid"][:, 0].tolist() == [1, 1, 1, 1, 1] and w["a"][:, 0, 0].tolist() == [0, 1, 2, 3, 4]
    H.dump(2, 12, 11)
    H.close()
    got = np.load(next((tmp_path / "star_windows").glob("*.npz")))
    assert got["h"].shape == (5, 3, 3) and int(got["at"]) == 11
    H.dir = tmp_path / "events.jsonl" / "nope"
    (tmp_path / "events.jsonl").write_text("")
    H.dump(1, 13, 12)
    S = O.History(tmp_path, 4, 3, 50, seed=1)
    S.add(np.zeros((4, 3)), np.zeros((4, 8), np.uint8), np.zeros(4), np.ones(4, bool))
    assert S.window(0)["ticks"].tolist() == [0]


def test_the_precursor_pays_the_discounted_rise_of_its_sense_inside_a_life_and_nothing_across_lives_or_dark(tmp_path):
    sys.path.insert(0, str(ROOT / "couch" / "tests"))
    from test_one import fast_net
    net, D = fast_net(0)
    w = torch.randn(D) * 0.05
    torch.save({"w": w, "b": 0.5}, tmp_path / "p.pt")
    P = O.Precursor(tmp_path / "p.pt", 2, "cpu", beta=2.0, gamma=0.9)
    hs = [torch.randn(2, net.d) for _ in range(4)]
    want = [(net.fast_x(x).float() @ w + 0.5).clamp(0, 1).numpy() for x in hs]
    phi0, pay0 = P(net, hs[0], [0, 0], [True, True])
    assert np.allclose(phi0, want[0], atol=1e-5) and not pay0.any()
    phi1, pay1 = P(net, hs[1], [0, 1], [True, True])
    assert np.isclose(pay1[0], 2.0 * (0.9 * want[1][0] - want[0][0]), atol=1e-5) and pay1[1] == 0
    phi2, pay2 = P(net, hs[2], [0, 1], [False, True])
    assert pay2[0] == 0 and np.isclose(pay2[1], 2.0 * (0.9 * want[2][1] - want[1][1]), atol=1e-5)
    phi3, pay3 = P(net, hs[3], [0, 1], [True, True])
    assert pay3[0] == 0


def test_a_yoked_precursor_pays_each_body_another_bodys_rise_and_never_its_own(tmp_path):
    sys.path.insert(0, str(ROOT / "couch" / "tests"))
    from test_one import fast_net
    net, D = fast_net(0)
    torch.save({"w": torch.randn(D) * 0.05, "b": 0.5}, tmp_path / "p.pt")
    own, yoke = O.Precursor(tmp_path / "p.pt", 5, "cpu", 2.0, 0.9), O.Precursor(tmp_path / "p.pt", 5, "cpu", 2.0, 0.9, yoke=1, seed=3)
    assert yoke.perm is not None and not (yoke.perm == np.arange(5)).any() and sorted(yoke.perm.tolist()) == list(range(5))
    for k in range(3):
        h = torch.randn(5, net.d)
        p0, a0 = own(net, h, [0] * 5, [True] * 5)
        p1, a1 = yoke(net, h, [0] * 5, [True] * 5)
        assert np.allclose(p0, p1) and np.allclose(a1, a0[yoke.perm])
    assert np.abs(a0).sum() > 0


def test_a_shuffled_precursor_keeps_its_coefficients_but_not_their_places(tmp_path):
    w = torch.arange(50, dtype=torch.float32)
    torch.save({"w": w, "b": 0.25}, tmp_path / "p.pt")
    a, b = O.Precursor(tmp_path / "p.pt", 2, "cpu", 1.0, 0.9), O.Precursor(tmp_path / "p.pt", 2, "cpu", 1.0, 0.9, seed=4, rand=1)
    assert torch.equal(a.w, w) and b.b == a.b == 0.25
    assert torch.equal(torch.sort(b.w).values, w) and (b.w != w).float().mean() > 0.9


def test_the_precursor_reward_is_the_sense_centred_and_scaled_by_its_running_statistics_and_zero_in_the_dark(tmp_path):
    torch.save({"w": torch.zeros(4), "b": 0.0}, tmp_path / "p.pt")
    P = O.Precursor(tmp_path / "p.pt", 3, "cpu", 0.0, 0.9)
    assert not P.reward(np.array([0.2, 0.4, 0.9]), np.zeros(3, bool), 1.0).any() and P.mu is None
    phi = np.array([0.1, 0.3, 0.8])
    r = P.reward(phi, np.ones(3, bool), 2.0, warm=0)
    assert np.allclose(r, 2.0 * (phi - phi.mean()) / phi.std()) and abs(r.sum()) < 1e-9
    r2 = P.reward(np.array([0.1, 0.3, 0.9]), np.array([True, False, True]), 2.0, warm=0)
    assert r2[1] == 0 and r2[2] > r2[0] > -10
    mu = 0.999 * phi.mean() + 0.001 * 0.5
    assert abs(P.mu - mu) < 1e-12


def test_the_precursor_reward_pays_nothing_until_its_running_statistics_have_seen_enough_lit_ticks(tmp_path):
    torch.save({"w": torch.zeros(4), "b": 0.0}, tmp_path / "p.pt")
    P = O.Precursor(tmp_path / "p.pt", 3, "cpu", 0.0, 0.9)
    rng = np.random.default_rng(0)
    for t in range(5):
        assert not P.reward(rng.random(3), np.ones(3, bool), 1.0, warm=6).any()
        assert not P.reward(rng.random(3), np.zeros(3, bool), 1.0, warm=6).any()
    assert P.reward(rng.random(3), np.ones(3, bool), 1.0, warm=6).any() and P.seen == 6
