import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from couch.adapter.remap import TRAIN, apply
from couch.agent.crl import CRL, HELD, MAPROW, Source
from couch.agent.motor import H, Store
from couch.agent.scorer import ROW, XP

FACT = [25] + [2] * 8
N = 12
spec = importlib.util.spec_from_file_location("crl_adapt", Path(__file__).resolve().parents[2] / "scripts/crl_adapt.py")
ad = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ad)
START = [7, 6, 0, 26, 8, 7, 9, 2, 3, 4, 5, 3]
CHANGES = [(30, 5, 13), (30, 11, 4), (35, 2, 1), (40, 3, 31), (50, 4, 10), (60, 1, 1), (100, 1, 6), (140, 5, 19)]


def remap_run(root, R=200, seed=0):
    rng = np.random.default_rng(seed)
    st = Store(root / "store", N, FACT)
    for t in range(R):
        pad = np.stack([rng.integers(0, 25, N)] + [rng.random(N) < 0.3 for _ in range(8)], 1)
        foot = np.concatenate([rng.uniform(0, 300, (N, 2)), rng.random((N, 1)) < 0.9, rng.random((N, 2)) * 0.5], 1)
        st.add(tok=rng.integers(-60, 60, (N, 15, 20, 64)), foot=foot, pad=pad, y=rng.normal(0, 9, (N, 4, 2)), flag=np.zeros(N), count=np.zeros((N, 4)), tick=np.full(N, t))
    st.close()
    np.array([(-2, b, m) for b, m in enumerate(START)] + CHANGES, MAPROW).tofile(root / "maps.bin")
    fl = np.zeros((R, N), ROW)
    fl["tick"] = np.arange(R)[:, None]
    fl["flag"][40:52, 5] = XP
    fl.tofile(root / "plan.bin")
    (root / "experiments.jsonl").write_text(json.dumps({"kind": "xp", "env": 5, "tick": 40, "len": 12}) + "\n")
    return root / "store"


def nets(tmp_path):
    torch.manual_seed(0)
    m, tw = CRL(FACT).eval(), CRL(FACT, belief=False).eval()
    with torch.no_grad():
        m.mix.weight.normal_(0, 0.2)
    m.save(tmp_path / "m.pt", step=7)
    tw.save(tmp_path / "t.pt", step=7)
    return CRL.load(tmp_path / "m.pt"), CRL.load(tmp_path / "m.pt"), CRL.load(tmp_path / "t.pt")


def test_onsets_groups_after_and_donors_from_another_body_under_another_map(tmp_path):
    s = Source(remap_run(tmp_path))
    segs, donors, info = ad.prepare([s])
    assert info["onsets"] == {"held": 3, "ref": 1, "train": 4} and info["no_donor"] == {"held": 0, "ref": 1, "train": 0}
    assert sorted((g[1], g[2], g[3], g[4] - H - 2, g[5]) for g in segs) == [(1, 60, 1, 20, "train"), (1, 100, 6, 80, "train"), (2, 35, 1, 80, "train"), (3, 40, 31, 80, "held"), (4, 50, 10, 80, "train"),
                                                                             (5, 30, 13, 80, "held"), (5, 140, 19, 40, "held")]
    for g, d in zip(segs, donors):
        assert d[1] != g[1] and ad.group(d[1], s.map[d[2], d[1]]) == g[5] and (s.map[d[2] - 2:d[2] - 2 + g[4], d[1]] != g[3]).all()
    dn = dict((g[1:3], d[1:]) for g, d in zip(segs, donors))
    assert dn[2, 35] == (4, 50) and dn[1, 60] == (4, 50) and dn[3, 40] == (5, 30)
    assert all(g[7] != g[3] and g[7] in (HELD if g[3] in HELD else TRAIN) for g in segs) and [g[7] for g in ad.prepare([s])[0]] == [g[7] for g in segs]
    for g in segs:
        c, (sw, eq), mp = s.pad[g[2] - 2:g[2] - 2 + g[4], g[1]], ad.swapped(s, *g[1:3], g[4], g[7]), s.map[g[2] - 2:g[2] - 2 + g[4], g[1]]
        assert (mp[2:] == g[3]).all() and (apply(sw, np.full(g[4], g[7])) == apply(c, mp)).all() and (sw != c).any()
        assert (apply(eq, mp) == apply(c, np.full(g[4], g[7]))).all()
    late, ld, li = ad.prepare([s], ad.GROUPS["held"], after=100)
    assert [g[1:3] for g in late] == [(5, 140)] and ld[0][1] == 3 and li["onsets"] == {"held": 1}
    assert [g[1] for g in ad.prepare([s], ad.GROUPS["ref"])[0]] == []


def test_arms_start_blank_at_onset_see_no_future_and_shuffle_only_the_history_pads(tmp_path):
    s = Source(remap_run(tmp_path))
    m, m2, tw = nets(tmp_path)
    L = 102
    P = L - H - 2
    tok, foot, pad, flag, y = (torch.from_numpy(v)[None] for v in ad.window(s, 5, 30, L))
    eq = lambda a, b: all(torch.equal(a[k], b[k]) for k in range(2))
    close = lambda a, b: torch.allclose(a, b, atol=1e-5)
    same = ad.arms(m, m2, tok, foot, pad, flag, pad, pad, pad, P)
    assert eq(same["belief"], same["twin"]) and eq(same["belief"], same["shuffled"]) and eq(same["belief"], same["swapped"]) and eq(same["belief"], same["equiv"])
    donor = torch.from_numpy(s.pad[30:30 + L, 2].astype(np.int64))[None]
    swap, fq = (torch.from_numpy(v)[None] for v in ad.swapped(s, 5, 30, L, 7))
    base = ad.arms(m, tw, tok, foot, pad, flag, donor, swap, fq, P)
    b, sh, t, sw = base["belief"][0], base["shuffled"][0], base["twin"][0], base["swapped"][0]
    assert close(b[:, 0], sh[:, 0]) and not close(b[:, 1], sh[:, 1]) and not close(b[:, 30], sh[:, 30])
    assert close(b[:, 0], sw[:, 0]) and not close(b[:, 1], sw[:, 1]) and not close(b[:, 30], sw[:, 30])
    z = m.start(*ad.history(m, tok[:, :3], foot[:, :3], pad[:, :3], flag[:, :3]))
    assert close(b[:, 0], m.dyn.out(m.roll(z[:, 0], pad[:, 2:2 + H])))
    late_tok, late_pad = tok.clone(), pad.clone()
    late_tok[:, 3:] = 0
    late_pad[:, 2 + H:, 0] = (late_pad[:, 2 + H:, 0] + 7) % 25
    cut = ad.arms(m, tw, late_tok, foot, late_pad, flag, donor, swap, fq, P)
    assert close(cut["belief"][0][:, 0], b[:, 0]) and close(cut["twin"][0][:, 0], t[:, 0]) and not close(cut["belief"][0][:, 5], b[:, 5])
    d2 = donor.clone()
    d2[:, :2, 0] = (d2[:, :2, 0] + 5) % 25
    first = ad.arms(m, tw, tok, foot, pad, flag, d2, swap, fq, P)["shuffled"][0]
    assert close(first[:, 0], sh[:, 0]) and not close(first[:, 1], sh[:, 1])
    hist = pad.clone()
    hist[:, :20, 0] = (hist[:, :20, 0] + 3) % 25
    alt = ad.arms(m, tw, tok, foot, hist, flag, donor, swap, fq, P)
    assert close(alt["twin"][0][:, 20], t[:, 20]) and not close(alt["belief"][0][:, 20], b[:, 20])


def test_score_uses_all_four_slots_off_chunk_and_the_executed_prefix_in_chunk():
    P = 3
    L = P + H + 2
    o, ev = torch.zeros(1, P, H, 3), torch.zeros(1, P, H, 3)
    y = torch.zeros(1, L, 4, 2)
    y[..., 0], y[..., 1] = 3, 4
    y[0, 2 + 2, 3] = float("nan")
    foot = torch.zeros(1, L, 5)
    foot[..., 2], foot[..., 3] = 1, 0.5
    pad = torch.zeros(1, L, 9, dtype=torch.long)
    pad[0, 13, 2] = 1
    got = ad.score(o, ev, y, foot, pad, torch.tensor([[0, 12, 3]]))
    assert got[0, :, :2].tolist() == [[20, 4], [10, 2], [15, 3]]
    assert got[0, :2, 3].tolist() == [0, 0] and got[0, 2, 3] == 4 and got[0, 2, 2] > 0


def test_two_stage_draws_resample_bodies_then_onsets_within_body():
    keys = np.array([1, 1, 1, 2, 2, 3])
    W = ad.draws(keys, 2000, np.random.default_rng(0), True)
    per = np.stack([W[:, keys == u].sum(1) / (keys == u).sum() for u in (1, 2, 3)], 1)
    assert np.allclose(per, per.round()) and (per.sum(1) == 3).all() and (per == 0).any() and (per == 3).any()
    W1 = ad.draws(keys, 2000, np.random.default_rng(0), False)
    assert (W1.sum(1) == 6).all() and (W1 > 0).sum(1).min() < 6


def test_report_pools_per_onset_and_the_change_uses_the_same_draws():
    segs = [(0, b, 10 * b + k, 13, 102, "held", 0) for b in (5, 17) for k in range(3)]
    A = len(ad.ARMS)
    Z = np.zeros((6, 2, len(ad.BANDS), 2 * A + 4))
    Z[:, 0, :, A] = Z[:, 0, :, 2 * A + 1] = 10
    Z[:, 0, :, 2 * A + 2], Z[:, 0, :, 2 * A + 3] = 30, 60
    Z[:, 0, :, :A] = 50
    Z[:, 0, :, A + 1:2 * A + 1] = 20
    j0, j1 = ad.BANDS.index(ad.BASE), ad.BANDS.index(ad.LATE)
    Z[:, 0, j1, 1] = 70
    Z[0, 0, j1, :A + 1] = 200, 400, 200, 200, 200, 40
    Z[0, 0, j1, 2 * A + 2:] = 120, 240
    rep = ad.report(Z, segs, B=300)
    c = rep["held/all"]["curve"]
    assert c[j0]["err_vs"]["twin_rel"] == {"est": 0.0, "ci_body": [0.0, 0.0], "ci_onset": [0.0, 0.0]}
    assert c[j0]["R"] == {"d_eq": 3.0, "d_base": 6.0, "est": 0.5, "ci_body": [0.5, 0.5], "ci_onset": [0.5, 0.5]} and c[j1]["R"]["est"] == 0.5
    assert c[j1]["err"] == {"belief": 5.0, "twin": 7.5, "shuffled": 5.0, "swapped": 5.0, "equiv": 5.0} and c[j1]["onsets"] == 6 and c[j1]["bodies"] == 2
    ch = rep["held/all"]["change"]
    lo, hi = ch["twin_diff"]["ci_body"]
    assert ch["twin_diff"]["est"] == 2.5 and 2.0 <= lo < 2.5 < hi <= 5.0 and ch["shuffled_diff"]["est"] == ch["swapped_diff"]["est"] == 0.0
    assert rep["held/xp"]["curve"][0]["onsets"] == 0 and rep["held/xp"]["change"]["twin_diff"]["ci_body"] is None
    assert list(rep) == ["held/all", "held/xp"]


def test_matched_picks_the_largest_belief_step_at_or_below_the_twin(tmp_path):
    for k in (100, 250, 400):
        (tmp_path / f"crl_M_s{k}.pt").touch()
    torch.save({"step": 260}, tmp_path / "init.pt")
    got = sorted(tmp_path.glob("crl_M_s*.pt"))
    assert ad.matched(tmp_path / "t0_M0_s300.pt", got).endswith("crl_M_s250.pt")
    assert ad.matched(tmp_path / "t0_M0_s250.pt", got).endswith("crl_M_s250.pt")
    assert ad.matched(tmp_path / "t0_M0_s50.pt", got) is None
    assert ad.step(tmp_path / "init.pt") == 260 and ad.matched(tmp_path / "init.pt", got).endswith("crl_M_s250.pt")


def test_main_with_one_checkpoint_as_model_and_twin_gives_zero_gaps(tmp_path, monkeypatch, capsys):
    remap_run(tmp_path / "run")
    nets(tmp_path)
    monkeypatch.setattr(ad, "OUT", tmp_path / "adapt")
    monkeypatch.setattr("sys.argv", ["crl_adapt", "--name", "sane", "--model", str(tmp_path / "m.pt"), "--twin", str(tmp_path / "m.pt"), "--runs", str(tmp_path / "run"),
                                     "--bodies", "all", "--boot", "200", "--threads", "4"])
    ad.main()
    r = json.load(open(tmp_path / "adapt/sane.json"))
    e = r["evals"][0]
    assert e["twin_belief"] and e["model_step"] == e["twin_step"] == 7 and e["step_ratio"] == 1.0
    assert set(e["curves"]) == {"held/all", "held/xp", "train/all", "train/xp"}
    for k, v in e["curves"].items():
        for c in v["curve"]:
            if c["onsets"]:
                assert c["err"]["belief"] == c["err"]["twin"] and c["err_vs"]["twin_rel"]["est"] == 0 and c["err_vs"]["twin_rel"]["ci_body"] == [0.0, 0.0] and "swapped_rel" in c["err_vs"] and c["R"]["d_base"] > 0
    held = e["curves"]["held/all"]["curve"]
    assert [c["onsets"] for c in held] == [3, 3, 3, 3, 2] and held[0]["slots"] > 0
    assert [c["onsets"] for c in e["curves"]["held/xp"]["curve"]] == [0, 0, 1, 0, 0]
    assert "change [20, 40] - [0, 3]: d_twin +0.000 px [0.0, 0.0]" in capsys.readouterr().out
