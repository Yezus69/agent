import numpy as np
import torch

from couch.agent.crl import CRL, ENT, KIND, NE, OK, Source, Windows, entarr, entfeat, losses
from couch.agent.motor import H, Store

FACTORS = [25] + [2] * 8


def tracks(R, n, period=40):
    rec = np.zeros((R, n, 8), ENT)
    t = np.arange(R)
    for b in range(n):
        rec[:, b, 0] = [(1, KIND["avatar"], 100, 150, 20, 30, 0, 0, a, 0.9, 1) for a in t]
        x = 100 + 80 * np.sin(2 * np.pi * (t + 7 * b) / period)
        vx = np.r_[0, np.diff(x)]
        rec[:, b, 3] = [(2, KIND["enemy"], x[i], 140, 40, 40, vx[i], 0, i, 0.8, 1) for i in t]
        rec[:, b, 5] = [(3, KIND["object"], 250, 120, 10, 40, 0, 0, i, 0.5, int(i % 3 > 0)) for i in t]
    return rec


def store(path, R=260, n=6, seed=0):
    rng = np.random.default_rng(seed)
    st = Store(path / "store", n, FACTORS)
    for t in range(R):
        pad = np.stack([rng.integers(0, 25, n)] + [rng.random(n) < 0.3 for _ in range(8)], 1)
        foot = np.concatenate([rng.uniform(0, 300, (n, 2)), rng.random((n, 3))], 1)
        st.add(tok=rng.integers(-20, 20, (n, 15, 20, 64)), foot=foot, pad=pad, y=rng.normal(0, 9, (n, 4, 2)), flag=np.zeros(n, bool), count=np.zeros((n, 4)), tick=np.full(n, 1000 + t))
    st.close()
    tracks(R, n).tofile(path / "store/ent.bin")
    return path / "store"


def test_record_is_twenty_bytes_and_the_live_array_has_eleven_columns():
    rec = tracks(3, 2)
    assert ENT.itemsize == 20 and entarr(rec).shape == (3, 2, 8, 11)
    f, idx, ok = entfeat(torch.from_numpy(entarr(rec)))
    assert f.shape == (3, 2, NE + 1, 16) and idx[0, 0, 0] == 0 and idx[0, 0, 1] == 3 and idx[0, 0, 2] == 5
    assert ok[0, 0, :3].all() and not ok[0, 0, 3:].any() and (f[0, 0, 3:] == 0).all()
    empty = entfeat(torch.zeros(4, 8, 11))[0]
    assert (empty == 0).all()


def test_targets_follow_the_entity_id_and_mark_contact(tmp_path):
    s = Source(store(tmp_path))
    ey, em, ec, ecm = s.etarget(100, 1)
    x = entarr(np.asarray(s.ent[:, 1]))
    for q, k in enumerate(OK):
        assert em[3, q] == 1 and abs(ey[3, q, 0] - (x[100 + k, 3, 2] - x[100, 3, 2])) < 0.2
        assert ecm[3, q] == 1 and ec[3, q] == float((np.abs(x[101:101 + k, 3, 2] - 100) < 30).any())
    assert em[0].sum() == 0 and ecm[0].sum() == 0 and em[4].sum() == 0
    assert ec[5].sum() == 0 and ecm[5].sum() == len(OK)
    assert s.etarget(s.R - 3, 1)[3].sum() == 0


def test_head_trains_through_the_belief_and_is_silent_at_init(tmp_path):
    w = Windows([store(tmp_path)], ctx=80, warm=10, anchors=4, seed=1, threads=2)
    bt = w.batch(4)
    assert bt["ent"].shape == (4, w.L, 8, 11) and bt["ey"].shape == (4, 4, 8, len(OK), 4)
    m = CRL(FACTORS).train()
    l = losses(m, bt)
    assert float(l["ent"]) > 0 and float(l["ent_c"]) > 0
    g = torch.autograd.grad(l["ent"] + l["ent_c"], [m.bel.weight_ih_l0, m.enth.net[0].weight, m.enth.inp[-1].weight, m.dyn.gru.weight_ih_l0])
    assert all(x.abs().sum() > 0 for x in g)
    m.eval()
    tok3, prev, foot3 = bt["tok"][:2, :3], bt["pad"][:2, :2], bt["foot"][:2, :3]
    e0, e1 = m.embed(tok3, prev, foot3), m.embed(tok3, prev, foot3, bt["ent"][:2, 2])
    assert torch.allclose(e0, e1)
    bt["em"][:], bt["ecm"][:] = 0, 0
    l = losses(m, bt)
    assert float(l["ent"]) == 0 and float(l["ent_c"]) == 0


def test_predict_returns_entity_futures_per_chunk_and_old_checkpoints_load(tmp_path):
    m = CRL(FACTORS)
    sd = {k: v for k, v in m.state_dict().items() if not k.startswith("enth.")}
    torch.save({"crl": sd, "factors": FACTORS, "belief": True}, tmp_path / "old.pt")
    m = CRL.load(tmp_path / "old.pt")
    ent = torch.from_numpy(entarr(tracks(1, 2)[0]))
    futs = torch.zeros(2, 3, H, 9, dtype=torch.long)
    futs[:, 1, :, 0] = 3
    out = m.predict(torch.zeros(2, 3, 15, 20, 64, dtype=torch.int8), torch.zeros(2, 2, 9, dtype=torch.long), torch.zeros(2, 3, 5), futs, ent=ent)
    assert out["ent_xy"].shape == (2, 3, NE, len(OK), 2) and out["ent_c"].shape == (2, 3, NE, len(OK))
    assert out["ent_slot"][0, 0] == 3 and out["ent_ok"][0, :2].all() and not out["ent_ok"][0, 2:].any()
    assert "ent_xy" not in m.predict(torch.zeros(2, 3, 15, 20, 64, dtype=torch.int8), torch.zeros(2, 2, 9, dtype=torch.long), torch.zeros(2, 3, 5), futs)


def test_scorer_belief_takes_live_tracks():
    from couch.agent.scorer import Belief
    m = CRL(FACTORS).eval()
    with torch.no_grad():
        m.enth.inp[-1].bias.fill_(0.5)
    a, b = Belief(m, None, 8), Belief(m, None, 8)
    tok3, prev, foot3 = torch.zeros(2, 3, 15, 20, 64, dtype=torch.int8), torch.zeros(2, 2, 9, dtype=torch.long), torch.zeros(2, 3, 5)
    ent = torch.from_numpy(entarr(tracks(1, 2)[0]))
    a.push(tok3, prev, foot3, np.zeros((2, 9), np.int64), ent)
    b.push(tok3, prev, foot3, np.zeros((2, 9), np.int64))
    assert not torch.allclose(a.state([0, 1], "cpu"), b.state([0, 1], "cpu"))


def test_ent_ahead_feeds_the_timing_seam_and_falls_back_to_constant_velocity_untrained(tmp_path):
    m = CRL(FACTORS)
    sd = {k: v for k, v in m.state_dict().items() if not k.startswith("enth.")}
    torch.save({"crl": sd, "factors": FACTORS, "belief": True}, tmp_path / "old.pt")
    old = CRL.load(tmp_path / "old.pt")
    torch.save({"crl": m.state_dict(), "factors": FACTORS, "belief": True}, tmp_path / "new.pt")
    raw = CRL.load(tmp_path / "new.pt")
    m.enth.seen.fill_(2e4)
    torch.save({"crl": m.state_dict(), "factors": FACTORS, "belief": True}, tmp_path / "new.pt")
    new = CRL.load(tmp_path / "new.pt")
    ent = torch.from_numpy(entarr(tracks(1, 2)[0]))
    tok3, prev, foot3 = torch.zeros(2, 3, 15, 20, 64, dtype=torch.int8), torch.zeros(2, 2, 9, dtype=torch.long), torch.zeros(2, 3, 5)
    k = torch.tensor(OK, dtype=torch.float32)
    cv = ent[:, None, :, 2:4] + k[None, :, None, None] * ent[:, None, :, 6:8]
    for m in (old, new):
        b = torch.zeros(2, m.hb)
        s0 = m.start(m.embed(tok3, prev, foot3, ent), b)
        y = m.ent_ahead(s0, b, ent)
        assert y.shape == (2, len(OK), 8, 2)
    assert torch.allclose(old.ent_ahead(s0, b, ent), cv) and torch.allclose(raw.ent_ahead(s0, b, ent), cv)
    y = new.ent_ahead(s0, b, ent)
    assert torch.allclose(y[:, :, 0], cv[:, :, 0]) and not torch.allclose(y[:, :, 3], cv[:, :, 3])
