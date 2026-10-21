import numpy as np
import torch

from couch.agent.crl import CRL, OK, Windows, body, losses, opp_rows, scene
from couch.agent.motor import H, Store, q8

FACTORS = [25] + [2] * 8


def test_scene_removes_the_global_shift_and_masks_the_body():
    t0 = torch.zeros(15, 20, 64, dtype=torch.int8)
    tk = q8(torch.full((15, 20, 64), 1.0))
    tk[7, 3] = q8(torch.full((64,), 3.0))
    tk[10, 10] = q8(torch.full((64,), 3.0))
    foot = torch.tensor([10 * 16 + 8, 10 * 16 + 8, 1.0, 0, 0])
    d, keep = scene(t0, tk, foot, foot)
    assert d.shape == (300, 64) and keep.shape == (300,)
    assert d[7 * 20 + 3].norm() > 10 and d[0].abs().max() < 1e-6
    assert not keep[10 * 20 + 10] and not keep[7 * 20 + 10] and keep[7 * 20 + 3] and keep[11 * 20 + 13]
    assert not body(torch.tensor([0.0, 0, 0, 0, 0])).any()


def test_opponent_head_trains_through_the_belief_and_masks_resets(tmp_path):
    rng, n, R = np.random.default_rng(0), 6, 260
    st = Store(tmp_path / "store", n, FACTORS)
    for t in range(R):
        pad = np.stack([rng.integers(0, 25, n)] + [rng.random(n) < 0.3 for _ in range(8)], 1)
        foot = np.concatenate([rng.uniform(0, 300, (n, 2)), rng.random((n, 3))], 1)
        tok = rng.integers(-20, 20, (n, 15, 20, 64))
        tok[:, 2, (t // 7) % 20] = 120
        st.add(tok=tok, foot=foot, pad=pad, y=rng.normal(0, 9, (n, 4, 2)), flag=np.zeros(n, bool), count=np.zeros((n, 4)), tick=np.full(n, 1000 + t))
    st.close()
    w = Windows([tmp_path / "store"], ctx=80, warm=10, anchors=4, seed=1, threads=2)
    bt = w.batch(4)
    m = CRL(FACTORS).train()
    l = losses(m, bt)
    assert float(l["opp"]) > 0 and float(l["opp_m"]) > 0
    g = torch.autograd.grad(l["opp"] + l["opp_m"], [m.bel.weight_ih_l0, m.dyn.gru.weight_ih_l0, m.opp.cell[0].weight], allow_unused=True)
    assert all(x is not None and x.abs().sum() > 0 for x in g)
    bt["flag"][:] = 1
    l = losses(m, bt)
    assert float(l["opp"]) == 0 and float(l["opp_m"]) == 0
    t0 = bt["tok"][:2, 60]
    lo, yo = opp_rows(m, torch.randn(2, H, 256), torch.randn(2, 512), t0, t0, torch.tensor([0, len(OK) - 1]))
    assert lo.shape == (2, 300) and yo.shape == (2, 300, 64)


def test_per_cell_memory_variant_trains_and_round_trips(tmp_path):
    rng, n, R = np.random.default_rng(1), 6, 260
    st = Store(tmp_path / "store", n, FACTORS)
    for t in range(R):
        pad = np.stack([rng.integers(0, 25, n)] + [rng.random(n) < 0.3 for _ in range(8)], 1)
        foot = np.concatenate([rng.uniform(0, 300, (n, 2)), rng.random((n, 3))], 1)
        st.add(tok=rng.integers(-20, 20, (n, 15, 20, 64)), foot=foot, pad=pad, y=rng.normal(0, 9, (n, 4, 2)), flag=np.zeros(n, bool), count=np.zeros((n, 4)), tick=np.full(n, 1000 + t))
    st.close()
    bt = Windows([tmp_path / "store"], ctx=80, warm=50, anchors=4, seed=1, threads=2).batch(4)
    m = CRL(FACTORS, mem=1).train()
    l = losses(m, bt)
    g = torch.autograd.grad(l["opp_m"], [m.opp.mem.weight_ih_l0, m.bel.weight_ih_l0])
    assert all(x.abs().sum() > 0 for x in g)
    m.save(tmp_path / "m.pt")
    assert CRL.load(tmp_path / "m.pt").opp.mem is not None and CRL(FACTORS).opp.mem is None


def test_old_checkpoints_load_without_the_head(tmp_path):
    m = CRL(FACTORS)
    sd = {k: v for k, v in m.state_dict().items() if not k.startswith("opp.")}
    torch.save({"crl": sd, "factors": FACTORS, "belief": True}, tmp_path / "old.pt")
    assert isinstance(CRL.load(tmp_path / "old.pt").opp.cell[0].weight, torch.Tensor)
