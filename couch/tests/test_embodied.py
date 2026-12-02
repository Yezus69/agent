import numpy as np
import torch

from couch.brain.embodied import EmbodiedBrain, EpisodicViewMemory
from couch.brain.eye import DualEye


def test_brain_seq_step_parity():
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    brain = EmbodiedBrain(d_vis=32, d=64, layers=2, heads=4, L=16, n_buttons=9).to(dev).eval()
    B, T = 3, 24
    S = torch.randn(B, T, 64, 32, device=dev)
    M = torch.randn(B, T, 64, 32, device=dev)
    V = torch.nn.functional.normalize(S, dim=-1)
    G_s = torch.randn(B, T, 64, 32, device=dev)
    G_v = torch.nn.functional.normalize(G_s, dim=-1)
    has_goal = (torch.rand(B, T, device=dev) > 0.5).float()
    prev_pad = torch.zeros(B, T, 10, dtype=torch.long, device=dev)
    prev_pad[..., 0] = torch.randint(0, 25, (B, T), device=dev)
    sense = torch.randn(B, T, 6, device=dev)
    # Episode resets mid-sequence
    first = torch.zeros(B, T, dtype=torch.bool, device=dev)
    first[:, 0] = True
    first[0, 10] = True
    first[1, 5] = True
    first[1, 17] = True
    seg = first.long().cumsum(1)
    with torch.no_grad():
        h_seq, _, sl_seq, bl_seq, v_seq = brain.forward_seq(S, M, V, G_s, G_v, has_goal, prev_pad, sense, seg)
        st = brain.new_stream(B, device=dev, dtype=torch.float32)
        hs, sls, bls, vs = [], [], [], []
        for t in range(T):
            ht, slt, blt, vt = brain.step(st, S[:, t], M[:, t], V[:, t], G_s[:, t], G_v[:, t],
                                          has_goal[:, t], prev_pad[:, t], sense[:, t], new=first[:, t])
            hs.append(ht); sls.append(slt); bls.append(blt); vs.append(vt)
        assert (h_seq - torch.stack(hs, 1)).abs().max().item() < 1e-3
        assert (sl_seq - torch.stack(sls, 1)).abs().max().item() < 1e-3
        assert (bl_seq - torch.stack(bls, 1)).abs().max().item() < 1e-3
        assert (v_seq - torch.stack(vs, 1)).abs().max().item() < 1e-3


def test_episodic_view_memory():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mem = EpisodicViewMemory(n_envs=4, cap=16, d=32, device=dev)
    v0 = torch.nn.functional.normalize(torch.randn(4, 64, 32, device=dev), dim=-1)
    ds, dn = mem.step(v0, v0)
    assert ds.abs().max() == 0 and dn.abs().max() == 0 and (mem.count == 1).all()
    # Repeat same view -> zero novelty
    ds2, dn2 = mem.step(v0, v0)
    assert ds2.max() < 1e-3 and dn2.max() < 1e-3 and (mem.count == 1).all()
    # Orthogonal view -> high novelty, added to memory
    v1 = torch.nn.functional.normalize(torch.randn(4, 64, 32, device=dev), dim=-1)
    ds3, dn3 = mem.step(v1, v1)
    assert ds3.min() > 0.5 and dn3.min() > 0.5 and (mem.count == 2).all()


def test_dual_eye_cuda_graph():
    if not torch.cuda.is_available():
        return
    eye = DualEye("cuda:0", n_streams=1, graph=True)
    f = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
    S, M, V = eye.step(f, new=[True])
    assert S.shape == (1, 64, 128) and M.shape == (1, 64, 128) and V.shape == (1, 64, 128)
    gs, gv = eye.encode_goal(f[None])
    assert gs.shape == (1, 64, 128) and gv.shape == (1, 64, 128)
