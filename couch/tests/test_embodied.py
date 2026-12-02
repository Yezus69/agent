import time

import numpy as np
import torch

from couch.brain.embodied import EmbodiedBrain, EpisodicViewMemory, N_SENSE, cell_to_xy, xy_to_cell
from couch.brain.eye import DualEye


def test_xy_cell_roundtrip():
    xy = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [-1.0, 0.0], [0.0, -1.0], [0.5, 0.0]])
    c = xy_to_cell(xy)
    assert c[0].item() == 12  # center
    assert c[1].item() == 22  # forward
    assert c[2].item() == 14  # right
    assert c[3].item() == 10  # left
    assert c[4].item() == 2   # back
    assert c[5].item() == 13  # half right
    xy2 = cell_to_xy(c)
    assert (xy - xy2).abs().max().item() < 1e-5


def test_brain_seq_step_parity_and_losses():
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    brain = EmbodiedBrain(d_vis=32, d=64, layers=2, heads=4, L=16, n_buttons=9, d_crl=32).to(dev).eval()
    B, T = 3, 36
    S = torch.randn(B, T, 64, 32, device=dev)
    M = torch.randn(B, T, 64, 32, device=dev)
    V = torch.nn.functional.normalize(S, dim=-1)
    G_s = torch.randn(B, T, 64, 32, device=dev)
    G_v = torch.nn.functional.normalize(G_s, dim=-1)
    has_goal = (torch.rand(B, T, device=dev) > 0.5).float()
    prev_pad = torch.zeros(B, T, 10, dtype=torch.long, device=dev)
    prev_pad[..., 0] = torch.randint(0, 41, (B, T), device=dev)
    sense = torch.randn(B, T, N_SENSE, device=dev)
    first = torch.zeros(B, T, dtype=torch.bool, device=dev)
    first[:, 0] = True
    first[0, 12] = True
    first[1, 18] = True
    seg = first.long().cumsum(1)
    with torch.no_grad():
        h_seq, vis_seq, hl_seq, mu_seq, ls_seq, bl_seq, v_seq = brain.forward_seq(S, M, V, G_s, G_v, has_goal, prev_pad, sense, seg)
        st = brain.new_stream(B, device=dev, dtype=torch.float32)
        hs, hls, mus, lss, bls, vs = [], [], [], [], [], []
        for t in range(T):
            ht, hlt, mut, lst, blt, vt = brain.step(st, S[:, t], M[:, t], V[:, t], G_s[:, t], G_v[:, t],
                                                    has_goal[:, t], prev_pad[:, t], sense[:, t], new=first[:, t])
            hs.append(ht); hls.append(hlt); mus.append(mut); lss.append(lst); bls.append(blt); vs.append(vt)
        assert (h_seq - torch.stack(hs, 1)).abs().max().item() < 1e-3
        assert (hl_seq - torch.stack(hls, 1)).abs().max().item() < 1e-3
        assert (mu_seq - torch.stack(mus, 1)).abs().max().item() < 1e-3
        assert (ls_seq - torch.stack(lss, 1)).abs().max().item() < 1e-3
        assert (bl_seq - torch.stack(bls, 1)).abs().max().item() < 1e-3
        assert (v_seq - torch.stack(vs, 1)).abs().max().item() < 1e-3

    # Verify all self-supervised losses backpropagate cleanly
    brain.train()
    h, vis, hl, mu, ls, bl, val = brain.forward_seq(S, M, V, G_s, G_v, has_goal, prev_pad, sense, seg)
    pad, u, xy, keep, lp = brain.sample_pad(hl, mu, ls, bl, prev_stick=prev_pad[..., 0])
    lp2, es, eb = brain.eval_pad(hl, mu, ls, bl, u, keep, pad, prev_stick=prev_pad[..., 0])
    assert (lp - lp2).abs().max().item() < 1e-4
    d_step = torch.full((B, T), 0.15, device=dev)
    l_inv, l_fwd, _ = brain.aux_losses(h, vis, pad, M, d_step, seg)
    l_prox, _ = brain.prox_loss(S, V, seg, d_step)
    l_crl, _ = brain.crl_loss(h, S, pad, seg, d_step)
    hs_Gs, hs_Gv, hs_hg, hs_pp, hs_sn, moved = brain.hindsight_inputs(S, M, V, pad, prev_pad, sense, seg, d_step)
    _, _, hl_h, mu_h, ls_h, bl_h, _ = brain.forward_seq(S, M, V, hs_Gs, hs_Gv, hs_hg, hs_pp, hs_sn, seg)
    l_awr, _ = brain.hindsight_awr_loss(hl_h, mu_h, ls_h, bl_h, u, keep, pad, prev_pad, h.detach(), hs_Gs, moved)
    l_acrl = brain.crl_actor_loss(h.detach(), mu_h, bl_h, hs_Gs, moved)
    (l_inv + l_fwd + l_prox + l_crl + l_awr + l_acrl + val.pow(2).mean()).backward()


def test_episodic_view_memory():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mem = EpisodicViewMemory(n_envs=4, cap=16, d=32, device=dev)
    v0 = torch.nn.functional.normalize(torch.randn(4, 64, 32, device=dev), dim=-1)
    ds, dn = mem.step(v0, v0)
    assert ds.abs().max() == 0 and dn.abs().max() == 0 and (mem.count == 1).all()
    ds2, dn2 = mem.step(v0, v0)
    assert ds2.max() < 1e-3 and dn2.max() < 1e-3 and (mem.count == 1).all()
    v1 = torch.nn.functional.normalize(torch.randn(4, 64, 32, device=dev), dim=-1)
    ds3, dn3 = mem.step(v1, v1)
    assert ds3.min() > 0.5 and dn3.min() > 0.5 and (mem.count == 2).all()


def test_dual_eye_cuda_graph_and_rt_latency():
    if not torch.cuda.is_available():
        return
    dev = torch.device("cuda:0")
    eye = DualEye(dev, n_streams=1, graph=True)
    brain = EmbodiedBrain().to(dev).eval()
    st = brain.new_stream(1, device=dev, dtype=torch.bfloat16)
    f = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
    z_g = torch.zeros(1, 64, 128, device=dev)
    z_hg = torch.zeros(1, device=dev)
    pp = torch.zeros(1, 10, dtype=torch.long, device=dev); pp[:, 0] = 12
    sn = torch.zeros(1, N_SENSE, device=dev)
    with torch.no_grad():
        for _ in range(5):
            S, M, V = eye.step(f, new=[False])
            with torch.autocast("cuda", torch.bfloat16):
                brain.step(st, S, M, V, z_g, z_g, z_hg, pp, sn)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            S, M, V = eye.step(f, new=[False])
            with torch.autocast("cuda", torch.bfloat16):
                _, hl, mu, ls, bl, _ = brain.step(st, S, M, V, z_g, z_g, z_hg, pp, sn)
            brain.sample_pad(hl, mu, ls, bl, prev_stick=pp[:, 0])
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 30 * 1000.0
    assert S.shape == (1, 64, 128) and M.shape == (1, 64, 128) and V.shape == (1, 64, 128)
    assert ms < 25.0, f"B=1 real-time latency too high: {ms:.2f} ms"
