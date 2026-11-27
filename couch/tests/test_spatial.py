import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from couch.agent.one import GRID, K, tok as one_tok
from couch.agent.spatial import (
    SpatialOutput,
    SpatialPatchDecoder,
    SpatialReadout,
    SpatialTokenizer,
    decode_tok,
    effective_rank,
    iso_nats,
    make_grid_coords,
    sinusoidal_2d,
    spatial_loss,
)

LEG2_A1 = Path("/home/yezus/agent/runs/lab/One-v5/20261126/leg2/pool/A1-dd70a923")


def test_decode_tok_matches_one_tok_exactly():
    g = torch.Generator().manual_seed(0)
    x = torch.randint(-128, 128, (4, 3, *GRID, K), dtype=torch.int8, generator=g)
    assert torch.allclose(decode_tok(x), one_tok(x), atol=1e-6)
    xf = torch.randn(4, 3, *GRID, K)
    assert torch.equal(decode_tok(xf), xf)


def test_streaming_matches_sequence_and_first_resets_temporal_delta():
    torch.manual_seed(0)
    mod = SpatialTokenizer(k_in=K, d_out=384, num_slots=8, d_tok=128).eval()
    B, T = 2, 6
    x = torch.randint(-64, 64, (B, T, *GRID, K), dtype=torch.int8)
    first = torch.zeros(B, T, dtype=torch.bool)
    first[0, 0] = True
    first[1, 0] = True
    first[0, 3] = True

    with torch.no_grad():
        seq_out = mod(x, first=first)
        step_sum, step_tok, step_crd = [], [], []
        for t in range(T):
            prev = x[:, t - 1:t] if t > 0 else None
            o = mod(x[:, t:t + 1], prev=prev, first=first[:, t:t + 1])
            step_sum.append(o.summary)
            step_tok.append(o.tokens)
            step_crd.append(o.coords)
    assert torch.allclose(seq_out.summary, torch.cat(step_sum, 1), atol=1e-4)
    assert torch.allclose(seq_out.tokens, torch.cat(step_tok, 1), atol=1e-4)
    assert torch.allclose(seq_out.coords, torch.cat(step_crd, 1), atol=1e-4)

    # Falsifier: changing x[:, 2] MUST NOT leak into t=3 for body 0 (first[0,3]=True),
    # and MUST change t=3 for body 1 (first[1,3]=False).
    x_mod = x.clone()
    x_mod[:, 2] = -x_mod[:, 2] + 31
    with torch.no_grad():
        mod_out = mod(x_mod, first=first)
    assert torch.allclose(mod_out.summary[0, 3], seq_out.summary[0, 3], atol=1e-5)
    assert torch.allclose(mod_out.tokens[0, 3], seq_out.tokens[0, 3], atol=1e-5)
    assert (mod_out.summary[1, 3] - seq_out.summary[1, 3]).abs().max() > 1e-2
    assert (mod_out.tokens[1, 3] - seq_out.tokens[1, 3]).abs().max() > 1e-2


def test_resolution_invariance_across_arbitrary_grids():
    torch.manual_seed(1)
    tok_net = SpatialTokenizer(k_in=K, d_out=384, num_slots=16, d_tok=128).eval()
    dec_net = SpatialPatchDecoder(k_out=K, d_tok=128, d_dec=128, d_summary=384).eval()

    for hw in ((15, 20), (12, 16), (8, 8), (16, 24)):
        x = torch.randint(-64, 64, (2, 3, hw[0], hw[1], K), dtype=torch.int8)
        with torch.no_grad():
            out = tok_net(x)
            assert isinstance(out, SpatialOutput)
            assert out.summary.shape == (2, 3, 384)
            assert out.tokens.shape == (2, 3, 16, 128)
            assert out.coords.shape == (2, 3, 16, 2)
            assert out.spread.shape == (2, 3, 16, 2)
            assert out.attn.shape == (2, 3, 16, hw[0] * hw[1])
            assert torch.isfinite(out.summary).all() and torch.isfinite(out.tokens).all()
            assert (out.coords >= -1.001).all() and (out.coords <= 1.001).all()
            assert (out.spread >= 0.0).all()
            assert torch.allclose(out.attn.sum(-1), torch.ones(2, 3, 16), atol=1e-4)

            # Verify exact spatial-softmax coordinate identity: coords == attn @ grid_coords
            grid = make_grid_coords(hw[0], hw[1], x.device, torch.float32).reshape(1, 1, hw[0] * hw[1], 2)
            expected_uv = torch.matmul(out.attn.float(), grid)
            assert torch.allclose(out.coords.float(), expected_uv, atol=1e-4)

            # Decoder works identically across all resolutions
            cur, dt, nxt = dec_net(out.tokens, out.coords, hw=hw)
            assert cur.shape == (2, 3, hw[0], hw[1], K)
            assert dt.shape == (2, 3, hw[0], hw[1], K)
            assert nxt.shape == (2, 3, hw[0], hw[1], K)
            assert torch.isfinite(cur).all()

            # Single-frame (4D) input without time axis works cleanly
            out4 = tok_net(x[:, 0])
            assert out4.summary.shape == (2, 384)
            assert out4.tokens.shape == (2, 16, 128)
            assert torch.allclose(tok_net.encode(x), out.summary, atol=1e-5)


def test_patch_mask_blocks_masked_present_shortcut_falsifier():
    """Falsifier: corrupting ALL patches in a random scattered 25% mask must produce ZERO leakage."""
    torch.manual_seed(2)
    mod = SpatialTokenizer(k_in=K, d_out=384, num_slots=8, d_tok=128).eval()
    H, W = GRID
    S = H * W
    x = torch.randn(2, 1, H, W, K)
    g = torch.Generator().manual_seed(11)
    mask_flat = torch.rand(2, S, generator=g).argsort(dim=-1) < int(round(0.25 * S))
    mask_grid = mask_flat.view(2, 1, H, W, 1)
    x_corrupt = torch.where(mask_grid, x + 500.0, x)

    with torch.no_grad():
        o1 = mod(x, patch_mask=mask_flat)
        o2 = mod(x_corrupt, patch_mask=mask_flat)
    assert torch.allclose(o1.summary, o2.summary, atol=1e-5)
    assert torch.allclose(o1.tokens, o2.tokens, atol=1e-5)
    assert torch.allclose(o1.coords, o2.coords, atol=1e-5)

    # Single isolated masked patch must also have strictly zero leakage through 3x3 dw_conv
    single_mask = torch.zeros(2, H, W, dtype=torch.bool)
    single_mask[:, 7, 9] = True
    x_single = x.clone()
    x_single[:, :, 7, 9, :] += 500.0
    with torch.no_grad():
        s1 = mod(x, patch_mask=single_mask.reshape(2, S))
        s2 = mod(x_single, patch_mask=single_mask.reshape(2, S))
    assert torch.allclose(s1.summary, s2.summary, atol=1e-5)
    assert torch.allclose(s1.tokens, s2.tokens, atol=1e-5)
    assert torch.allclose(s1.coords, s2.coords, atol=1e-5)

    # Control: perturbing an UNMASKED patch MUST change outputs
    vis_idx = int((~mask_flat[0]).nonzero(as_tuple=True)[0][0])
    vh, vw = divmod(vis_idx, W)
    x_vis = x.clone()
    x_vis[0, 0, vh, vw, :] += 5.0
    with torch.no_grad():
        o3 = mod(x_vis, patch_mask=mask_flat)
    assert (o1.summary[0] - o3.summary[0]).abs().max() > 1e-2


def test_adversarial_coord_permutation_and_lr_swap_falsifier():
    """Falsifier: permuting (u, v) or swapping left/right halves MUST change spatial encoding."""
    torch.manual_seed(3)
    mod = SpatialTokenizer(k_in=K, d_out=384, num_slots=16, d_tok=128).eval()
    H, W = GRID
    # Construct structured asymmetric frame (distinct left vs right visual layout)
    x = torch.zeros(4, 1, H, W, K)
    x[:, :, :, :W // 2, :K // 2] = 2.0
    x[:, :, :, W // 2:, K // 2:] = -2.0
    x_swap = torch.cat([x[:, :, :, W // 2:, :], x[:, :, :, :W // 2, :]], dim=3)

    base_c = make_grid_coords(H, W, x.device, torch.float32).reshape(H * W, 2)
    perm = torch.randperm(H * W, generator=torch.Generator().manual_seed(7))
    perm_c = base_c[perm]

    with torch.no_grad():
        o_clean = mod(x)
        o_swap = mod(x_swap)
        o_perm = mod(x, coords=perm_c)

    # Swapping left/right halves must substantially shift summary and slot tokens/coords
    assert (o_clean.summary - o_swap.summary).norm(dim=-1).mean() > 1.0
    assert (o_clean.tokens - o_swap.tokens).norm(dim=-1).mean() > 0.5
    # Permuting (u, v) coordinates on identical patch content must break slot geometry
    assert (o_clean.summary - o_perm.summary).norm(dim=-1).mean() > 1.0
    assert (o_clean.coords - o_perm.coords).abs().mean() > 0.05


def test_spatial_readout_zero_init_identity_and_grad_flow():
    torch.manual_seed(4)
    ro = SpatialReadout(d_query=384, d_tok=128, n_heads=4, zero_init=True)
    h = torch.randn(2, 5, 384, requires_grad=True)
    tokens = torch.randn(2, 5, 16, 128, requires_grad=True)
    coords = torch.rand(2, 5, 16, 2, requires_grad=True) * 2.0 - 1.0

    delta = ro(h, tokens, coords)
    assert delta.shape == h.shape
    assert torch.equal(delta, torch.zeros_like(h))

    # Even with zero_init, output weights get non-zero gradients; after 1 tiny step all inputs get grads
    (delta.sum() + 0.0).backward()
    assert ro.out_proj.weight.grad is not None and ro.out_proj.weight.grad.abs().sum() > 0

    with torch.no_grad():
        ro.out_proj.weight.normal_(std=0.05)
    h2 = torch.randn(2, 5, 384, requires_grad=True)
    t2 = torch.randn(2, 5, 16, 128, requires_grad=True)
    c2 = (torch.rand(2, 5, 16, 2) * 2.0 - 1.0).requires_grad_(True)
    loss = ro(h2, t2, c2).square().mean()
    loss.backward()
    assert h2.grad.abs().sum() > 0 and t2.grad.abs().sum() > 0 and c2.grad.abs().sum() > 0


def test_iso_nats_and_effective_rank_detect_collapse_falsifier():
    g = torch.Generator().manual_seed(5)
    full = torch.randn(512, 64, generator=g)
    # Rank-2 collapsed representation
    u = torch.randn(512, 2, generator=g)
    v = torch.randn(2, 64, generator=g)
    collapsed = u @ v

    assert effective_rank(full, squared=True) > 40.0
    assert effective_rank(collapsed, squared=True) < 2.5
    kl_full = float(iso_nats(full))
    kl_col = float(iso_nats(collapsed))
    assert kl_full >= 0.0 and kl_col > kl_full + 1.0

    # Dual path (N < D) must stay finite, non-negative, and clearly separate full-rank vs collapsed batches
    orth = torch.eye(64)[:16]
    col_small = u[:16] @ v
    assert 0.0 <= float(iso_nats(orth)) < 0.15
    assert float(iso_nats(col_small)) > float(iso_nats(orth)) + 0.5


def test_spatial_loss_pure_nats_gradients_and_scale_invariance():
    torch.manual_seed(6)
    tok_net = SpatialTokenizer(k_in=K, d_out=384, num_slots=8, d_tok=128)
    dec_net = SpatialPatchDecoder(k_out=K, d_tok=128, d_dec=128, d_summary=384)
    x = torch.randn(4, 4, *GRID, K)
    first = torch.zeros(4, 4, dtype=torch.bool)
    first[:, 0] = True
    lit = torch.ones(4, 4, dtype=torch.bool)

    loss, st = spatial_loss(tok_net, dec_net, x, first=first, lit=lit, gen=torch.Generator().manual_seed(0))
    assert torch.isfinite(loss) and loss.item() > 0
    assert 0.0 <= st["slot_mi_frac"] <= 1.01
    loss.backward()
    missing = [n for n, p in tok_net.named_parameters() if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
    assert not missing, f"Parameters without finite gradients: {missing}"

    # All-unlit batch must return finite zero loss (no NaN)
    loss_empty, _ = spatial_loss(tok_net, dec_net, x, first=first, lit=torch.zeros_like(lit))
    assert torch.isfinite(loss_empty) and float(loss_empty.detach()) == 0.0

    # Scale invariance falsifier: scaling raw patch targets by 5x leaves variance-normalized Gaussian NLL stable
    tok_net.eval()
    dec_net.eval()
    with torch.no_grad():
        # Zero predictions -> Gaussian NLL must equal exactly 0.5 nats regardless of input scale!
        dec_zero = SpatialPatchDecoder(k_out=K, d_tok=128, d_dec=128, d_summary=384).eval()
        for h_lin in (dec_zero.head_cur, dec_zero.head_dt, dec_zero.head_next, dec_zero.sum_head[-1]):
            h_lin.weight.zero_()
            h_lin.bias.zero_()
        _, st1 = spatial_loss(tok_net, dec_zero, x, first=first, lit=lit, mask_ratio=0.0)
        _, st5 = spatial_loss(tok_net, dec_zero, x * 5.0, first=first, lit=lit, mask_ratio=0.0)
        assert abs(st1["l_cur"] - st5["l_cur"]) < 1e-4
        assert abs(st1["l_dt"] - st5["l_dt"]) < 1e-4
        assert abs(st1["l_nxt"] - st5["l_nxt"]) < 1e-4


def test_h1_h6_static_hygiene_zero_telemetry_zero_sm64_constants():
    src = (Path(__file__).resolve().parents[1] / "agent" / "spatial.py").read_text()
    tree = ast.parse(src)
    imports, idents = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
        elif isinstance(node, ast.Name):
            idents.add(node.id.lower())
        elif isinstance(node, ast.Attribute):
            idents.add(node.attr.lower())
        elif isinstance(node, ast.arg):
            idents.add(node.arg.lower())
    forbidden = ("telem", "sm64", "doom", "vizdoom", "king", "bob", "coach", "cam_yaw", "level_id")
    for imp in imports:
        assert not any(f in imp.lower() for f in forbidden), f"Forbidden import {imp} in spatial.py"
    for ident in idents:
        assert not any(f in ident for f in forbidden), f"Forbidden identifier '{ident}' in spatial.py"
    # Verify no hardcoded 15x20 spatial grid dimensions in executable code
    nums = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, (int, float))}
    for bad in (15, 20, 300, 3800):
        assert bad not in nums, f"Hardcoded SM64 grid/height constant {bad} found in spatial.py"


@pytest.mark.skipif(not (torch.cuda.is_available() and LEG2_A1.exists()), reason="Requires GPU and real leg2 tape")
def test_real_leg2_tape_rt_latency_gate_and_spatial_sensitivity():
    """H5 real-time gate (< 0.5 ms bf16 at N=24) + real leg2 tape sanity & adversarial falsifier."""
    from couch.agent.one import Tape

    dev = torch.device("cuda:0")
    tp = Tape(LEG2_A1)
    rows = (tp.oldest + 10 + np.arange(24)) % tp.c
    prev_rows = (tp.oldest + 9 + np.arange(24)) % tp.c
    x24 = torch.from_numpy(np.stack([tp.tok[r, i] for i, r in enumerate(rows)])).to(dev)[:, None].contiguous()
    p24 = torch.from_numpy(np.stack([tp.tok[r, i] for i, r in enumerate(prev_rows)])).to(dev)[:, None].contiguous()

    for num_slots in (8, 16):
        mod = SpatialTokenizer(k_in=K, d_out=384, num_slots=num_slots, d_tok=128).to(dev).eval()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            for _ in range(40):
                out = mod(x24, prev=p24)
            torch.cuda.synchronize(dev)
            starts = [torch.cuda.Event(enable_timing=True) for _ in range(150)]
            ends = [torch.cuda.Event(enable_timing=True) for _ in range(150)]
            for i in range(150):
                starts[i].record()
                out = mod(x24, prev=p24)
                ends[i].record()
            torch.cuda.synchronize(dev)
        ms = np.array([s.elapsed_time(e) for s, e in zip(starts, ends)])
        p50 = float(np.median(ms))
        assert p50 < 0.5, f"SpatialTokenizer(M={num_slots}) bf16 N=24 latency {p50:.4f} ms >= 0.5 ms gate!"
        assert torch.isfinite(out.summary).all() and torch.isfinite(out.tokens).all()

        # Verify resolution invariance on (12, 16) with real tape features cropped/interpolated
        x12 = x24[:, :, :12, :16, :].contiguous()
        p12 = p24[:, :, :12, :16, :].contiguous()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            out12 = mod(x12, prev=p12)
        assert out12.summary.shape == (24, 1, 384) and out12.tokens.shape == (24, 1, num_slots, 128)
        assert torch.isfinite(out12.summary).all()

        # Adversarial left/right swap on real leg2 frames must measurably shift outputs
        x_swap = torch.cat([x24[:, :, :, 10:, :], x24[:, :, :, :10, :]], dim=3)
        p_swap = torch.cat([p24[:, :, :, 10:, :], p24[:, :, :, :10, :]], dim=3)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            out_sw = mod(x_swap, prev=p_swap)
        assert float((out.summary.float() - out_sw.summary.float()).norm(dim=-1).mean()) > 1.0
