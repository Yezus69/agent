import torch

from couch.brain.jepa_world import JepaWorld


def test_jepa_world_parity_rollout_counterfactual_and_losses():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    B, T, M = 2, 24, 4
    jw = JepaWorld(macro_h=M).to(dev).eval()
    geo = torch.rand(B, T, 14, 14, 4, device=dev)
    aff = torch.softmax(torch.randn(B, T, 14, 14, 10, device=dev), dim=-1)
    mot = torch.randn(B, T, 8, 8, 64, device=dev)
    nov = torch.rand(B, T, 14, 14, device=dev)
    ppad = torch.zeros(B, T, 10, dtype=torch.long, device=dev); ppad[..., 0] = 12
    pad = torch.zeros(B, T, 10, dtype=torch.long, device=dev)
    for k in range(0, T, M):
        pad[:, k:k + M, 0] = 2 if (k // M) % 2 == 0 else 14
    ppad[:, 1:] = pad[:, :-1]
    sense = torch.randn(B, T, 6, device=dev)
    seg = torch.ones(B, T, dtype=torch.long, device=dev)

    # 1. Step vs Sequence context parity
    with torch.no_grad():
        c_seq, z_seq = jw.forward_context(geo, aff, mot, nov, ppad, sense, seg)
        st = jw.new_stream(B, device=dev, dtype=torch.float32)
        cs, zs = [], []
        for t in range(T):
            ct, zt = jw.step_context(st, geo[:, t], aff[:, t], mot[:, t], nov[:, t], ppad[:, t], sense[:, t])
            cs.append(ct); zs.append(zt)
        c_cat, z_cat = torch.stack(cs, 1), torch.stack(zs, 1)
    assert (z_seq - z_cat).abs().max().item() < 3e-3
    assert (c_seq - c_cat).abs().max().item() < 3e-3

    # 2. Multi-step autoregressive rollout (K=48 plans x S=4 macro-steps = 1.6s!)
    K, S = 48, 4
    seqs = torch.zeros(B, K, S, 10, dtype=torch.long, device=dev)
    seqs[..., 0] = torch.randint(0, 25, (B, K, S), device=dev)
    with torch.no_grad():
        egos, gravs, conts, vgs = jw.rollout_plans(z_seq[:, -1], c_seq[:, -1], seqs, ego_offset=torch.zeros(B, 4, device=dev))
    assert egos.shape == (B, K, S, 4) and gravs.shape == (B, K, S, 2) and conts.shape == (B, K, S, 3)

    # 3. Exact 2611.24778v1 counterfactual residual reuse identity: when a_alt == a_exec, s_cf == s_obs!
    a_exec = pad[:, 4]
    s_obs = torch.randn(B, 4, device=dev)
    a_alts = torch.stack([a_exec, pad[:, 8]], dim=1)
    s_cf, res, _, _ = jw.counterfactual_ego(z_seq[:, 4], c_seq[:, 4], a_exec, s_obs, a_alts)
    assert (s_cf[:, 0] - s_obs).abs().max().item() < 1e-5

    # 4. Multi-step JEPA backward pass + EMA update
    jw.train()
    c_tr, z_tr = jw.forward_context(geo, aff, mot, nov, ppad, sense, seg)
    with torch.no_grad():
        z_tgt = jw.encode_state(geo, aff, mot, nov, ema=True)
    v1 = torch.randn(B, T, 4, device=dev)
    vm = torch.randn(B, T, 4, device=dev)
    gr = torch.rand(B, T, 2, device=dev)
    ct = torch.rand(B, T, 3, device=dev)
    wm = torch.ones(B, T, dtype=torch.bool, device=dev)
    l_vo, l_lat, l_phys, vo_r2, ego_r2, lcos = jw.jepa_losses(c_tr, z_tr, z_tgt, pad, ppad, seg, v1, vm, gr, ct, wm, unroll_k=4)
    loss = l_vo + l_lat + l_phys
    loss.backward()
    jw.update_ema()
    assert torch.isfinite(loss)


def test_object_permanence_across_camera_turn():
    import math
    from couch.brain.jepa_arm import ObjectPermanenceMemory
    from couch.brain.geosem_eye import AFF_IDX

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mem = ObjectPermanenceMemory(n_envs=1, n_slots=8, device=dev)
    # Place a passage dead ahead (row=7, col=7, d_norm=0.2 -> dist ~6.0m, x_fwd~6, y_right~0)
    geo = torch.full((1, 14, 14, 4), 0.2, device=dev)
    aff = torch.zeros(1, 14, 14, 10, device=dev)
    aff[0, 6:8, 6:8, AFF_IDX["passage"]] = 0.85
    mem.observe_frame(geo, aff)
    g0, k0, ok0 = mem.get_committed_goal()
    assert bool(ok0[0]) and int(k0[0]) == 0 and g0[0, 0].item() > 4.0 and abs(g0[0, 1].item()) < 1.0

    # Turn camera RIGHT by 90 degrees over 5 ticks (pi/10 rad/tick) with ZERO visible objects (staring at empty wall!)
    empty_aff = torch.zeros(1, 14, 14, 10, device=dev)
    vo_turn = torch.tensor([[0.0, 0.0, 0.0, math.pi / 10.0]], device=dev)
    for _ in range(5):
        mem.propagate_odometry(vo_turn)
        mem.observe_frame(geo, empty_aff)
    # Object MUST persist in memory and now lie directly to the LEFT (x_fwd ~ 0, y_right ~ -6.0m)!
    g1, k1, ok1 = mem.get_committed_goal()
    assert bool(ok1[0]) and int(k1[0]) == 0
    assert abs(g1[0, 0].item()) < 1.2 and g1[0, 1].item() < -4.0

