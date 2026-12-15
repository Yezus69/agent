import time

import numpy as np
import pytest
import torch

from couch.brain.visuomotor import (
    DEPTH_CH,
    DINO_DIM,
    GRID_H,
    GRID_W,
    RGB_H,
    RGB_W,
    VJEPA_DIM,
    BrainConfig,
    FlowChunkPolicy,
    TwinQChunkCritic,
    VisuoMotorArm,
    VisuoMotorBrain,
    _run_spatial_members,
    extract_rgb_small,
)


def _fake_obs(b: int, device: str = "cpu", seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    dino_p = torch.randn(b, GRID_H * GRID_W, DINO_DIM, generator=g).half().to(device)
    depth_map = torch.randn(b, DEPTH_CH, GRID_H, GRID_W, generator=g).half().to(device)
    vj_grid = torch.randn(b, VJEPA_DIM, 8, 8, generator=g).half().to(device)
    return dino_p, depth_map, vj_grid


def _assert_all_grads_nonzero(module: torch.nn.Module, label: str) -> set[int]:
    checked: set[int] = set()
    for name, p in module.named_parameters():
        if not p.requires_grad:
            continue
        assert p.grad is not None, f"[{label}] missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"[{label}] non-finite grad for {name}"
        assert float(p.grad.abs().max()) > 0.0, f"[{label}] zero grad for {name}"
        checked.add(id(p))
    assert len(checked) > 0, f"[{label}] had no trainable parameters"
    return checked


@torch.no_grad()
@pytest.mark.parametrize(
    "cfg",
    [
        BrainConfig(cont_dim=4, btn_dim=0, use_vjepa=False),
        BrainConfig(cont_dim=2, btn_dim=7, use_vjepa=False),
        BrainConfig(cont_dim=30, btn_dim=0, use_vjepa=True),
    ],
)
def test_universal_configs_shapes_and_invariants(cfg: BrainConfig):
    torch.manual_seed(42)
    brain = VisuoMotorBrain(cfg)
    b, h, c, m = 4, cfg.hist_len, cfg.chunk_len, 6

    dino_p, depth_map, vj_grid = _fake_obs(b, seed=1)
    z = brain.encode_obs(dino_p, depth_map, vj_grid if cfg.use_vjepa else None)
    assert z.shape == (b, cfg.d_model)
    assert torch.isfinite(z).all()

    z_seq = torch.randn(b, h, cfg.d_model)
    act_seq = torch.randn(b, h, cfg.act_dim)
    h_t = brain.encode_history(z_seq, act_seq)
    assert h_t.shape == (b, cfg.d_model)
    assert torch.isfinite(h_t).all()
    # Residual scaling prevents rank-1 collapse across distinct batch items
    cos_01 = torch.nn.functional.cosine_similarity(h_t[0:1], h_t[1:2]).detach().item()
    assert cos_01 < 0.99, f"CausalHistoryEncoder collapsed: cos={cos_01}"
    # Shorter prefix length T < H works cleanly
    h_short = brain.encode_history(z_seq[:, :3], act_seq[:, :3])
    assert h_short.shape == (b, cfg.d_model)

    # FlowChunkPolicy sampling and strict non-negative weights check
    cont_c, btn_p, btn_b = brain.policy.sample_chunks(h_t, n_samples=m, ode_steps=cfg.ode_steps)
    assert cont_c.shape == (b, m, c, cfg.cont_dim)
    assert btn_p.shape == (b, m, c, cfg.btn_dim)
    assert btn_b.shape == (b, m, c, cfg.btn_dim)
    assert float(cont_c.min()) >= -1.0 and float(cont_c.max()) <= 1.0
    if cfg.btn_dim > 0:
        assert float(btn_p.min()) >= 0.0 and float(btn_p.max()) <= 1.0
        assert set(btn_b.unique().tolist()).issubset({0.0, 1.0})
    with pytest.raises(ValueError):
        brain.policy.flow_loss(h_t, torch.zeros(b, c, cfg.cont_dim), weights=torch.tensor([1.0, -0.1, 1.0, 1.0]))
    if cfg.btn_dim > 0:
        with pytest.raises(ValueError):
            brain.policy.btn_loss(
                h_t, torch.zeros(b, c, cfg.cont_dim), torch.zeros(b, c, cfg.btn_dim), weights=torch.tensor([1.0, -1.0, 0.5, 0.5])
            )

    # TwinQChunkCritic shapes, expectile asymmetry, Polyak EMA target update
    chunk_flat = torch.randn(b, cfg.chunk_flat_dim)
    q1, q2, v = brain.critic(h_t, chunk_flat)
    assert q1.shape == (b,) and q2.shape == (b,) and v.shape == (b,)
    pos_l = float(TwinQChunkCritic.expectile_loss(torch.ones(8), tau=0.75))
    neg_l = float(TwinQChunkCritic.expectile_loss(-torch.ones(8), tau=0.75))
    assert abs(pos_l / neg_l - 3.0) < 1e-5
    with torch.no_grad():
        for p in brain.critic.q1.parameters():
            p.add_(1.0)
    before = [p.clone() for p in brain.critic.q1_tgt.parameters()]
    brain.critic.soft_update(tau_ema=0.1)
    assert all(not p.requires_grad for p in brain.critic.q1_tgt.parameters())
    assert any(not torch.equal(a, b_) for a, b_ in zip(before, brain.critic.q1_tgt.parameters()))

    # LatentChunkWorldModel shapes & dz_rms lower-bound clamp (>= 0.05)
    dz_n, r_hat, d_log = brain.world_model(h_t, chunk_flat)
    assert dz_n.shape == (b, cfg.wm_ens, cfg.d_model)
    assert r_hat.shape == (b, cfg.wm_ens) and d_log.shape == (b, cfg.wm_ens)
    brain.world_model.update_rms(torch.full((b, cfg.d_model), 1e-6))
    assert float(brain.world_model.dz_rms.min()) >= 0.05
    z_next_m, r_m, r_s, p_done_m, dz_s = brain.world_model.predict(h_t, chunk_flat)
    assert z_next_m.shape == (b, cfg.d_model)
    assert r_m.shape == (b,) and r_s.shape == (b,) and p_done_m.shape == (b,) and dz_s.shape == (b,)

    # OutcomeJudgeNet pure-pixel ensemble + frozen Osband priors
    dino_p0, depth_map0, _ = _fake_obs(b, seed=2)
    p_sm, p_ss, prog_m, prog_s = brain.judge(dino_p, depth_map, dino_p0, depth_map0)
    assert p_sm.shape == (b,) and p_ss.shape == (b,) and prog_m.shape == (b,) and prog_s.shape == (b,)
    assert float(p_sm.min()) > 0.0 and float(p_sm.max()) < 1.0
    assert float(p_ss.min()) > 0.0 and float(prog_s.min()) > 0.0
    assert all(not p.requires_grad for p in brain.judge.priors.parameters())

    # Selection helpers
    for use_c, use_w, temp in [(True, False, 0.0), (True, True, 0.25), (False, True, 0.0), (False, False, 0.0)]:
        bc, bp, bb = brain.policy_action_from_batch(z_seq, act_seq, M=m, use_critic=use_c, use_wm_lookahead=use_w, temp=temp)
        assert bc.shape == (b, c, cfg.cont_dim)
        assert bp.shape == (b, c, cfg.btn_dim)
        assert bb.shape == (b, c, cfg.btn_dim)


@pytest.mark.parametrize(
    "cfg",
    [
        BrainConfig(cont_dim=4, btn_dim=0, use_vjepa=False),
        BrainConfig(cont_dim=2, btn_dim=7, use_vjepa=True),
    ],
)
def test_zero_grad_regression_all_submodules(cfg: BrainConfig):
    torch.manual_seed(7)
    brain = VisuoMotorBrain(cfg)
    b, h, c = 3, cfg.hist_len, cfg.chunk_len

    dino_seq = torch.randn(b, h, GRID_H * GRID_W, DINO_DIM).half()
    dep_seq = torch.randn(b, h, DEPTH_CH, GRID_H, GRID_W).half()
    vj_seq = torch.randn(b, h, VJEPA_DIM, 8, 8).half() if cfg.use_vjepa else None
    rgb_seq = torch.rand(b, h, 3, RGB_H, RGB_W) if cfg.use_rgb_stem else None
    prev_act = torch.randn(b, h, cfg.act_dim)
    tgt_cont = torch.empty(b, c, cfg.cont_dim).uniform_(-1.0, 1.0)
    tgt_btn = torch.randint(0, 2, (b, c, cfg.btn_dim)).float()
    chunk_flat = torch.cat([tgt_cont, tgt_btn], dim=-1).reshape(b, cfg.chunk_flat_dim)
    weights = torch.tensor([0.5, 1.0, 2.0])
    reward = torch.randn(b)
    done = torch.tensor([0.0, 1.0, 0.0])

    covered: set[int] = set()

    # 1. Policy step -> VisualSpatialEncoder + CausalHistoryEncoder + FlowChunkPolicy
    brain.zero_grad(set_to_none=True)
    _, h_t = brain.encode_sequence(dino_seq, dep_seq, prev_act, vj_seq, rgb_small=rgb_seq)
    l_pol = brain.policy.flow_loss(h_t, tgt_cont, weights) + brain.policy.btn_loss(h_t, tgt_cont, tgt_btn, weights)
    l_pol.backward()
    covered |= _assert_all_grads_nonzero(brain.vis_enc, "policy->vis_enc")
    covered |= _assert_all_grads_nonzero(brain.hist_enc, "policy->hist_enc")
    covered |= _assert_all_grads_nonzero(brain.policy, "policy->policy")

    # 2. Critic step -> VisualSpatialEncoder + CausalHistoryEncoder + TwinQChunkCritic
    brain.zero_grad(set_to_none=True)
    _, h_t = brain.encode_sequence(dino_seq, dep_seq, prev_act, vj_seq, rgb_small=rgb_seq)
    next_h_t = torch.randn(b, cfg.d_model)
    l_q, l_v = brain.critic.iql_losses(h_t, chunk_flat, reward, next_h_t, done)
    (l_q + l_v).backward()
    _assert_all_grads_nonzero(brain.vis_enc, "critic->vis_enc")
    _assert_all_grads_nonzero(brain.hist_enc, "critic->hist_enc")
    covered |= _assert_all_grads_nonzero(brain.critic, "critic->critic")
    assert all(p.grad is None for p in brain.critic.q1_tgt.parameters())
    assert all(p.grad is None for p in brain.critic.q2_tgt.parameters())
    assert all(p.grad is None for p in brain.critic.q_extra_tgt.parameters())

    # 3. World Model step -> VisualSpatialEncoder + CausalHistoryEncoder + LatentChunkWorldModel
    brain.zero_grad(set_to_none=True)
    z_seq, h_t = brain.encode_sequence(dino_seq, dep_seq, prev_act, vj_seq, rgb_small=rgb_seq)
    z_next = torch.randn(b, cfg.d_model)
    l_wm, _ = brain.world_model.loss(h_t, chunk_flat, z_seq[:, -1], z_next, reward, done)
    l_wm.backward()
    _assert_all_grads_nonzero(brain.vis_enc, "wm->vis_enc")
    _assert_all_grads_nonzero(brain.hist_enc, "wm->hist_enc")
    covered |= _assert_all_grads_nonzero(brain.world_model, "wm->world_model")

    # 4. OutcomeJudgeNet step -> judge.heads (priors stay frozen)
    brain.zero_grad(set_to_none=True)
    dino_p0, dep0, _ = _fake_obs(b, seed=99)
    rgb_cur = torch.rand(b, 3, RGB_H, RGB_W)
    rgb_0 = torch.rand(b, 3, RGB_H, RGB_W)
    rgb_prev = torch.rand(b, 3, RGB_H, RGB_W)
    l_j, _ = brain.judge.loss(
        dino_seq[:, -1], dep_seq[:, -1], dino_p0, dep0,
        torch.tensor([0.0, 1.0, 0.5]), torch.tensor([0.1, 0.9, 0.4]),
        rgb_small=rgb_cur, rgb_small_0=rgb_0, rgb_small_prev=rgb_prev,
    )
    l_j.backward()
    covered |= _assert_all_grads_nonzero(brain.judge, "judge->judge")
    assert all(p.grad is None for p in brain.judge.priors.parameters())

    # Every trainable parameter across the entire brain was verified non-zero
    all_trainable = {id(p) for p in brain.parameters() if p.requires_grad}
    assert covered == all_trainable


def test_flow_matching_multimodal_bimodal():
    torch.manual_seed(0)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = BrainConfig(cont_dim=2, btn_dim=0, chunk_len=4, d_model=128, ode_steps=6)
    policy = FlowChunkPolicy(cfg).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=3e-3)

    h_fixed = torch.randn(1, cfg.d_model, device=device)
    batch = 128
    h_batch = h_fixed.expand(batch, -1)

    for _ in range(350):
        signs = torch.where(torch.rand(batch, device=device) > 0.5, 0.8, -0.8)
        tgt = signs.view(batch, 1, 1).expand(batch, cfg.chunk_len, cfg.cont_dim) + 0.03 * torch.randn(
            batch, cfg.chunk_len, cfg.cont_dim, device=device
        )
        opt.zero_grad(set_to_none=True)
        loss = policy.flow_loss(h_batch, tgt)
        loss.backward()
        opt.step()

    with torch.no_grad():
        samples, _, _ = policy.sample_chunks(h_fixed, n_samples=256, ode_steps=cfg.ode_steps)
    chunk_means = samples[0].mean(dim=(1, 2)).cpu()
    pos_frac = float((chunk_means > 0.5).float().mean())
    neg_frac = float((chunk_means < -0.5).float().mean())
    mid_frac = float((chunk_means.abs() < 0.25).float().mean())
    mean_abs = float(chunk_means.abs().mean())

    assert pos_frac >= 0.30, f"missing +0.8 mode: pos_frac={pos_frac:.3f}"
    assert neg_frac >= 0.30, f"missing -0.8 mode: neg_frac={neg_frac:.3f}"
    assert mid_frac < 0.15, f"collapsed toward 0.0: mid_frac={mid_frac:.3f}"
    assert mean_abs > 0.65, f"mode magnitude too low: mean_abs={mean_abs:.3f}"


def test_outcome_judge_osband_ood_uncertainty():
    torch.manual_seed(11)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = BrainConfig(cont_dim=2, btn_dim=7, judge_ens=5)
    judge = VisuoMotorBrain(cfg).judge.to(device)
    opt = torch.optim.Adam(judge.heads.parameters(), lr=3e-3)

    # In-distribution training samples around a base cluster
    p0, d0, _ = _fake_obs(1, device=device, seed=10)
    p_id, d_id, _ = _fake_obs(1, device=device, seed=11)
    p0_b, d0_b = p0.expand(8, -1, -1), d0.expand(8, -1, -1, -1)
    p_id_b = (p_id.float() + 0.05 * torch.randn(8, GRID_H * GRID_W, DINO_DIM, device=device)).half()
    d_id_b = (d_id.float() + 0.05 * torch.randn(8, DEPTH_CH, GRID_H, GRID_W, device=device)).half()
    t_succ = torch.ones(8, device=device)
    t_prog = torch.full((8,), 0.8, device=device)

    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        loss, _ = judge.loss(p_id_b, d_id_b, p0_b, d0_b, t_succ, t_prog)
        loss.backward()
        opt.step()

    # Compare epistemic std on in-distribution vs far out-of-distribution input
    p_ood, d_ood, _ = _fake_obs(1, device=device, seed=999)
    p_ood = (p_ood.float() * 3.0).half()
    with torch.no_grad():
        id_ps, id_pstd, id_pm, id_mstd = judge(p_id, d_id, p0, d0)
        _, ood_pstd, _, ood_mstd = judge(p_ood, d_ood, p0, d0)
    assert float(id_ps) > 0.85 and abs(float(id_pm) - 0.8) < 0.15
    assert float(ood_mstd) > float(id_mstd) * 2.0, f"OOD std {float(ood_mstd):.4f} not > 2x ID std {float(id_mstd):.4f}"
    assert float(ood_pstd) > float(id_pstd)


@pytest.mark.parametrize(
    "cfg",
    [
        BrainConfig(cont_dim=4, btn_dim=0, use_vjepa=False),
        BrainConfig(cont_dim=2, btn_dim=7, use_vjepa=True),
    ],
)
def test_save_load_bit_exact_roundtrip(tmp_path, cfg: BrainConfig):
    torch.manual_seed(123)
    brain = VisuoMotorBrain(cfg).eval()
    brain.world_model.update_rms(torch.randn(16, cfg.d_model) * 0.4)
    with torch.no_grad():
        for p in brain.critic.q1.parameters():
            p.add_(0.25)
    brain.critic.soft_update(tau_ema=0.2)

    ckpt_path = tmp_path / "brain.pt"
    brain.save(ckpt_path)
    loaded = VisuoMotorBrain.load(ckpt_path, device="cpu").eval()

    assert loaded.cfg == brain.cfg
    sd1, sd2 = brain.state_dict(), loaded.state_dict()
    assert sd1.keys() == sd2.keys()
    for k in sd1:
        assert torch.equal(sd1[k], sd2[k]), f"state_dict mismatch at {k}"

    dino_p, dep, vj = _fake_obs(2, seed=5)
    dino_p0, dep0, _ = _fake_obs(2, seed=6)
    vj_in = vj if cfg.use_vjepa else None
    z1 = brain.encode_obs(dino_p, dep, vj_in)
    z2 = loaded.encode_obs(dino_p, dep, vj_in)
    assert torch.equal(z1, z2)

    z_seq = z1.unsqueeze(1).expand(-1, cfg.hist_len, -1)
    act_seq = torch.zeros(2, cfg.hist_len, cfg.act_dim)
    h1, h2 = brain.encode_history(z_seq, act_seq), loaded.encode_history(z_seq, act_seq)
    assert torch.equal(h1, h2)

    torch.manual_seed(777)
    out1 = brain.select_best_chunk(h1, M=8, use_critic=True, use_wm_lookahead=True)
    torch.manual_seed(777)
    out2 = loaded.select_best_chunk(h2, M=8, use_critic=True, use_wm_lookahead=True)
    for a, b_ in zip(out1, out2):
        assert torch.equal(a, b_)

    j1 = brain.judge(dino_p, dep, dino_p0, dep0)
    j2 = loaded.judge(dino_p, dep, dino_p0, dep0)
    for a, b_ in zip(j1, j2):
        assert torch.equal(a, b_)


class _StubTriEye:
    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self.bs = 1

    def reset(self, n: int = 1):
        self.bs = int(n)

    def step(self, frames: np.ndarray, first: np.ndarray | None = None):
        b = len(frames)
        val = torch.from_numpy(frames[:, :GRID_H, :GRID_W, 0].astype(np.float32) / 255.0).to(self.device)
        p = val.reshape(b, GRID_H * GRID_W, 1).expand(b, GRID_H * GRID_W, DINO_DIM).half()
        d = val.unsqueeze(1).expand(b, DEPTH_CH, GRID_H, GRID_W).half()
        vj = torch.zeros(b, VJEPA_DIM, 8, 8, device=self.device, dtype=torch.float16)
        return {"p": p, "depth_map": d, "vj_grid": vj}


@pytest.mark.parametrize(
    "cfg",
    [
        BrainConfig(cont_dim=4, btn_dim=0, exec_steps=2),
        BrainConfig(cont_dim=2, btn_dim=7, exec_steps=2),
    ],
)
def test_visuomotor_arm_receding_horizon_and_partial_reset(cfg: BrainConfig):
    brain = VisuoMotorBrain(cfg)
    orig_select = brain.select_best_chunk
    calls = {"n": 0}

    def _counted_select(*args, **kwargs):
        calls["n"] += 1
        return orig_select(*args, **kwargs)

    brain.select_best_chunk = _counted_select
    arm = VisuoMotorArm(brain, device="cpu", batch_size=1, tri_eye=_StubTriEye("cpu"))
    frame = np.full((240, 320, 3), 120, dtype=np.uint8)

    c0, b0 = arm.act(frame, first=True, mode="eval")
    assert c0.shape == (cfg.cont_dim,) and b0.shape == (cfg.btn_dim,)
    assert calls["n"] == 1
    c1, b1 = arm.act(frame, first=False, mode="eval")
    assert calls["n"] == 1  # buffered step 1 of chunk (exec_steps=2)
    c2, b2 = arm.act(frame, first=False, mode="explore", use_wm_lookahead=True)
    assert calls["n"] == 2  # replanned on tick 2
    assert np.all((c2 >= -1.0) & (c2 <= 1.0))

    # Batched B=2 with partial reset
    batch_frames = np.stack([frame, frame // 2], axis=0)
    cb, bb = arm.act(batch_frames, first=np.array([True, True]))
    assert cb.shape == (2, cfg.cont_dim) and bb.shape == (2, cfg.btn_dim)
    cb2, bb2 = arm.act(batch_frames, first=np.array([True, False]))
    assert cb2.shape == (2, cfg.cont_dim) and bb2.shape == (2, cfg.btn_dim)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for real TriEye latency benchmark")
def test_real_gpu_tri_eye_visuomotor_arm_latency():
    sm64_cfg = BrainConfig(cont_dim=2, btn_dim=7, use_vjepa=False, exec_steps=2)
    brain = VisuoMotorBrain(sm64_cfg)
    arm = VisuoMotorArm(brain, device="cuda:0", batch_size=1, use_cudagraph=True)

    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8) for _ in range(8)]

    # Warmup
    arm.reset(1)
    for i in range(10):
        arm.act(frames[i % len(frames)], first=(i == 0), mode="eval", use_critic=True)
    torch.cuda.synchronize("cuda:0")

    # 50-tick B=1 real-time latency measurement
    times_ms = []
    for i in range(50):
        f = frames[i % len(frames)]
        torch.cuda.synchronize("cuda:0")
        t0 = time.perf_counter()
        cont, btn = arm.act(f, first=False, mode="eval", use_critic=True)
        torch.cuda.synchronize("cuda:0")
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        assert cont.shape == (2,) and btn.shape == (7,)
        assert np.isfinite(cont).all() and np.all((cont >= -1.0) & (cont <= 1.0))
        assert set(np.unique(btn).tolist()).issubset({0.0, 1.0})

    p50 = float(np.percentile(times_ms, 50))
    p95 = float(np.percentile(times_ms, 95))
    mean_ms = float(np.mean(times_ms))
    print(f"\n[TriEye + VisuoMotorArm B=1 cuda:0 exec_steps=2] p50={p50:.2f}ms p95={p95:.2f}ms mean={mean_ms:.2f}ms max={max(times_ms):.2f}ms")

    # Worst-case every-tick replanning (exec_steps=1) latency check on same TriEye
    arm_every = VisuoMotorArm(brain, device="cuda:0", batch_size=1, tri_eye=arm.eye, exec_steps=1)
    for i in range(5):
        arm_every.act(frames[i % len(frames)], first=(i == 0), mode="eval", use_critic=True)
    times_e1 = []
    for i in range(50):
        torch.cuda.synchronize("cuda:0")
        t0 = time.perf_counter()
        arm_every.act(frames[i % len(frames)], first=False, mode="eval", use_critic=True)
        torch.cuda.synchronize("cuda:0")
        times_e1.append((time.perf_counter() - t0) * 1000.0)
    p50_e1 = float(np.percentile(times_e1, 50))
    p95_e1 = float(np.percentile(times_e1, 95))
    print(f"[TriEye + VisuoMotorArm B=1 cuda:0 exec_steps=1] p50={p50_e1:.2f}ms p95={p95_e1:.2f}ms mean={float(np.mean(times_e1)):.2f}ms")

    # Also verify MuJoCo arm3d (cont_dim=4, btn_dim=0) on the exact same GPU TriEye instance
    arm3d_brain = VisuoMotorBrain(BrainConfig(cont_dim=4, btn_dim=0, use_vjepa=False, exec_steps=2))
    arm3d = VisuoMotorArm(arm3d_brain, device="cuda:0", batch_size=1, tri_eye=arm.eye)
    c3, b3 = arm3d.act(frames[0], first=True, mode="eval", use_critic=True)
    assert c3.shape == (4,) and b3.shape == (0,)
    assert np.isfinite(c3).all() and np.all((c3 >= -1.0) & (c3 <= 1.0))

    assert p50 < 20.0, f"Median latency {p50:.2f}ms >= 20ms"
    assert p95 < 30.0, f"p95 latency {p95:.2f}ms >= 30ms"
    assert p50_e1 < 20.0 and p95_e1 < 30.0


def test_v2_rgb_stem_ensemble_critic_and_multimilestone_judge():
    with pytest.raises(ValueError):
        BrainConfig(cont_dim=2, critic_ens=1)
    with pytest.raises(ValueError):
        BrainConfig(cont_dim=2, n_milestones=0)

    # extract_rgb_small handles single HWC uint8, batched HWC uint8, CHW float, and upscaling
    raw_u8 = np.full((240, 320, 3), 255, dtype=np.uint8)
    s1 = extract_rgb_small(raw_u8)
    assert s1.shape == (1, 3, RGB_H, RGB_W) and s1.dtype == torch.float32
    assert torch.allclose(s1, torch.ones_like(s1))
    sb = extract_rgb_small(np.zeros((4, 240, 320, 3), dtype=np.uint8))
    assert sb.shape == (4, 3, RGB_H, RGB_W) and float(sb.abs().max()) == 0.0
    sc = extract_rgb_small(torch.rand(3, 3, 30, 40))
    assert sc.shape == (3, 3, RGB_H, RGB_W) and float(sc.min()) >= 0.0 and float(sc.max()) <= 1.0

    torch.manual_seed(17)
    cfg = BrainConfig(
        cont_dim=4, btn_dim=3, use_rgb_stem=True, critic_ens=4, critic_lcb_beta=1.5, spatial_judge=True, n_milestones=3
    )
    brain = VisuoMotorBrain(cfg)
    b, h, c, m = 3, cfg.hist_len, cfg.chunk_len, 5

    dino_p, depth_map, _ = _fake_obs(b, seed=21)
    rgb_u8 = torch.randint(0, 256, (b, 3, RGB_H, RGB_W), dtype=torch.uint8)
    rgb_f = rgb_u8.float() / 255.0
    with torch.no_grad():
        z_u8 = brain.encode_obs(dino_p, depth_map, rgb_small=rgb_u8)
        z_f = brain.encode_obs(dino_p, depth_map, rgb_small=rgb_f)
        z_none = brain.encode_obs(dino_p, depth_map, rgb_small=None)
    assert torch.allclose(z_u8, z_f, atol=1e-6)
    assert not torch.allclose(z_f, z_none)

    # Ensemble critic: shapes, LCB formula, K=2 beta=0 fallback, CQL OOD loss, and all-head EMA update
    assert len(brain.critic.q_extra) == 2 and len(brain.critic.q_extra_tgt) == 2
    h_t = torch.randn(b, cfg.d_model)
    data_chunk = torch.randn(b, cfg.chunk_flat_dim)
    ood_chunk = torch.randn(b, cfg.chunk_flat_dim)
    ood_multi = torch.randn(b, m, cfg.chunk_flat_dim)
    q_all = brain.critic.all_q_values(h_t, data_chunk)
    q_tgt_all = brain.critic.all_q_target_values(h_t, data_chunk)
    assert q_all.shape == (b, 4) and q_tgt_all.shape == (b, 4)
    lcb = brain.critic.q_lcb(h_t, data_chunk)
    expected_lcb = q_all.mean(dim=-1) - 1.5 * q_all.std(dim=-1, unbiased=False)
    assert torch.allclose(lcb, expected_lcb, atol=1e-6)

    c2 = TwinQChunkCritic(BrainConfig(cont_dim=4, btn_dim=3, critic_ens=2, critic_lcb_beta=0.0))
    assert len(c2.q_extra) == 0 and len(c2.q_extra_tgt) == 0
    assert torch.equal(c2.q_lcb(h_t, data_chunk), c2.q_min(h_t, data_chunk))

    cql1 = brain.critic.cql_ood_loss(h_t, data_chunk, ood_chunk, margin=0.2)
    cqlm = brain.critic.cql_ood_loss(h_t, data_chunk, ood_multi, margin=0.2)
    assert float(cql1.detach()) >= 0.0 and float(cqlm.detach()) >= 0.0
    # Verify CQL pushes OOD Q-values down relative to data Q-values
    with torch.no_grad():
        q_ood_before = brain.critic.all_q_values(h_t, ood_chunk).mean().item()
    opt_c = torch.optim.Adam(brain.critic.parameters(), lr=5e-3)
    for _ in range(15):
        opt_c.zero_grad(set_to_none=True)
        brain.critic.cql_ood_loss(h_t, data_chunk, ood_chunk, margin=0.5).backward()
        opt_c.step()
    with torch.no_grad():
        q_ood_after = brain.critic.all_q_values(h_t, ood_chunk).mean().item()
    assert q_ood_after < q_ood_before - 0.1

    extra_before = [p.clone() for p in brain.critic.q_extra_tgt.parameters()]
    brain.critic.soft_update(tau_ema=0.2)
    assert all(not p.requires_grad for p in brain.critic.q_extra_tgt.parameters())
    assert any(not torch.equal(a, b_) for a, b_ in zip(extra_before, brain.critic.q_extra_tgt.parameters()))

    # Multi-milestone spatial judge shapes, batched==seq equivalence, and ensure_milestones preservation
    dino_p0, dep0, _ = _fake_obs(b, seed=22)
    rgb_0 = torch.rand(b, 3, RGB_H, RGB_W)
    rgb_prev = torch.rand(b, 3, RGB_H, RGB_W)
    with torch.no_grad():
        pf, p0f, fx = brain.judge._spatial_features(dino_p, depth_map, dino_p0, dep0, rgb_f, rgb_0, rgb_prev)
        batched = _run_spatial_members(brain.judge.heads, pf, p0f, fx)
        seq = torch.stack([head(pf, p0f, fx) for head in brain.judge.heads], dim=1)
        assert torch.allclose(batched, seq, atol=1e-4)

        all_ps, all_pss, all_pm, all_pms = brain.judge.predict_all_milestones(
            dino_p, depth_map, dino_p0, dep0, rgb_small=rgb_f, rgb_small_0=rgb_0, rgb_small_prev=rgb_prev
        )
        assert all_ps.shape == (b, 3) and all_pss.shape == (b, 3) and all_pm.shape == (b, 3) and all_pms.shape == (b, 3)
        for mi in range(3):
            ps_i, pss_i, pm_i, pms_i = brain.judge(
                dino_p, depth_map, dino_p0, dep0,
                rgb_small=rgb_f, rgb_small_0=rgb_0, rgb_small_prev=rgb_prev, milestone_idx=mi,
            )
            assert torch.equal(ps_i, all_ps[:, mi]) and torch.equal(pm_i, all_pm[:, mi])

    # Full zero-grad check across ALL trainable submodules including all 4 critics & all 3 milestones
    dino_seq = torch.randn(b, h, GRID_H * GRID_W, DINO_DIM).half()
    dep_seq = torch.randn(b, h, DEPTH_CH, GRID_H, GRID_W).half()
    rgb_seq = torch.rand(b, h, 3, RGB_H, RGB_W)
    prev_act = torch.randn(b, h, cfg.act_dim)
    tgt_cont = torch.empty(b, c, cfg.cont_dim).uniform_(-1.0, 1.0)
    tgt_btn = torch.randint(0, 2, (b, c, cfg.btn_dim)).float()
    chunk_flat = torch.cat([tgt_cont, tgt_btn], dim=-1).reshape(b, cfg.chunk_flat_dim)
    reward = torch.randn(b)
    done = torch.tensor([0.0, 1.0, 0.0])

    covered: set[int] = set()
    brain.zero_grad(set_to_none=True)
    _, h_pol = brain.encode_sequence(dino_seq, dep_seq, prev_act, rgb_small=rgb_seq)
    (brain.policy.flow_loss(h_pol, tgt_cont) + brain.policy.btn_loss(h_pol, tgt_cont, tgt_btn)).backward()
    covered |= _assert_all_grads_nonzero(brain.vis_enc, "v2:policy->vis_enc")
    covered |= _assert_all_grads_nonzero(brain.hist_enc, "v2:policy->hist_enc")
    covered |= _assert_all_grads_nonzero(brain.policy, "v2:policy->policy")

    brain.zero_grad(set_to_none=True)
    _, h_cr = brain.encode_sequence(dino_seq, dep_seq, prev_act, rgb_small=rgb_seq)
    l_q, l_v = brain.critic.iql_losses(h_cr, chunk_flat, reward, torch.randn(b, cfg.d_model), done)
    (l_q + l_v + 0.1 * brain.critic.cql_ood_loss(h_cr, chunk_flat, ood_chunk)).backward()
    covered |= _assert_all_grads_nonzero(brain.critic, "v2:critic->critic")

    brain.zero_grad(set_to_none=True)
    z_seq, h_wm = brain.encode_sequence(dino_seq, dep_seq, prev_act, rgb_small=rgb_seq)
    l_wm, _ = brain.world_model.loss(h_wm, chunk_flat, z_seq[:, -1], torch.randn(b, cfg.d_model), reward, done)
    l_wm.backward()
    covered |= _assert_all_grads_nonzero(brain.world_model, "v2:wm->world_model")

    brain.zero_grad(set_to_none=True)
    t_succ_all = torch.tensor([[1.0, 0.0, 0.5], [0.0, 1.0, 1.0], [1.0, 1.0, 0.0]])
    t_prog_all = torch.tensor([[0.9, 0.2, 0.5], [0.1, 0.8, 0.9], [0.8, 0.9, 0.3]])
    m_mask = torch.ones(b, 3)
    l_j, _ = brain.judge.loss(
        dino_p, depth_map, dino_p0, dep0, t_succ_all, t_prog_all,
        rgb_small=rgb_f, rgb_small_0=rgb_0, rgb_small_prev=rgb_prev,
        milestone_idx=None, milestone_mask=m_mask,
    )
    l_j.backward()
    covered |= _assert_all_grads_nonzero(brain.judge, "v2:judge->judge")
    assert all(p.grad is None for p in brain.judge.priors.parameters())
    assert covered == {id(p) for p in brain.parameters() if p.requires_grad}

    # ensure_milestones preserves existing milestones bit-exact and expands head cleanly
    with torch.no_grad():
        before_all = brain.judge.predict_all_milestones(
            dino_p, depth_map, dino_p0, dep0, rgb_small=rgb_f, rgb_small_0=rgb_0, rgb_small_prev=rgb_prev
        )
    brain.ensure_milestones(5)
    assert brain.cfg.n_milestones == 5 and brain.judge.n_milestones == 5
    assert all(not p.requires_grad for p in brain.judge.priors.parameters())
    with torch.no_grad():
        after_all = brain.judge.predict_all_milestones(
            dino_p, depth_map, dino_p0, dep0, rgb_small=rgb_f, rgb_small_0=rgb_0, rgb_small_prev=rgb_prev
        )
    for prev_t, new_t in zip(before_all, after_all):
        assert new_t.shape == (b, 5)
        assert torch.allclose(new_t[:, :3], prev_t, atol=1e-6)


def test_spatial_judge_localized_two_patch_shift_precision():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    def _make_batch(n: int, gen: torch.Generator):
        rgb0 = torch.full((n, 3, RGB_H, RGB_W), 0.2, device=device)
        rgb = rgb0.clone()
        p_t = torch.zeros(n, GRID_H * GRID_W, DINO_DIM, device=device, dtype=torch.float16)
        p0 = torch.zeros_like(p_t)
        d_t = torch.zeros(n, DEPTH_CH, GRID_H, GRID_W, device=device, dtype=torch.float16)
        y = torch.randint(0, 2, (n,), generator=gen).to(device).float()
        cys = torch.randint(12, 44, (n,), generator=gen).tolist()
        cxs = torch.randint(12, 60, (n,), generator=gen).tolist()
        for i in range(n):
            cy, cx = cys[i], cxs[i]
            rgb0[i, 2, cy - 4 : cy + 4, cx - 4 : cx + 4] = 0.9
            rgb[i, 2, cy - 4 : cy + 4, cx - 4 : cx + 4] = 0.9
            ox = 0 if float(y[i]) > 0.5 else 8  # 0px (inside) vs 8px = 2 patches (rim miss)
            rgb[i, 0, cy - 2 : cy + 2, cx + ox - 2 : cx + ox + 2] = 0.95
            p_t[i, (cy // 4) * GRID_W + (cx // 4), :32] = 1.0
            p_t[i, (cy // 4) * GRID_W + ((cx + ox) // 4), 32:64] = 1.0
        return p_t, d_t, p0, rgb, rgb0, y

    def _train_and_eval(spatial: bool) -> float:
        torch.manual_seed(0)
        g_tr = torch.Generator().manual_seed(101)
        g_ev = torch.Generator().manual_seed(202)
        judge = VisuoMotorBrain(BrainConfig(cont_dim=4, btn_dim=0, spatial_judge=spatial)).judge.to(device)
        opt = torch.optim.Adam(judge.heads.parameters(), lr=2e-3)
        for _ in range(90):
            pt, dt, p0, rgb, rgb0, y = _make_batch(32, g_tr)
            opt.zero_grad(set_to_none=True)
            loss, _ = judge.loss(pt, dt, p0, dt, y, y, rgb_small=rgb, rgb_small_0=rgb0, rgb_small_prev=rgb0)
            loss.backward()
            opt.step()
        with torch.no_grad():
            pt, dt, p0, rgb, rgb0, y = _make_batch(256, g_ev)
            p_succ, _, _, _ = judge(pt, dt, p0, dt, rgb_small=rgb, rgb_small_0=rgb0, rgb_small_prev=rgb0)
            return float(((p_succ > 0.5).float() == y).float().mean())

    spatial_acc = _train_and_eval(spatial=True)
    legacy_acc = _train_and_eval(spatial=False)
    assert spatial_acc > 0.95, f"Spatial judge failed 2-patch localized shift: acc={spatial_acc:.3f}"
    assert spatial_acc > legacy_acc + 0.25, f"Spatial ({spatial_acc:.3f}) did not clearly beat legacy 2x2 pool ({legacy_acc:.3f})"


def test_v1_checkpoint_backwards_compatible_load(tmp_path):
    torch.manual_seed(321)
    v1_cfg = BrainConfig(
        cont_dim=2, btn_dim=7, use_vjepa=False,
        use_rgb_stem=False, use_vel_delta=False, critic_ens=2, spatial_judge=False, n_milestones=1,
    )
    brain = VisuoMotorBrain(v1_cfg).eval()
    v1_cfg_dict = {
        k: v
        for k, v in brain.cfg.__dict__.items()
        if k not in {"use_rgb_stem", "use_vel_delta", "critic_ens", "critic_lcb_beta", "spatial_judge", "n_milestones"}
    }
    ckpt_path = tmp_path / "v1_brain.pt"
    torch.save({"cfg": v1_cfg_dict, "state_dict": brain.state_dict()}, ckpt_path)

    loaded = VisuoMotorBrain.load(ckpt_path, device="cpu").eval()
    assert loaded.cfg.use_rgb_stem is False
    assert loaded.cfg.use_vel_delta is False
    assert loaded.cfg.critic_ens == 2
    assert loaded.cfg.spatial_judge is False
    assert loaded.cfg.n_milestones == 1
    assert loaded.vis_enc.rgb_stem is None
    assert loaded.hist_enc.vel_proj is None
    assert len(loaded.critic.q_extra) == 0 and len(loaded.critic.q_extra_tgt) == 0

    sd1, sd2 = brain.state_dict(), loaded.state_dict()
    assert sd1.keys() == sd2.keys()
    for k in sd1:
        assert torch.equal(sd1[k], sd2[k]), f"v1 state_dict mismatch at {k}"

    dino_p, dep, _ = _fake_obs(2, seed=31)
    dino_p0, dep0, _ = _fake_obs(2, seed=32)
    with torch.no_grad():
        assert torch.equal(brain.encode_obs(dino_p, dep), loaded.encode_obs(dino_p, dep))
        for a, b_ in zip(brain.judge(dino_p, dep, dino_p0, dep0), loaded.judge(dino_p, dep, dino_p0, dep0)):
            assert torch.equal(a, b_)


def test_vel_delta_zero_init_upgrade_and_focal_judge_loss():
    torch.manual_seed(77)
    cfg = BrainConfig(cont_dim=4, btn_dim=0, use_vel_delta=False, d_model=64, n_keypoints=8, hist_len=4, chunk_len=4)
    brain = VisuoMotorBrain(cfg).eval()
    z_seq = torch.randn(3, 4, 64)
    act_seq = torch.zeros(3, 4, 4)
    with torch.no_grad():
        h_before = brain.encode_history(z_seq, act_seq)
    brain.enable_vel_delta()
    assert brain.cfg.use_vel_delta is True and brain.hist_enc.vel_proj is not None
    with torch.no_grad():
        h_after_zero_init = brain.encode_history(z_seq, act_seq)
    assert torch.allclose(h_before, h_after_zero_init, atol=1e-6), "Zero-init vel_proj must preserve step-0 outputs!"

    with torch.no_grad():
        brain.hist_enc.vel_proj.weight.fill_(0.1)
        h_moving = brain.encode_history(z_seq, act_seq)
        z_static = z_seq[:, -1:].expand_as(z_seq)
        h_static = brain.encode_history(z_static, act_seq)
    assert not torch.allclose(h_moving, h_static, atol=1e-4)

    p, d, _ = _fake_obs(4, seed=1)
    p0, d0, _ = _fake_obs(4, seed=2)
    t_succ = torch.tensor([1.0, 0.0, 1.0, 0.0])
    t_prog = torch.tensor([1.0, 0.2, 1.0, 0.1])
    loss_f, info_f = brain.judge.loss(p, d, p0, d0, t_succ, t_prog, focal_gamma=2.0, pos_weight=1.5)
    assert torch.isfinite(loss_f) and float(info_f["succ"]) > 0.0
    loss_f.backward()
    assert any(par.grad is not None and torch.isfinite(par.grad).all() for par in brain.judge.heads.parameters())
