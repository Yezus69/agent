import time

import numpy as np
import pytest
import torch

from couch.brain.visuomotor import (
    DEPTH_CH,
    DINO_DIM,
    GRID_H,
    GRID_W,
    VJEPA_DIM,
    BrainConfig,
    FlowChunkPolicy,
    TwinQChunkCritic,
    VisuoMotorArm,
    VisuoMotorBrain,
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
    _, h_t = brain.encode_sequence(dino_seq, dep_seq, prev_act, vj_seq)
    l_pol = brain.policy.flow_loss(h_t, tgt_cont, weights) + brain.policy.btn_loss(h_t, tgt_cont, tgt_btn, weights)
    l_pol.backward()
    covered |= _assert_all_grads_nonzero(brain.vis_enc, "policy->vis_enc")
    covered |= _assert_all_grads_nonzero(brain.hist_enc, "policy->hist_enc")
    covered |= _assert_all_grads_nonzero(brain.policy, "policy->policy")

    # 2. Critic step -> VisualSpatialEncoder + CausalHistoryEncoder + TwinQChunkCritic
    brain.zero_grad(set_to_none=True)
    _, h_t = brain.encode_sequence(dino_seq, dep_seq, prev_act, vj_seq)
    next_h_t = torch.randn(b, cfg.d_model)
    l_q, l_v = brain.critic.iql_losses(h_t, chunk_flat, reward, next_h_t, done)
    (l_q + l_v).backward()
    _assert_all_grads_nonzero(brain.vis_enc, "critic->vis_enc")
    _assert_all_grads_nonzero(brain.hist_enc, "critic->hist_enc")
    covered |= _assert_all_grads_nonzero(brain.critic, "critic->critic")
    assert all(p.grad is None for p in brain.critic.q1_tgt.parameters())
    assert all(p.grad is None for p in brain.critic.q2_tgt.parameters())

    # 3. World Model step -> VisualSpatialEncoder + CausalHistoryEncoder + LatentChunkWorldModel
    brain.zero_grad(set_to_none=True)
    z_seq, h_t = brain.encode_sequence(dino_seq, dep_seq, prev_act, vj_seq)
    z_next = torch.randn(b, cfg.d_model)
    l_wm, _ = brain.world_model.loss(h_t, chunk_flat, z_seq[:, -1], z_next, reward, done)
    l_wm.backward()
    _assert_all_grads_nonzero(brain.vis_enc, "wm->vis_enc")
    _assert_all_grads_nonzero(brain.hist_enc, "wm->hist_enc")
    covered |= _assert_all_grads_nonzero(brain.world_model, "wm->world_model")

    # 4. OutcomeJudgeNet step -> judge.heads (priors stay frozen)
    brain.zero_grad(set_to_none=True)
    dino_p0, dep0, _ = _fake_obs(b, seed=99)
    l_j, _ = brain.judge.loss(dino_seq[:, -1], dep_seq[:, -1], dino_p0, dep0, torch.tensor([0.0, 1.0, 0.5]), torch.tensor([0.1, 0.9, 0.4]))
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
