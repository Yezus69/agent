from __future__ import annotations

import ast
import json
from pathlib import Path
import time

import numpy as np
import pytest
import torch

from couch.adapter.env_proto import EnvSpec
from couch.brain.dual_agent import DualRateAgent
from couch.brain.frontier_oracle import FrontierOracle, OracleBudget
from couch.brain.lumine_s2 import KbmToPadMapper, build_lumine_system_prompt, parse_lumine_output
from couch.brain.nitrogen_s1 import (
    ACTION_DIM,
    ACTION_HORIZON,
    ADV_OPT,
    ConditionedNitroGenS1,
    GoalTextEncoder,
    pack_pad_to_nitrogen_action,
    unpack_nitrogen_chunk_to_pad,
)
from couch.brain.recap_trainer import ExperienceBank, RecapConfig, RecapTrainer, TrajectoryRecord, compute_episode_returns
from couch.brain.reinflow_rl import FlowNoiseHead, ReinFlowConfig, ReinFlowPolicyOptimizer
from couch.brain.value_critic import DistributionalValueNet, _spearman_corr

REPO_ROOT = Path(__file__).resolve().parents[2]
BRAIN_MODULES = (
    REPO_ROOT / "couch/brain/lumine_s2.py",
    REPO_ROOT / "couch/brain/lumine_online.py",
    REPO_ROOT / "couch/brain/frontier_oracle.py",
    REPO_ROOT / "couch/brain/value_critic.py",
    REPO_ROOT / "couch/brain/nitrogen_s1.py",
    REPO_ROOT / "couch/brain/recap_trainer.py",
    REPO_ROOT / "couch/brain/dual_agent.py",
    REPO_ROOT / "couch/brain/reinflow_rl.py",
    REPO_ROOT / "couch/brain/vjepa_wm.py",
    REPO_ROOT / "couch/brain/episodic_memory.py",
)


def test_h1_h6_ast_strict_on_2027_brain_modules():
    """H1/H6: Zero game-telemetry reads and zero SM64 level/coord hardcoding in brain modules."""
    forbidden_tokens = ("telem", "cam_yaw", "face_yaw", "judge_flags", "star_count", "king_bob", "bob-omb", "castle_grounds")
    for path in BRAIN_MODULES:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        lowered = src.lower()
        for tok in forbidden_tokens:
            assert tok not in lowered, f"Forbidden token {tok!r} found in {path.name}"
        # Verify eval script never imports FrontierOracle (H7)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "sm64" in node.module:
                raise AssertionError(f"Brain module {path.name} imports SM64 module {node.module}")

    eval_src = (REPO_ROOT / "scripts/eval_2027_rt.py").read_text(encoding="utf-8")
    assert "FrontierOracle" not in eval_src, "H7 violation: eval_2027_rt.py must never import FrontierOracle"
    eval_lum_src = (REPO_ROOT / "scripts/eval_lumine2_sm64.py").read_text(encoding="utf-8")
    assert "FrontierOracle" not in eval_lum_src and "FrontierCoach" not in eval_lum_src, (
        "H7 violation: eval_lumine2_sm64.py must never import FrontierOracle or FrontierCoach"
    )


def test_lumine_parser_and_kbm_mapper():
    raw = (
        "<|thought_start|>Cross the wooden bridge ahead.<|thought_end|>"
        "<|action_start|>18 0 0<|action_sep|> W Space<|action_sep|> W<|action_sep|> W D"
        "<|action_sep|> W<|action_sep|> W LB<|action_sep|> Ctrl<|action_end|>"
    )
    thought, slices = parse_lumine_output(raw)
    assert "wooden bridge" in thought
    assert len(slices) == 6
    assert sum(s.dx for s in slices) == 18
    assert "w" in slices[0].keys and "space" in slices[0].keys
    assert "lmb" in slices[4].keys

    spec = EnvSpec(
        name="generic3d",
        cont_dim=2,
        btn_dim=7,
        action_labels=("sx", "sy", "A", "B", "Z", "C_LEFT", "C_RIGHT", "C_DOWN", "R"),
        brief="Generic 3D manual",
        max_ticks=100,
    )
    mapper_small = KbmToPadMapper(spec, mouse_dx_thresh=8)
    pads = mapper_small.slices_to_pads(slices, n_ticks=2)
    assert len(pads) == 2
    assert pads[0][0][1] > 0.5  # forward W
    assert pads[0][1][0] == 1  # Space -> A
    assert pads[0][1][3] == 1  # dx=+18 with invert_cam_x=True pans right via C_LEFT
    assert pads[1][1][1] == 1  # LB -> B
    assert pads[1][1][2] == 1  # Ctrl -> Z
    # Default threshold must ignore tiny 18px micro-jitter instead of firing 45-deg snaps
    mapper_default = KbmToPadMapper(spec)
    pads_default = mapper_default.slices_to_pads(slices, n_ticks=2)
    assert pads_default[0][1][3] == 0 and pads_default[1][1][3] == 0
    prompt = build_lumine_system_prompt(spec, "Reach the summit", episodic_notes=["Avoid the moat"])
    assert "Avoid the moat" in prompt and "Reach the summit" in prompt
    assert "**Instructions**" in prompt and "**Key Constraints**" in prompt
    assert "Lmb" not in prompt


def test_h7_frontier_oracle_hard_lockout(tmp_path: Path):
    oracle = FrontierOracle(tmp_path, provider="claude", test_mode=True)
    with pytest.raises(RuntimeError, match="test_mode"):
        oracle.audit_progress_pair(tmp_path / "a.png", tmp_path / "b.png", "goal", "brief")
    with pytest.raises(RuntimeError, match="test_mode"):
        oracle.macro_debrief([tmp_path / "a.png"], "goal", "brief")

    budgeted = FrontierOracle(tmp_path, provider="claude", test_mode=False, budget=OracleBudget(max_audit_calls=0))
    with pytest.raises(RuntimeError, match="budget exhausted"):
        budgeted.audit_progress_pair(tmp_path / "a.png", tmp_path / "b.png", "goal", "brief")


def test_distributional_value_net_recap_loss_and_spearman():
    assert _spearman_corr([1, 2, 3, 4, 5], [0.1, 0.2, 0.4, 0.7, 0.9]) > 0.99
    assert _spearman_corr([1, 2, 3, 4, 5], [0.9, 0.7, 0.4, 0.2, 0.1]) < -0.99

    vnet = DistributionalValueNet(vis_dim=32, goal_dim=32, d_model=64, n_bins=51)
    opt = torch.optim.AdamW(vnet.parameters(), lr=3e-3)
    vis = torch.randn(16, 4, 32)
    goal = torch.randn(16, 32)
    rets = torch.linspace(-0.8, 0.9, 16)
    l0 = float(vnet.recap_loss(vis, goal, rets).item())
    for _ in range(40):
        loss = vnet.recap_loss(vis, goal, rets)
        opt.zero_grad()
        loss.backward()
        opt.step()
    l1 = float(vnet.recap_loss(vis, goal, rets).item())
    assert l1 < l0 * 0.5
    preds = vnet.expected_value(vis, goal)
    assert torch.isfinite(preds).all()


def test_action_pack_unpack_roundtrip():
    labels = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_DOWN", "R")
    cont = np.array([0.6, -0.4], dtype=np.float32)
    btn = np.array([1, 0, 1, 0, 1, 0, 1], dtype=np.uint8)
    act, mask = pack_pad_to_nitrogen_action(cont, btn, labels)
    assert act.shape == (ACTION_DIM,)
    assert mask.sum() >= 8.0
    chunk = np.repeat(act[None, :], ACTION_HORIZON, axis=0)
    c2, b2 = unpack_nitrogen_chunk_to_pad(chunk, labels, cont_dim=2, steps_per_tick=3)
    assert np.allclose(c2, cont, atol=1e-4)
    assert np.array_equal(b2, btn)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_nitrogen_s1_step0_parity_recap_reinflow_and_nonblocking_dual_agent(tmp_path: Path):
    """End-to-end GPU test: exact step-0 parity with NitroGen, RECAP, ReinFlow exact logprob, & H5 non-blocking."""
    s1 = ConditionedNitroGenS1(device="cuda:0", lora_rank=8, ode_steps=4)
    s1.eval()
    frame = np.random.randint(0, 255, size=(240, 320, 3), dtype=np.uint8)
    vis = s1.encode_frame_siglip(frame)  # (1, 256, 1024)
    noise = torch.randn((1, ACTION_HORIZON, ACTION_DIM), device="cuda:0")

    # 1. Exact step-0 parity: zero-init cond_gate + zero-init LoRA => identical to unconditional base NitroGen
    out_uncond = s1.sample_chunk(vis, goal_emb=None, initial_noise=noise)
    out_cond0 = s1.sample_chunk(vis, goal_emb=torch.randn(1, 1024, device="cuda:0"), adv_id=ADV_OPT, cfg_scale=2.0, initial_noise=noise)
    assert float((out_uncond - out_cond0).abs().max().item()) < 1e-5

    # 2. RECAP compilation smoke step
    vnet = DistributionalValueNet(vis_dim=1024, goal_dim=1024, d_model=128).to("cuda:0")
    bank = ExperienceBank()
    goal_np = np.random.randn(1024).astype(np.float32)
    for ep_i in range(2):
        t_len = 8
        rec = TrajectoryRecord(
            ep_id=-1,
            source="s2_explore",
            seed=ep_i,
            goal_text="cross bridge",
            goal_emb=goal_np,
            vis_tokens=vis.repeat(t_len, 1, 1).to(torch.float16).cpu().numpy(),
            vis_pooled=vis.float().mean(dim=1).repeat(t_len, 1).to(torch.float16).cpu().numpy(),
            actions_ng=np.full((t_len, ACTION_DIM), 0.5, dtype=np.float32),
            action_mask=np.ones(ACTION_DIM, dtype=np.float32),
            hud_rewards=np.zeros(t_len, dtype=np.float32),
            dense_progress=np.linspace(0.0, 0.8 if ep_i == 1 else 0.1, t_len, dtype=np.float32),
            success=ep_i,
            terminal_progress=0.8 if ep_i == 1 else 0.1,
        )
        bank.add(rec)
    trainer = RecapTrainer(s1, vnet, RecapConfig(value_steps=5, policy_steps=4, batch_size=4))
    vs = trainer.train_value_critic(bank)
    advs = trainer.relabel_advantages(bank)
    ps = trainer.train_policy_recap(bank)
    assert np.isfinite(vs["value_loss"]) and np.isfinite(ps["recap_loss"]) and advs["frac_opt"] > 0.0

    # Save & reload adapter cleanly
    ckpt = s1.save_adapter(tmp_path / "adapter.pt", meta={"test": True})
    meta = s1.load_adapter(ckpt)
    assert meta["test"] is True

    # 3. ReinFlow exact log-prob consistency + PPO update gradient flow
    rf = ReinFlowPolicyOptimizer(s1, ReinFlowConfig(ode_steps=4, ppo_epochs=1, minibatch_size=2))
    goal_t = torch.from_numpy(goal_np).to("cuda:0").unsqueeze(0).expand(2, -1)
    vis2 = vis.repeat(2, 1, 1)
    mask2 = torch.ones((2, ACTION_DIM), device="cuda:0")
    sample = rf.sample_sde(vis2, goal_t, mask2)
    lp_eval, ent_eval = rf.evaluate_chain_logprob(sample.chain, vis2, goal_t, mask2)
    assert float((sample.log_prob - lp_eval).abs().max().item()) < 1e-2
    rf_stats = rf.update(
        sample.chain,
        sample.log_prob,
        torch.tensor([1.0, -1.0], device="cuda:0"),
        vis2,
        goal_t,
        mask2,
    )
    assert np.isfinite(rf_stats["pg_loss"]) and np.isfinite(rf_stats["kl_anchor"])

    # 4. H5 non-blocking DualRateAgent guarantee: slow S2 sleeping 1.5s MUST NOT stall fast S1!
    spec = EnvSpec(
        name="generic3d",
        cont_dim=2,
        btn_dim=7,
        action_labels=("sx", "sy", "A", "B", "Z", "C_LEFT", "C_RIGHT", "C_DOWN", "R"),
        brief="manual",
        max_ticks=20,
    )
    genc = GoalTextEncoder(device="cuda:0")

    def slow_s2(_frame: np.ndarray) -> str:
        time.sleep(1.5)
        return "climb to summit"

    agent = DualRateAgent(spec, s1, genc, objective="explore", s2_intent_fn=slow_s2, mode="dual_async", s2_min_interval_s=0.01)
    agent.start_episode()
    try:
        # Warmup
        agent(frame)
        t0 = time.perf_counter()
        for _ in range(5):
            c, b = agent(frame)
            assert c.shape == (2,) and b.shape == (7,)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        agent.stop_episode()
    # 5 calls must finish well under 300 ms even while S2 is blocked sleeping 1500 ms!
    assert elapsed_ms < 300.0, f"H5 violation: DualRateAgent blocked on slow S2 ({elapsed_ms:.1f} ms for 5 ticks)"


def test_nitrogen_pack_unpack_no_ghost_buttons() -> None:
    from couch.brain.nitrogen_s1 import BTN_IDX, unpack_nitrogen_chunk_to_pad

    labels = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_DOWN", "R")
    chunk = np.zeros((18, 25), dtype=np.float32)
    chunk[:, 0:4] = 0.5
    # Activate ONLY unmasked/untrained secondary Xbox buttons — MUST NOT leak into B, Z, R, or C_*
    for ghost in ("EAST", "LEFT_SHOULDER", "RIGHT_TRIGGER", "RIGHT_LEFT", "RIGHT_RIGHT", "RIGHT_BOTTOM"):
        chunk[:, 4 + BTN_IDX[ghost]] = 1.0
    _, btn = unpack_nitrogen_chunk_to_pad(chunk, labels, cont_dim=2, steps_per_tick=3)
    assert btn.sum() == 0, f"untrained ghost buttons leaked into pad: {btn}"


def test_kbm_mapper_preserves_tap_edges_and_idle_hold_pulses() -> None:
    from couch.adapter.env_proto import EnvSpec
    from couch.brain.lumine_s2 import ActionSlice, KbmToPadMapper

    spec = EnvSpec(
        name="generic3d",
        cont_dim=2,
        btn_dim=7,
        action_labels=("sx", "sy", "A", "B", "Z", "C_LEFT", "C_RIGHT", "C_DOWN", "R"),
        brief="manual",
        max_ticks=20,
    )
    mapper = KbmToPadMapper(spec)
    # Rapid 30 Hz tap-release [space, "", space, "", space, ""] MUST produce alternating [1, 0, 1, 0] edges, not [1, 1, 1, 1]
    rapid_tap = [
        ActionSlice(0, 0, 0, ("space",)),
        ActionSlice(0, 0, 0, ()),
        ActionSlice(0, 0, 0, ("space",)),
        ActionSlice(0, 0, 0, ()),
        ActionSlice(0, 0, 0, ("space",)),
        ActionSlice(0, 0, 0, ()),
    ]
    a_seq = [int(b[0]) for _, b in mapper.slices_to_pads(rapid_tap, n_ticks=2)]
    a_seq += [int(b[0]) for _, b in mapper.slices_to_pads(rapid_tap, n_ticks=2)]
    assert a_seq == [1, 0, 1, 0], f"Nyquist tap aliasing regression: {a_seq}"

    # Continuous stationary hold while stick is idle must emit a release edge by tick 4 (advances modal dialogues)
    mapper.reset()
    solid_hold = [ActionSlice(0, 0, 0, ("space",)) for _ in range(6)]
    hold_seq = []
    for _ in range(3):
        hold_seq.extend(int(b[0]) for _, b in mapper.slices_to_pads(solid_hold, n_ticks=2))
    assert 0 in hold_seq and 1 in hold_seq, f"stationary hold never released for dialogue edge: {hold_seq}"


def test_recap_long_horizon_credit_propagation() -> None:
    from couch.brain.recap_trainer import compute_episode_returns

    t_len = 1000
    hud = np.zeros(t_len, dtype=np.float32)
    prog_win = np.zeros(t_len, dtype=np.float32)
    prog_win[700:] = 0.25
    ret_win = compute_episode_returns(hud, prog_win, success=0, terminal_progress=0.25)

    prog_fail = np.zeros(t_len, dtype=np.float32)
    ret_fail = compute_episode_returns(hud, prog_fail, success=0, terminal_progress=0.0)

    # Early t=0..200 navigation leading to a late milestone MUST strongly beat a zero-progress episode!
    assert float(ret_win[:200].mean()) > float(ret_fail[:200].mean()) + 0.10, (
        f"Early credit vanished: win={ret_win[:200].mean():.4f} vs fail={ret_fail[:200].mean():.4f}"
    )


def test_recap_frontier_only_adv_opt_and_strategist_reset() -> None:
    from couch.brain.lumine_s2 import EpisodicReflector
    from couch.brain.nitrogen_s1 import ADV_OPT
    from couch.brain.recap_trainer import ExperienceBank, RecapConfig, RecapTrainer, TrajectoryRecord
    from couch.brain.value_critic import DistributionalValueNet

    ref = EpisodicReflector(notes=["stale note 1", "stale note 2"])
    ref.replace_with_strategist("Dialogue requires fresh confirm taps", "Clear dialogue and enter doors")
    assert len(ref.notes) == 1 and "[STRATEGIST]" in ref.notes[0]

    # Verify failed episodes NEVER receive ADV_OPT when a frontier breakthrough exists in bank
    class _StubS1:
        device_obj = torch.device("cpu")
        def trainable_parameters(self):
            return [torch.nn.Parameter(torch.zeros(1))]

    rng = np.random.default_rng(7)
    bank = ExperienceBank(max_episodes=10)
    for idx, tp in enumerate([0.0, 0.0, 0.0, 0.30]):
        t = 20
        vp = np.cumsum(rng.normal(0, 0.5, size=(t, 1024)).astype(np.float32), axis=0).astype(np.float16)
        rec = TrajectoryRecord(
            ep_id=-1,
            source="s2_explore",
            seed=idx,
            goal_text="goal",
            goal_emb=np.ones(1024, dtype=np.float32),
            vis_tokens=np.zeros((t, 2, 1024), dtype=np.float16),
            vis_pooled=vp,
            actions_ng=rng.uniform(0, 1, size=(t, 25)).astype(np.float32),
            action_mask=np.ones(25, dtype=np.float32),
            hud_rewards=np.zeros(t, dtype=np.float32),
            dense_progress=np.linspace(0.0, tp, t, dtype=np.float32),
            success=0,
            terminal_progress=tp,
            gvl_spearman=0.8 if tp > 0 else 0.0,
        )
        bank.add(rec)

    vnet = DistributionalValueNet(vis_dim=1024, goal_dim=1024, d_model=64, n_bins=11)
    trainer = RecapTrainer(_StubS1(), vnet, RecapConfig(value_steps=10, batch_size=8))  # type: ignore[arg-type]
    trainer.train_value_critic(bank)
    trainer.relabel_advantages(bank)
    for ep in bank.episodes[:-1]:
        assert ep.adv_ids is not None and int((ep.adv_ids == ADV_OPT).sum()) == 0
    assert bank.episodes[-1].adv_ids is not None and int((bank.episodes[-1].adv_ids == ADV_OPT).sum()) > 0


def test_recap_penalizes_retreat_and_masks_exit_valleys() -> None:
    from couch.brain.nitrogen_s1 import ADV_NEG, ADV_OPT
    from couch.brain.recap_trainer import ExperienceBank, RecapConfig, RecapTrainer, TrajectoryRecord, compute_episode_returns
    from couch.brain.value_critic import DistributionalValueNet

    # Simulate entering a room (0.30), retreating back out (0.10), then re-entering and reaching 0.50
    t_len = 200
    prog = np.zeros(t_len, dtype=np.float32)
    prog[40:70] = 0.30
    prog[70:110] = 0.10  # retreat valley!
    prog[110:150] = 0.30
    prog[150:] = 0.50
    ret = compute_episode_returns(np.zeros(t_len, dtype=np.float32), prog, success=0, terminal_progress=0.50)
    assert float(ret[75:105].mean()) < float(ret[45:60].mean()) - 0.10, (
        f"Retreat valley got higher return than forward entry: valley={ret[75:105].mean():.3f} vs forward={ret[45:60].mean():.3f}"
    )

    class _StubS1:
        device_obj = torch.device("cpu")
        def trainable_parameters(self):
            return [torch.nn.Parameter(torch.zeros(1))]

    rng = np.random.default_rng(11)
    bank = ExperienceBank(max_episodes=5)
    vp = np.cumsum(rng.normal(0, 0.5, size=(t_len, 1024)).astype(np.float32), axis=0).astype(np.float16)
    bank.add(
        TrajectoryRecord(
            ep_id=-1,
            source="s2_explore",
            seed=1,
            goal_text="goal",
            goal_emb=np.ones(1024, dtype=np.float32),
            vis_tokens=np.zeros((t_len, 2, 1024), dtype=np.float16),
            vis_pooled=vp,
            actions_ng=rng.uniform(0, 1, size=(t_len, 25)).astype(np.float32),
            action_mask=np.ones(25, dtype=np.float32),
            hud_rewards=np.zeros(t_len, dtype=np.float32),
            dense_progress=prog,
            success=0,
            terminal_progress=0.50,
            gvl_spearman=0.7,
        )
    )
    vnet = DistributionalValueNet(vis_dim=1024, goal_dim=1024, d_model=64, n_bins=11)
    trainer = RecapTrainer(_StubS1(), vnet, RecapConfig(value_steps=5, batch_size=8))  # type: ignore[arg-type]
    trainer.relabel_advantages(bank)
    ids = bank.episodes[0].adv_ids
    assert ids is not None
    # Every tick inside the retreat valley [70:110] MUST NOT be ADV_OPT!
    assert int((ids[70:110] == ADV_OPT).sum()) == 0
    assert int((ids[150:] == ADV_OPT).sum()) > 0 or int((ids[70:110] == ADV_NEG).sum()) > 0


def test_vjepa_latent_world_model_train_and_score(tmp_path: Path) -> None:
    from couch.brain.recap_trainer import ExperienceBank, TrajectoryRecord
    from couch.brain.value_critic import DistributionalValueNet
    from couch.brain.vjepa_wm import LatentWorldModel, WorldModelTrainConfig, train_vjepa_world_model

    rng = np.random.default_rng(17)
    bank = ExperienceBank(max_episodes=5)
    t_len = 24
    for s in range(2):
        bank.add(
            TrajectoryRecord(
                ep_id=-1,
                source="s1_reinflow",
                seed=s,
                goal_text="goal",
                goal_emb=rng.normal(0, 1, size=1024).astype(np.float32),
                vis_tokens=None,
                vis_pooled=rng.normal(0, 0.3, size=(t_len, 1024)).astype(np.float16),
                actions_ng=rng.uniform(0, 1, size=(t_len, ACTION_DIM)).astype(np.float32),
                action_mask=np.ones(ACTION_DIM, dtype=np.float32),
                hud_rewards=np.zeros(t_len, dtype=np.float32),
                dense_progress=np.linspace(0.0, 0.4 * (s + 1), t_len, dtype=np.float32),
                success=0,
                terminal_progress=0.4 * (s + 1),
            )
        )
    wm = LatentWorldModel(d_model=64, horizon_ticks=3)
    stats = train_vjepa_world_model(
        bank, wm, cfg=WorldModelTrainConfig(steps=6, batch_size=8, horizon_ticks=3, vjepa_samples=0), use_vjepa_teacher=False, device="cpu"
    )
    assert np.isfinite(stats["wm_loss"]) and stats["vis_cos"] > -1.0
    ckpt = wm.save(tmp_path / "wm.pt", meta={"ok": True})
    wm2 = LatentWorldModel.load(ckpt, device="cpu")
    vnet = DistributionalValueNet(vis_dim=1024, goal_dim=1024, d_model=64, n_bins=11)
    scores = wm2.score_candidates(torch.randn(1, 4, 1024), torch.randn(4, ACTION_HORIZON, ACTION_DIM), torch.randn(1, 1024), vnet=vnet)
    assert scores.shape == (4,) and torch.isfinite(scores).all()


def test_visual_episodic_memory_and_frontier_clip(tmp_path: Path) -> None:
    from couch.brain.episodic_memory import VisualEpisodicMemory, extract_frontier_failure_clip

    # H7 lockout under test_mode=True
    mem_test = VisualEpisodicMemory(test_mode=True)
    with pytest.raises(RuntimeError, match="test_mode"):
        mem_test.record(np.ones(1024, dtype=np.float32), scene_summary="bridge", what_failed="fell", next_tactic="stay left")
    assert mem_test.format_for_scene(np.ones(1024, dtype=np.float32)) == []

    # Visual-keyed separation WITH high-cosine shared mean shift (simulating real SigLIP2 narrow cone!)
    rng = np.random.default_rng(19)
    shared_mu = np.ones(1024, dtype=np.float32) * 5.0
    k_a = shared_mu + rng.normal(0, 1, size=1024).astype(np.float32)
    k_b = shared_mu + rng.normal(0, 1, size=1024).astype(np.float32)
    mem = VisualEpisodicMemory(test_mode=False, ref_mu=shared_mu)
    mem.record(k_a, scene_summary="bridge", what_failed="fell right", next_tactic="stay left", subgoals=["hug left", "cross"])
    mem.record(k_b, scene_summary="summit", what_failed="hit front", next_tactic="flank behind")
    assert len(mem.entries) == 2, "Mean-centered memory must keep distinct scenes separate even in narrow cosine cone!"
    hits_a = mem.format_for_scene(k_a)
    hits_b = mem.format_for_scene(k_b)
    assert len(hits_a) == 1 and "stay left" in hits_a[0] and "flank behind" not in hits_a[0]
    assert len(hits_b) == 1 and "flank behind" in hits_b[0]
    p = mem.save(tmp_path / "mem.json")
    mem2 = VisualEpisodicMemory(test_mode=False)
    assert mem2.load(p) == 2 and mem2.ref_mu is not None
    assert len(mem2.format_for_scene(k_a)) == 1 and "stay left" in mem2.format_for_scene(k_a)[0]

    # extract_frontier_failure_clip must pick the latest real frontier peak, never an early noisy spike
    frms = np.zeros((200, 64, 64, 3), dtype=np.uint8)
    vp = np.ones((200, 1024), dtype=np.float16)
    prog = np.zeros(200, dtype=np.float32)
    prog[20] = 0.30  # noisy early spike
    prog[120:160] = 0.30  # real late frontier
    _, _, t_pk, _ = extract_frontier_failure_clip(frms, vp, prog, tmp_path / "fclip.png")
    assert t_pk >= 120, f"Picked early noise spike t={t_pk} instead of real late frontier!"


def test_vjepa_ensemble_lcb_offline_imagination() -> None:
    from couch.brain.recap_trainer import ExperienceBank, TrajectoryRecord
    from couch.brain.vjepa_wm import EnsembleLatentWorldModel, WorldModelTrainConfig, train_vjepa_ensemble

    rng = np.random.default_rng(23)
    bank = ExperienceBank(max_episodes=4)
    t_len = 20
    for s in range(2):
        bank.add(
            TrajectoryRecord(
                ep_id=-1,
                source="s1_reinflow",
                seed=s,
                goal_text="goal",
                goal_emb=rng.normal(0, 1, size=1024).astype(np.float32),
                vis_tokens=None,
                vis_pooled=rng.normal(0, 0.3, size=(t_len, 1024)).astype(np.float16),
                actions_ng=rng.uniform(0, 1, size=(t_len, ACTION_DIM)).astype(np.float32),
                action_mask=np.ones(ACTION_DIM, dtype=np.float32),
                hud_rewards=np.zeros(t_len, dtype=np.float32),
                dense_progress=np.linspace(0.0, 0.5, t_len, dtype=np.float32),
                success=0,
                terminal_progress=0.5,
            )
        )
    ens = EnsembleLatentWorldModel(k_members=3, d_model=64, horizon_ticks=3)
    st = train_vjepa_ensemble(
        bank, ens, cfg=WorldModelTrainConfig(steps=6, batch_size=8, horizon_ticks=3, vjepa_samples=0), use_vjepa_teacher=False, device="cpu"
    )
    assert np.isfinite(st["wm_loss"]) and st["k_members"] == 3.0
    nv, ep_std, pa = ens.predict_with_uncertainty(torch.randn(4, 4, 1024), torch.randn(4, ACTION_HORIZON, ACTION_DIM), torch.randn(4, 1024))
    assert nv.shape == (4, 1024) and ep_std.shape == (4,) and float(ep_std.min().item()) >= 0.0 and pa.shape == (4,)


def test_lumine_non_destructive_accumulator_shift_prompt_and_async_h5() -> None:
    from couch.brain.lumine_s2 import ActionSlice, LumineStepOutput, LumineStreamingActor

    spec = EnvSpec(
        name="generic3d",
        cont_dim=2,
        btn_dim=7,
        action_labels=("sx", "sy", "A", "B", "Z", "C_LEFT", "C_RIGHT", "C_DOWN", "R"),
        brief=(
            "GAME: Test Platformer (Console), a 3D platformer.\n"
            "CONTROLS (stick, A, B, Z):\n"
            "- A: jump\n"
            "- B: attack\n"
            "MOVES:\n"
            "- Long jump: press Z, then A.\n"
            "- Read sign: press B; A or B scrolls.\n"
        ),
        max_ticks=50,
    )
    prompt = build_lumine_system_prompt(spec, "Collect the target")
    assert "CONTROLS (stick" not in prompt
    assert "press Ctrl, then Space" in prompt
    assert "press LB; Space or LB scrolls" in prompt
    assert "Lmb" not in prompt

    # Non-destructive residual accumulator: dx=300 across 2 chunks with thresh=120 fires 2 snaps & keeps +60 residual
    mapper = KbmToPadMapper(spec, mouse_dx_thresh=120)
    big_sweep = [ActionSlice(50, 0, 0, ("w", "shift")) for _ in range(6)]  # total dx=300, 150/tick
    pads1 = mapper.slices_to_pads(big_sweep, n_ticks=2)
    # Shift preserves full run speed 1.0 (not 0.5)
    assert pads1[0][0][1] > 0.99
    # Tick 0: +150 >= 120 -> fire C_LEFT, residual=+30, cooldown=1; Tick 1: +150 -> accum=180, cooldown->0
    assert pads1[0][1][3] == 1 and pads1[1][1][3] == 0
    assert abs(mapper._dx_accum - 180.0) < 1e-5
    # Next idle chunk: Tick 0 fires second C_LEFT from preserved residual (180 >= 120 -> residual=60)
    idle_walk = [ActionSlice(0, 0, 0, ("w", "alt")) for _ in range(6)]
    pads2 = mapper.slices_to_pads(idle_walk, n_ticks=2)
    assert pads2[0][1][3] == 1
    assert abs(pads2[0][0][1] - 0.5) < 1e-4  # Alt slows walk to 0.5

    # Value critic must have zero SM64 stage hardcoding (H6)
    vc_src = (REPO_ROOT / "couch/brain/value_critic.py").read_text(encoding="utf-8").lower()
    for banned in ("courtyard", "boss summit", "entered interior", "wooden bridge", "coin counter"):
        assert banned not in vc_src, f"H6 stage hardcoding {banned!r} still in value_critic.py"

    # H5 non-blocking async actor: slow client sleeping 0.4s must NOT stall 10 Hz __call__
    class _SlowMockClient:
        reasoning_rounds = 15

        def reset(self) -> None:
            pass

        def step(self, frame_rgb: np.ndarray, system_prompt: str, *, directive: str = "") -> LumineStepOutput:
            time.sleep(0.4)
            return LumineStepOutput(
                raw="<|action_start|>0 0 0<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_end|>",
                thought="",
                slices=[ActionSlice(0, 0, 0, ("w",)) for _ in range(6)],
                latency_ms=400.0,
            )

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    with LumineStreamingActor(_SlowMockClient(), spec, "Explore", async_mode=True) as actor:  # type: ignore[arg-type]
        actor.reset_episode()
        t0 = time.perf_counter()
        for _ in range(8):
            c, b = actor(frame)
            assert c.shape == (2,) and b.shape == (7,)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert dt_ms < 50.0, f"H5 violation: async LumineStreamingActor blocked ({dt_ms:.1f} ms for 8 ticks)"
        time.sleep(0.5)
        c_after, _ = actor(frame)
        assert c_after[1] > 0.9, "Completed async chunk was not delivered to playback queue"


def test_lumine_async_stop_race_jitter_pipeline_and_client_resilience() -> None:
    from couch.brain.lumine_s2 import (
        ActionSlice,
        LumineS2Client,
        LumineStepOutput,
        LumineStreamingActor,
        TacticalDirector,
    )

    spec = EnvSpec(
        name="generic3d",
        cont_dim=2,
        btn_dim=7,
        action_labels=("sx", "sy", "A", "B", "Z", "C_LEFT", "C_RIGHT", "C_DOWN", "R"),
        brief="GAME: Generic",
        max_ticks=50,
    )
    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    # 1) H5 guard: async_mode=True must reject synchronous TacticalDirector
    class _FastClient:
        reasoning_rounds = 15

        def reset(self) -> None:
            pass

        def step(self, frame_rgb: np.ndarray, system_prompt: str, *, directive: str = "") -> LumineStepOutput:
            return LumineStepOutput(
                raw="<|action_start|>0 0 0<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_end|>",
                thought="",
                slices=[ActionSlice(0, 0, 0, ("w",)) for _ in range(6)],
                latency_ms=5.0,
            )

    with pytest.raises(ValueError, match="H5"):
        LumineStreamingActor(_FastClient(), spec, "Explore", async_mode=True, director=TacticalDirector())  # type: ignore[arg-type]

    # 2) stop_episode() race cancellation: immediate stop after submit must never deadlock or wedge _inflight
    with LumineStreamingActor(_FastClient(), spec, "Explore", async_mode=True) as actor:  # type: ignore[arg-type]
        for _ in range(50):
            actor.reset_episode()
            actor(frame)
            t0 = time.perf_counter()
            actor.stop_episode(timeout_s=0.5)
            assert (time.perf_counter() - t0) < 0.25, "stop_episode() deadlocked on unstarted pending request"
            assert not actor._inflight
        # Actor must remain fully alive for subsequent episodes
        actor.reset_episode()
        actor(frame)
        time.sleep(0.05)
        c, _ = actor(frame)
        assert c[1] > 0.9

    # 3) Async pipeline under 60ms/120ms jitter (<200ms period): zero dropped ticks and minimal startup-only idle
    class _JitterClient:
        reasoning_rounds = 15

        def __init__(self) -> None:
            self.calls = 0

        def reset(self) -> None:
            self.calls = 0

        def step(self, frame_rgb: np.ndarray, system_prompt: str, *, directive: str = "") -> LumineStepOutput:
            self.calls += 1
            lat = 0.06 if (self.calls % 2 == 1) else 0.12
            time.sleep(lat)
            return LumineStepOutput(
                raw="<|action_start|>0 0 0<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_end|>",
                thought="",
                slices=[ActionSlice(0, 0, 0, ("w",)) for _ in range(6)],
                latency_ms=lat * 1000.0,
            )

    with LumineStreamingActor(_JitterClient(), spec, "Explore", ticks_per_query=2, async_mode=True) as act_j:  # type: ignore[arg-type]
        act_j.reset_episode()
        for _ in range(24):
            t0 = time.perf_counter()
            act_j(frame)
            rem = 0.10 - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)
        act_j.stop_episode()
        st = act_j.stats()
        dropped = st["n_queries"] * 2 - st["action_ticks"] - len(act_j._queue)
        assert dropped == 0, f"Async pipeline dropped {dropped} action ticks"
        assert st["idle_ticks"] <= 3, f"Spurious jitter idle ticks: {st['idle_ticks']}"

    # 4) KbmToPadMapper cooldown vs idle decay: dx=246 (>2x thresh=120) must fire BOTH snaps
    mapper = KbmToPadMapper(spec, mouse_dx_thresh=120)
    sweep = [ActionSlice(41, 0, 0, ("w",)) for _ in range(6)]  # total dx=246
    p1 = mapper.slices_to_pads(sweep, n_ticks=2)
    idle = [ActionSlice(0, 0, 0, ("w",)) for _ in range(6)]
    p2 = mapper.slices_to_pads(idle, n_ticks=2)
    assert int(p1[0][1][3]) + int(p1[1][1][3]) + int(p2[0][1][3]) + int(p2[1][1][3]) == 2

    # 5) LumineS2Client: reset retries transient HTTP 409, and failed step preserves _obs_idx
    class _FakeResp:
        def __init__(self, code: int, payload: dict | None = None) -> None:
            self.status_code = code
            self._payload = payload or {}

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self) -> dict:
            return self._payload

    class _FakeSession:
        def __init__(self) -> None:
            self.reset_calls = 0
            self.step_calls = 0

        def post(self, url: str, **kwargs):
            if url.endswith("/reset"):
                self.reset_calls += 1
                return _FakeResp(409 if self.reset_calls < 3 else 200)
            self.step_calls += 1
            if self.step_calls == 1:
                return _FakeResp(500)
            return _FakeResp(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": "<|action_start|>0 0 0<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_end|>"
                            }
                        }
                    ]
                },
            )

        def close(self) -> None:
            pass

    client = LumineS2Client()
    client._session.close()
    client._session = _FakeSession()  # type: ignore[assignment]
    client.reset(retries=5, retry_delay_s=0.01)
    assert client._session.reset_calls == 3  # type: ignore[attr-defined]
    assert client._obs_idx == 0
    out_err = client.step(frame, "sys")
    assert out_err.error is not None and client._obs_idx == 0
    out_ok = client.step(frame, "sys")
    assert out_ok.error is None and client._obs_idx == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU HUD test")
def test_pixel_outcome_sense_16x9_hud_accuracy() -> None:
    from couch.adapter.sm64_unified import Sm64UnifiedEnv
    from couch.brain.value_critic import PixelOutcomeSense

    with Sm64UnifiedEnv(gpu=0, max_ticks=15, framebuffer=(640, 360)) as env:
        frames = [env.reset(3001)]
        for _ in range(10):
            f, _, _ = env.step(np.array([0.0, 1.0], dtype=np.float32), np.zeros(7, dtype=np.uint8))
            frames.append(f)
    arr = np.stack(frames, axis=0)
    sense = PixelOutcomeSense("sm64", device="cuda:0")
    try:
        res = sense.score_episode(arr)
        assert res["rewards"].shape == (len(arr) - 1,)
        assert sense._hud is not None
        # Verify final frame decoded stars=0 cleanly under 16:9 HUD projection (naive resize failed to -1)
        assert int(sense._hud._c_stars[0]) == 0
    finally:
        sense.close()


def test_lumine_online_trace_capture_prompt_strip_and_pixel_analyzer(tmp_path: Path) -> None:
    from couch.brain.lumine_online import (
        analyze_pixel_trace,
        parse_sash_mtp_metrics,
        save_episode_trace,
        select_keyframe_indices,
    )
    from couch.brain.lumine_s2 import (
        ActionSlice,
        LumineStepOutput,
        LumineStreamingActor,
        build_lumine_system_prompt,
        strip_lessons_block,
    )

    spec = EnvSpec(
        name="generic3d",
        cont_dim=2,
        btn_dim=7,
        action_labels=("sx", "sy", "A", "B", "Z", "C_LEFT", "C_RIGHT", "C_DOWN", "R"),
        brief="GAME: Generic\nMOVES:\n- Jump: press A.",
        max_ticks=60,
    )
    clean_p = build_lumine_system_prompt(spec, "Reach goal", episodic_notes=())
    notes_p = build_lumine_system_prompt(
        spec,
        "Reach goal",
        episodic_notes=["Tap Space cleanly to clear dialogue.", "Avoid hazards."],
    )
    assert "**Lessons from recent attempts**" in notes_p
    assert "**Lessons from recent attempts**" not in clean_p
    assert strip_lessons_block(notes_p) == clean_p, "Context distillation prompt strip must match clean base prompt exactly"

    class _TraceClient:
        reasoning_rounds = 15

        def __init__(self) -> None:
            self.n = 0

        def reset(self) -> None:
            self.n = 0

        def step(self, frame_rgb: np.ndarray, system_prompt: str, *, directive: str = "") -> LumineStepOutput:
            idx = self.n
            self.n += 1
            th = "Plan ahead." if idx == 0 else ""
            raw = (
                (f"<|thought_start|>{th}<|thought_end|>" if th else "")
                + "<|action_start|>0 0 0<|action_sep|> W<|action_sep|> W<|action_sep|> W"
                "<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_end|><|im_end|>"
            )
            return LumineStepOutput(
                raw=raw,
                thought=th,
                slices=[ActionSlice(0, 0, 0, ("w",)) for _ in range(6)],
                latency_ms=12.5,
                reasoning_emitted=bool(th),
                obs_idx=idx,
            )

    # Synthetic 80-frame episode: normal -> text box [10..24] cleared at 25 -> fade [40..44] -> scene cut at 45 -> moving
    rng = np.random.default_rng(101)
    frames = np.zeros((80, 360, 640, 3), dtype=np.uint8)
    for t in range(80):
        if 40 <= t <= 44:
            frames[t] = 4  # dark fade
        elif 10 <= t <= 24:
            frames[t] = 100  # static text box
        else:
            frames[t] = np.clip((t * 7) % 200 + 35, 35, 240)
            frames[t, :, :200, 0] = int((t * 19) % 255)
    tb_mask = np.zeros(80, dtype=bool)
    tb_mask[10:25] = True
    hud_det = {
        "text_box_mask": tb_mask,
        "obj_pos_ticks": [],
        "prog_pos_ticks": [60],
        "hurt_ticks": [],
        "dead_ticks": [],
        "objective_up": 0.0,
        "progress_up": 1.0,
        "hurt": 0.0,
        "deaths": 0.0,
    }
    events = analyze_pixel_trace(frames, hud_det, hz=10.0)
    assert 45 in events.scene_cut_ticks, f"Missed scene cut: {events.scene_cut_ticks}"
    assert 25 in events.text_box_clears, f"Missed text clear: {events.text_box_clears}"
    k_idxs = select_keyframe_indices(len(frames), events, num_frames=16)
    assert len(k_idxs) == 16 and k_idxs == sorted(k_idxs) and k_idxs[0] == 0 and k_idxs[-1] == 79

    with LumineStreamingActor(_TraceClient(), spec, "Reach goal", episodic_notes=["hint"], async_mode=False) as actor:  # type: ignore[arg-type]
        actor.reset_episode(episodic_notes=["hint"])
        for t in range(12):
            actor(frames[t])
        assert len(actor.trace_turns) == 6
        assert actor.trace_turns[0].has_thought and actor.trace_turns[0].obs_idx == 0
        assert not actor.trace_turns[0].raw.endswith("<|im_end|>")
        meta = save_episode_trace(
            tmp_path / "ep0",
            frames,
            actor.trace_turns,
            events,
            ep_id="r1_e0",
            round_idx=1,
            seed=1,
            hypothesis_name="h0",
            training_notes=["hint"],
            actor_stats=actor.stats(),
            hz=10.0,
        )
        assert Path(meta["sheet_path"]).exists()
        assert (tmp_path / "ep0" / "frames_jpg" / "obs_0000.jpg").exists()

    # SASH jsonl MTP parser check
    sash_log = tmp_path / "sash.jsonl"
    sash_log.write_text(
        "\n".join(
            [
                json.dumps({"event": "startup"}),
                json.dumps(
                    {
                        "event": "request",
                        "accept_rate": 0.75,
                        "total_ms": 68.0,
                        "decode_guard": {"retries": 0},
                        "mtp_phase_metrics": {
                            "phase_counts": {
                                "action": {"proposed": 12, "accepted": 9},
                                "reasoning": {"proposed": 4, "accepted": 3},
                            }
                        },
                    }
                ),
                json.dumps(
                    {
                        "event": "request",
                        "accept_rate": 0.50,
                        "total_ms": 92.0,
                        "decode_guard": {"retries": 1},
                        "mtp_phase_metrics": {
                            "phase_counts": {
                                "action": {"proposed": 8, "accepted": 4},
                                "reasoning": {"proposed": 0, "accepted": 0},
                            }
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    mtp = parse_sash_mtp_metrics(sash_log, start_line=0)
    assert mtp["n_requests"] == 2
    assert abs(mtp["mtp_action_accept"] - (13 / 20)) < 1e-3
    assert abs(mtp["mtp_reasoning_accept"] - 0.75) < 1e-3
    assert mtp["decode_retries_total"] == 1


def test_frontier_coach_parsing_h7_lockout_and_stratified_replay_bank(tmp_path: Path) -> None:
    import random

    from couch.brain.lumine_online import (
        FrontierCoach,
        FrontierReplayBank,
        PixelTraceEvents,
        extract_windows_from_episode,
        parse_coach_verdict,
    )

    # H7 hard lockout
    c_test = FrontierCoach(tmp_path / "c1", test_mode=True)
    with pytest.raises(RuntimeError, match="test_mode"):
        c_test.review_round(1, [{"ep_id": "e0", "sheet_path": str(tmp_path / "x.png")}], objective="g", kbm_guide="g", kbm_brief="b")

    c_cap = FrontierCoach(tmp_path / "c2", test_mode=False, max_calls=0)
    with pytest.raises(RuntimeError, match="call budget"):
        c_cap.review_round(1, [{"ep_id": "e0", "sheet_path": str(tmp_path / "x.png")}], objective="g", kbm_guide="g", kbm_brief="b")

    # Strict verdict parsing with clamping, bad windows, unranked fallback, hypothesis dedup
    raw_resp = """```json
    {
      "round_diagnosis": "Ep0 cleared the modal box and entered interior; ep1 stalled.",
      "episodes": [
        {
          "ep_id": "r1_e0", "rank": 1, "progress_score": 1.4, "beat_reference": true,
          "milestone_reached": "entered_interior",
          "good_windows": [
            {"t_start_s": -5.0, "t_end_s": 25.0, "weight": 1.5, "reason": "good nav + clear"},
            {"t_start_s": 26.0, "t_end_s": 26.5, "weight": 1.0, "reason": "too short should drop"}
          ],
          "bad_windows": [
            {"t_start_s": 18.0, "t_end_s": 40.0, "reason": "stalled"}
          ]
        }
      ],
      "next_hypotheses": [
        {"name": "h1", "notes": ["Tap Space cleanly on modal boxes."]},
        {"name": "h1_dup", "notes": ["Tap Space cleanly on modal boxes."]},
        {"name": "h2", "notes": ["Explore side doorway after entering main hall."]}
      ]
    }
    ```"""
    v = parse_coach_verdict(raw_resp, {"r1_e0": 40.0, "r1_e1": 40.0})
    assert v.episodes["r1_e0"].progress_score == 1.0  # clamped
    assert len(v.episodes["r1_e0"].good_windows) == 1
    assert v.episodes["r1_e0"].good_windows[0].t_start_s == 0.0
    assert "r1_e1" in v.episodes and v.episodes["r1_e1"].progress_score == 0.0
    assert len(v.next_hypotheses) == 2

    # Build a synthetic trace dir with 80 turns (0.0s .. 39.5s @ 0.5s) and verify bad-window exclusion & prior thoughts
    ep_dir = tmp_path / "ep_trace"
    ep_dir.mkdir()
    turns = []
    for k in range(80):
        t_s = k * 0.5
        has_th = (k % 15 == 0)
        raw = (
            ("<|thought_start|>Checking ahead.<|thought_end|>" if has_th else "")
            + "<|action_start|>0 0 0<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_end|>"
        )
        turns.append(
            {
                "obs_idx": k,
                "req_tick": int(t_s * 10),
                "apply_tick": int(t_s * 10),
                "t_s": t_s,
                "raw": raw,
                "thought": "Checking ahead." if has_th else "",
                "has_thought": has_th,
                "image_path": str(ep_dir / f"f_{k}.jpg"),
            }
        )
    (ep_dir / "turns.json").write_text(json.dumps(turns), encoding="utf-8")
    events = PixelTraceEvents(
        n_frames=400,
        hz=10.0,
        duration_s=40.0,
        text_box_frac=0.1,
        stall_frac=0.2,
        fade_ticks=[],
        scene_cut_ticks=[120],
        text_box_starts=[30],
        text_box_clears=[60],
        hud_obj_ticks=[],
        hud_prog_ticks=[],
        hud_hurt_ticks=[],
        hud_dead_ticks=[],
        hud_summary={},
        stall_mask=[False] * 400,
    )
    pos, neg = extract_windows_from_episode(ep_dir, v.episodes["r1_e0"], events, round_idx=1, window_frames=10, stride_frames=8)
    assert len(pos) >= 2 and len(neg) == 1
    # Ensure NO supervised turn in any positive window fell inside bad_window [18.0, 40.0]
    for w in pos:
        assert w.t_end_s < 18.0, f"Bad-window turn leaked into positive window: {w.t_start_s}..{w.t_end_s}"
    assert any(w.event_tag in ("scene_cut", "text_clear") for w in pos)

    # Stratified replay bank: Round 1 (early tier) + Round 2 (higher tier) -> 60/40 mix includes BOTH rounds!
    bank = FrontierReplayBank(max_per_bucket=8)
    bank.add_windows(pos, neg)
    v2 = parse_coach_verdict(
        json.dumps(
            {
                "round_diagnosis": "r2",
                "episodes": [
                    {
                        "ep_id": "r2_e0",
                        "rank": 1,
                        "progress_score": 0.4,
                        "beat_reference": False,
                        "milestone_reached": "stage2",
                        "good_windows": [{"t_start_s": 0.0, "t_end_s": 16.0, "weight": 1.2, "reason": "r2"}],
                        "bad_windows": [],
                    }
                ],
                "next_hypotheses": [],
            }
        ),
        {"r2_e0": 40.0},
    )
    pos2, _ = extract_windows_from_episode(ep_dir, v2.episodes["r2_e0"], events, round_idx=2, window_frames=10, stride_frames=8)
    bank.add_windows(pos2)
    batch = bank.sample_round_batch(round_idx=2, n_samples=20, new_frac=0.60, rng=random.Random(7))
    r1_cnt = sum(1 for w in batch if w.round_idx == 1)
    r2_cnt = sum(1 for w in batch if w.round_idx == 2)
    assert r1_cnt > 0 and r2_cnt > 0, f"Stratified replay failed to mix rounds: r1={r1_cnt}, r2={r2_cnt}"
    saved = bank.save(tmp_path / "bank.json")
    bank2 = FrontierReplayBank.load(saved)
    assert bank2.total_positive() == bank.total_positive()

    # Verify dict-keyed episodes parse cleanly & 0 matched episodes raises ValueError
    dict_verdict = parse_coach_verdict(
        json.dumps(
            {
                "round_diagnosis": "dict format",
                "episodes": {
                    "r1_e0": {"rank": 1, "progress_score": 0.3, "milestone_reached": "ok", "good_windows": [], "bad_windows": []}
                },
                "next_hypotheses": [],
            }
        ),
        {"r1_e0": 40.0},
    )
    assert dict_verdict.episodes["r1_e0"].progress_score == 0.3
    with pytest.raises(ValueError, match="matched 0"):
        parse_coach_verdict('{"round_diagnosis": "", "episodes": []}', {"r1_e0": 40.0})

    # Pure-pixel modal-advance rescue: active button press inside a bad_window IS rescued; passive scroll is NOT
    ep_modal = tmp_path / "ep_modal"
    ep_modal.mkdir()
    m_turns = []
    for k in range(60):
        t_s = k * 0.2
        pressed = (20 <= k <= 26)  # button press around t=4.0..5.2s
        raw = "<|action_start|>0 0 0<|action_sep|> Space<|action_sep|><|action_sep|> Space<|action_sep|><|action_sep|><|action_sep|><|action_end|>" if pressed else "<|action_start|>0 0 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|>"
        pads = [[0.0, 0.0, 1 if pressed else 0, 0, 0, 0, 0, 0, 0]] * 2
        m_turns.append(
            {
                "obs_idx": k,
                "req_tick": int(round(t_s * 10)),
                "apply_tick": int(round(t_s * 10)),
                "t_s": round(t_s, 2),
                "raw": raw,
                "thought": "",
                "has_thought": False,
                "pads": pads,
                "image_path": str(ep_modal / f"f_{k}.jpg"),
            }
        )
    (ep_modal / "turns.json").write_text(json.dumps(m_turns), encoding="utf-8")
    m_events = PixelTraceEvents(
        n_frames=120,
        hz=10.0,
        duration_s=12.0,
        text_box_frac=0.8,
        stall_frac=0.5,
        fade_ticks=[],
        scene_cut_ticks=[],
        text_box_starts=[10],
        text_box_clears=[54],  # t=5.4s (after active Space press -> SHOULD rescue)
        modal_advance_ticks=[100],  # t=10.0s (no button pressed -> MUST NOT rescue!)
        hud_obj_ticks=[],
        hud_prog_ticks=[],
        hud_hurt_ticks=[],
        hud_dead_ticks=[],
        hud_summary={},
        stall_mask=[False] * 120,
    )
    bad_all = parse_coach_verdict(
        json.dumps(
            {
                "round_diagnosis": "slow modal",
                "episodes": [
                    {
                        "ep_id": "m0",
                        "rank": 1,
                        "progress_score": 0.1,
                        "good_windows": [],
                        "bad_windows": [{"t_start_s": 0.0, "t_end_s": 12.0, "reason": "slow modal"}],
                    }
                ],
                "next_hypotheses": [],
            }
        ),
        {"m0": 12.0},
    ).episodes["m0"]
    m_pos, m_neg = extract_windows_from_episode(ep_modal, bad_all, m_events, round_idx=1, window_frames=12)
    assert len(m_pos) == 1 and m_pos[0].event_tag == "text_clear", f"Expected 1 rescued modal clear, got {m_pos}"
    assert m_pos[0].t_start_s <= 5.4 <= m_pos[0].t_end_s + 0.5
    # And negative window must NOT overlap the rescued active-press span!
    for nw in m_neg:
        assert not (nw.t_start_s <= 5.0 <= nw.t_end_s)

    # Stratified within-round sampling must give event buckets boosted share against 20:1 navigate pool
    # WITHOUT over-repeating a 1-window bucket 8x-11x (which causes LoRA KL collapse).
    sb = FrontierReplayBank(max_per_bucket=30)
    sb.add_windows(m_pos)  # 1 text_clear window in round 1
    from dataclasses import replace as _dc_replace

    sb.add_windows([_dc_replace(pos[0], win_id=f"nav_{i}", event_tag="navigate", round_idx=1) for i in range(20)])
    sb_batch = sb.sample_round_batch(round_idx=1, n_samples=20, rng=random.Random(3))
    tc_hits = sum(1 for w in sb_batch if w.event_tag == "text_clear")
    assert 2 <= tc_hits <= 4, f"Expected boosted-but-capped share for 1-window bucket, got tc_hits={tc_hits}/20"
    # Once the event bucket has 5 unique windows, it gets strong balanced share (>=30%) while keeping navigation healthy
    sb.add_windows([_dc_replace(m_pos[0], win_id=f"tc_extra_{i}") for i in range(4)])
    sb_batch2 = sb.sample_round_batch(round_idx=1, n_samples=20, rng=random.Random(3))
    tc_hits2 = sum(1 for w in sb_batch2 if w.event_tag == "text_clear")
    assert tc_hits2 >= 6, f"Multi-window event bucket drowned by navigate pool: tc_hits2={tc_hits2}/20"


def test_lora_worker_math_kl_zero_npo_bounded_and_save_reload(tmp_path: Path) -> None:
    from scripts.lumine2_lora_worker import (
        build_sash_training_batch,
        compute_bounded_npo_loss,
        compute_kl_and_ce_loss,
        inject_lora,
        load_lora_weights,
        save_lora_weights,
        set_lora_enabled,
    )

    # Hard context-distillation assertion on unstripped Lessons prompt
    with pytest.raises(ValueError, match="Lessons"):
        build_sash_training_batch(
            None,
            "System\n\n**Lessons from recent attempts**\n- secret hint\n\n**Reasoning history**",
            {"supervised_turns": [{"image_path": "x.jpg", "reply": "a"}]},
            torch.device("cpu"),
        )

    torch.manual_seed(17)

    class _TinyLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(32, 32, bias=False)
            self.lm_head = torch.nn.Linear(32, 64, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x)

    m = _TinyLM()
    wrapped = inject_lora(m, ("proj",), rank=4, alpha=8.0, layer_prefix="")
    assert len(wrapped) == 1
    x = torch.randn(16, 32)
    labels = torch.randint(0, 64, (16,))
    weights = torch.ones(16)

    # Step-0 exact parity: enabled=False == enabled=True -> KL == 0.0
    set_lora_enabled(wrapped, False)
    with torch.no_grad():
        ref_h = m(x)
    set_lora_enabled(wrapped, True)
    sel_h = m(x)
    loss0, ce0, kl0 = compute_kl_and_ce_loss(m.lm_head, sel_h, ref_h, labels, weights, kl_coef=0.05)
    assert abs(kl0) < 1e-6, f"Step-0 KL must be 0.0, got {kl0}"

    # Positive gradient steps reduce CE while KL stays finite & positive
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-2)
    for _ in range(15):
        opt.zero_grad()
        h = m(x)
        loss, _, _ = compute_kl_and_ce_loss(m.lm_head, h, ref_h, labels, weights, kl_coef=0.05)
        loss.backward()
        opt.step()
    _, ce1, kl1 = compute_kl_and_ce_loss(m.lm_head, m(x), ref_h, labels, weights, kl_coef=0.05)
    assert ce1 < ce0 * 0.7 and np.isfinite(kl1) and kl1 > 0.0

    # Bounded NPO reduces probability on bad labels cleanly without NaN and respects excluded tokens
    bad_labels = torch.randint(0, 64, (16,))
    bad_labels[:4] = 0  # excluded structural token
    npo_loss, npo_v, npo_kl = compute_bounded_npo_loss(
        m.lm_head, m(x), ref_h, bad_labels, exclude_token_ids=[0], beta=0.25, kl_coef=0.10
    )
    assert np.isfinite(npo_v) and np.isfinite(npo_kl)
    opt.zero_grad()
    npo_loss.backward()
    opt.step()

    # Save/load LoRA bit-identical roundtrip + merged weight matches forward()
    ckpt = save_lora_weights(wrapped, tmp_path / "lora.safetensors", meta={"round": 1})
    merged_before = wrapped["proj"].merged_weight_bf16()
    with torch.no_grad():
        out_lora = m.proj(x)
        out_merged = torch.nn.functional.linear(x, merged_before.float())
    assert float((out_lora - out_merged).abs().max().item()) < 5e-2
    wrapped["proj"].lora_b.data.zero_()
    assert load_lora_weights(wrapped, ckpt) == 1
    assert torch.equal(wrapped["proj"].merged_weight_bf16(), merged_before)

    # Empty-keep NPO (all labels structural) must return valid zero scalar attached to graph without crashing backward
    all_struct = torch.zeros(16, dtype=torch.long)
    z_loss, z_npo, z_kl = compute_bounded_npo_loss(m.lm_head, m(x), ref_h, all_struct, exclude_token_ids=[0])
    assert z_npo == 0.0 and z_kl == 0.0
    opt.zero_grad()
    z_loss.backward()


def test_lumine_online_regression_fixes_cuts_contiguous_rescue_coach_and_bank(tmp_path: Path) -> None:
    import random
    from types import SimpleNamespace

    from couch.brain.lumine_online import (
        CoachEpisodeVerdict,
        CoachWindow,
        FrontierCoach,
        FrontierReplayBank,
        PixelTraceEvents,
        TrainingWindow,
        analyze_pixel_trace,
        extract_windows_from_episode,
    )
    from couch.brain.lumine_s2 import strip_lessons_block

    # 1. strip_lessons_block handles start-of-string and single-newline variants cleanly
    assert strip_lessons_block("**Lessons from recent attempts**\n- secret\n\n**Reasoning history**\nkeep") == "**Reasoning history**\nkeep"
    assert strip_lessons_block("Header\n**Lessons from recent attempts**\n- secret\n\n**Reasoning history**\nkeep") == "Header\n\n**Reasoning history**\nkeep"

    # 2. Pure-pixel black+white fades, novel vs backtrack scene cuts, and fade-guarded text_box_clears
    # Scene A (green) -> black fade -> Scene B (red/brown) [NOVEL] -> black fade -> Scene A (green) [BACKTRACK]
    # -> white fade -> Scene C (blue) [NOVEL]
    frames = np.zeros((160, 72, 128, 3), dtype=np.uint8)
    frames[0:30] = [40, 180, 60]      # Scene A: green
    frames[30:36] = 4                 # black fade
    frames[36:75] = [160, 45, 30]     # Scene B: red/brown
    frames[75:81] = 4                 # black fade
    frames[81:115] = [40, 180, 60]    # Back to Scene A: green (BACKTRACK!)
    frames[115:121] = 252             # white fade (e.g. portal/painting!)
    frames[121:160] = [30, 70, 210]   # Scene C: bright blue (NOVEL!)
    tb_mask = np.zeros(160, dtype=bool)
    tb_mask[24:30] = True             # disappears right into black fade -> must NOT count as text_box_clear!
    events = analyze_pixel_trace(frames, {"text_box_mask": tb_mask}, hz=10.0)
    assert 36 in events.novel_scene_cut_ticks, f"Missed black-fade novel cut: {events.novel_scene_cut_ticks}"
    assert 81 in events.backtrack_cut_ticks, f"Missed backtrack cut: {events.backtrack_cut_ticks}"
    assert 121 in events.novel_scene_cut_ticks, f"Missed white-fade novel cut: {events.novel_scene_cut_ticks}"
    assert 81 not in events.novel_scene_cut_ticks
    assert events.text_box_clears == [], f"Fade-induced text_box_clear false positive: {events.text_box_clears}"
    # Death-respawn fade (associated with pixel HUD death tick) must NEVER be tagged as novel_scene_cut!
    ev_death = analyze_pixel_trace(frames, {"text_box_mask": tb_mask, "dead_ticks": [48]}, hz=10.0)
    assert 36 not in ev_death.novel_scene_cut_ticks and 36 in ev_death.backtrack_cut_ticks

    # 3. Contiguous-run splitting + backtrack-cut exclusion + non-poisoning dual-stick modal rescue
    ep_dir = tmp_path / "ep_reg"
    ep_dir.mkdir()
    turns = []
    for k in range(80):
        t_s = round(k * 0.2, 2)
        # Dual-stick game (cont_dim=4): p[2:4] is right analog stick, NOT action button!
        # Only k in (58, 59, 60) press real action button (index 4).
        is_btn = k in (58, 59, 60)
        pad_vec = [0.0, 1.0, 0.9, 0.0, 1 if is_btn else 0, 0]
        raw = (
            "<|action_start|>0 0 0<|action_sep|> Space<|action_sep|><|action_sep|> Space<|action_sep|><|action_sep|><|action_sep|><|action_end|>"
            if is_btn
            else "<|action_start|>0 0 0<|action_sep|> A<|action_sep|> A<|action_sep|> A<|action_sep|> A<|action_sep|> A<|action_sep|> A<|action_end|>"
        )
        turns.append(
            {
                "obs_idx": k,
                "req_tick": int(round(t_s * 10)),
                "apply_tick": int(round(t_s * 10)),
                "t_s": t_s,
                "raw": raw,
                "thought": "",
                "has_thought": False,
                "cont_dim": 4,
                "has_action_btn": is_btn,
                "pads": [pad_vec, pad_vec],
                "image_path": str(ep_dir / f"f_{k}.jpg"),
            }
        )
    (ep_dir / "turns.json").write_text(json.dumps(turns), encoding="utf-8")
    ev_reg = PixelTraceEvents(
        n_frames=160,
        hz=10.0,
        duration_s=16.0,
        text_box_frac=0.3,
        stall_frac=0.0,
        fade_ticks=[],
        scene_cut_ticks=[18, 92],
        novel_scene_cut_ticks=[18],      # t=1.8s novel
        backtrack_cut_ticks=[92],        # t=9.2s backtrack (must be DROPPED!)
        text_box_starts=[100],
        text_box_clears=[122],           # t=12.2s cleared after k=58..60 (t=11.6..12.0s)
        hud_obj_ticks=[],
        hud_prog_ticks=[],
        hud_hurt_ticks=[],
        hud_dead_ticks=[],
        hud_summary={},
        stall_mask=[False] * 160,
    )
    verdict_reg = CoachEpisodeVerdict(
        ep_id="reg0",
        rank=1,
        progress_score=0.3,
        beat_reference=False,
        milestone_reached="m",
        # Single good_window [0.0..10.4] with a bad_window [3.2..6.8] strictly INSIDE it!
        good_windows=[CoachWindow(t_start_s=0.0, t_end_s=10.4, weight=1.2, reason="split_and_backtrack")],
        bad_windows=[
            CoachWindow(t_start_s=3.2, t_end_s=6.8, weight=1.0, reason="mid_gap"),
            CoachWindow(t_start_s=10.5, t_end_s=15.0, weight=1.0, reason="slow_modal"),
        ],
    )
    pos_w, _ = extract_windows_from_episode(ep_dir, verdict_reg, ev_reg, round_idx=1, window_frames=16, stride_frames=12)
    # Every positive window must be strictly contiguous (no splicing across 3.2..6.8s!)
    for w in pos_w:
        ts_list = [int(Path(t["image_path"]).stem.split("_")[1]) for t in w.supervised_turns]
        for a, b in zip(ts_list, ts_list[1:]):
            assert b - a <= 2, f"Non-contiguous splice inside {w.win_id}: {ts_list}"
        # Backtrack cut at t=9.2s must NEVER survive in positive windows!
        assert not (w.t_start_s - 1.5 <= 9.2 <= w.t_end_s + 1.0), f"Backtrack window leaked: {w.win_id} [{w.t_start_s}..{w.t_end_s}]"
    # Rescued modal clear window must NOT assign positive weight to wrong-key 'A' turns before t=12.2s!
    rescued = [w for w in pos_w if w.event_tag == "text_clear"]
    assert len(rescued) == 1
    for t_pay in rescued[0].supervised_turns:
        if " A<" in t_pay["reply"] and t_pay["weight"] > 0.0:
            # Post-clear turns (t >= 12.05s) may continue moving, pre-clear wrong-key turns must be masked 0.0!
            idx_num = int(Path(t_pay["image_path"]).stem.split("_")[1])
            assert idx_num * 0.2 >= 12.05, f"Pre-clear wrong-key turn poisoned rescued window: idx={idx_num}, {t_pay}"

    # 4. Replay bank: deduplication, per-episode diversity cap, and resume-bank (round_idx != round_idx)
    bank = FrontierReplayBank(max_per_bucket=12)
    dummy_sup = [{"image_path": "x.jpg", "reply": "r", "weight": 1.0}]
    ep1_wins = [
        TrainingWindow(f"ep1_{i}", "ep1", 5, 1, "navigate", 0.4, 1.5, 0.0, 2.0, [], [], dummy_sup)
        for i in range(10)
    ]
    ep2_wins = [
        TrainingWindow(f"ep2_{i}", "ep2", 5, 1, "navigate", 0.35, 1.2, 0.0, 2.0, [], [], dummy_sup)
        for i in range(6)
    ]
    bank.add_windows(ep1_wins + ep2_wins)
    bank.add_windows(ep1_wins[:2])  # duplicate win_ids must not duplicate
    nav_bucket = bank.buckets["t1_navigate"]
    assert len({w.win_id for w in nav_bucket}) == len(nav_bucket)
    ep2_count = sum(1 for w in nav_bucket if w.ep_id == "ep2")
    assert ep2_count >= 4, f"Single episode monopolized bucket: ep2_count={ep2_count}"
    # Resume check: even BEFORE rebase_as_prior, windows with round_idx=5 must NOT be dropped at round_idx=1!
    bank.add_windows([TrainingWindow("r1_new", "ep3", 1, 1, "scene_cut", 0.4, 1.5, 0.0, 2.0, [], [], dummy_sup)])
    batch = bank.sample_round_batch(round_idx=1, n_samples=16, new_frac=0.5, rng=random.Random(1))
    assert any(w.round_idx == 5 for w in batch), "Higher-round_idx resumed windows were silently dropped!"
    bank.rebase_as_prior()
    assert all(w.round_idx == 0 for lst in bank.buckets.values() for w in lst)

    # 5. FrontierCoach retry call/cost accounting + fault-injected claude->codex stdin fallback
    sheet_png = tmp_path / "sheet.png"
    sheet_png.write_bytes(b"\x89PNG\r\n\x1a\n")
    coach = FrontierCoach(tmp_path / "coach_fb", provider="claude", fallback_provider="codex", max_calls=4, max_usd=1.0)
    seen_calls: list[tuple[str, list[str], str | None]] = []

    def _fake_run(cmd, input=None, capture_output=True, text=True, timeout=180.0, check=False):
        if "claude" in str(cmd[0]):
            seen_calls.append(("claude", list(cmd), input))
            # Return malformed JSON (0 matched episodes) while charging $0.15!
            return SimpleNamespace(returncode=0, stdout=json.dumps({"result": '{"episodes": []}', "total_cost_usd": 0.15}), stderr="")
        seen_calls.append(("codex", list(cmd), input))
        assert cmd[-1] == "-", f"codex must pass '-' stdin marker after -i flags, got {cmd}"
        assert input and "ROUND 1 REVIEW" in input
        out_idx = cmd.index("--output-last-message") + 1
        Path(cmd[out_idx]).write_text(
            json.dumps(
                {
                    "round_diagnosis": "codex fallback ok",
                    "episodes": [{"ep_id": "e0", "rank": 1, "progress_score": 0.25, "milestone_reached": "ok", "good_windows": [], "bad_windows": []}],
                    "next_hypotheses": [{"name": "h1", "notes": ["Test hypothesis."]}],
                }
            ),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    import couch.brain.lumine_online as lo_mod

    orig_run = lo_mod.subprocess.run
    lo_mod.subprocess.run = _fake_run  # type: ignore[assignment]
    try:
        v_fb = coach.review_round(
            1,
            [{"ep_id": "e0", "sheet_path": str(sheet_png), "duration_s": 30.0, "pixel_events": {}, "actor_stats": {}, "thoughts_summary": []}],
            objective="goal",
            kbm_guide="Move: W",
            kbm_brief="Manual",
        )
    finally:
        lo_mod.subprocess.run = orig_run

    assert v_fb.provider == "codex"
    assert coach.calls_used == 3, f"All 3 attempts (2 failed claude + 1 codex) must count toward calls_used, got {coach.calls_used}"
    assert abs(coach.total_cost_usd - 0.30) < 1e-6 and abs(v_fb.cost_usd - 0.30) < 1e-6
    ledger_lines = [json.loads(x) for x in coach.ledger_path.read_text(encoding="utf-8").splitlines()]
    assert len(ledger_lines) == 3 and sum(1 for r in ledger_lines if not r["ok"]) == 2 and ledger_lines[-1]["ok"] is True
