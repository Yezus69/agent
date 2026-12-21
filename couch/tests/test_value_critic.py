from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from couch.brain.frontier_oracle import FrontierOracle, OracleBudget
from couch.brain.value_critic import DistributionalValueNet, _spearman_corr


def test_brain_has_no_game_telemetry_or_sm64_imports():
    forbidden = ("telem", "cam_yaw", "face_yaw", "judge_flags", "star_count", "king_bob", "bob-omb", "castle_grounds")
    for path in (Path(__file__).parents[1] / "brain").glob("*.py"):
        src = path.read_text()
        for token in forbidden:
            assert token not in src.lower(), f"Forbidden token {token!r} in {path.name}"
        for node in ast.walk(ast.parse(src, filename=str(path))):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "sm64" not in node.module, path.name
            elif isinstance(node, ast.Import):
                assert all("sm64" not in name.name for name in node.names), path.name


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
