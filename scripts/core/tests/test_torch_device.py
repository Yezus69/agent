"""Accelerator routing is portable and preserves CUDA behavior."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "core"))

import torch  # noqa: E402
import torch_device as devices  # noqa: E402
import numpy as np  # noqa: E402

from mind.checkpoint import (_restore_torch_rng_state,  # noqa: E402
                             _torch_rng_state)
from mind.config import MindConfig  # noqa: E402
from mind.obs import POLICY_HEAD_SIZES, VEC_DIM  # noqa: E402
from mind.policy import ActorCritic  # noqa: E402
from mind.trainer import onehot_batch  # noqa: E402
from mind.worldmodel import WorldModel  # noqa: E402


def test_auto_routes_cuda_then_mps_then_cpu() -> None:
    with patch.object(devices.torch.cuda, "is_available", return_value=False), \
            patch.object(devices, "mps_available", return_value=True):
        assert devices.pick_device(env_var=None) == torch.device("mps")
    with patch.object(devices.torch.cuda, "is_available", return_value=False), \
            patch.object(devices, "mps_available", return_value=False):
        assert devices.pick_device(env_var=None) == torch.device("cpu")
    print("PASS auto routes CUDA -> MPS -> CPU")


def test_cuda_4090_routing_is_preserved() -> None:
    names = ["NVIDIA GeForce RTX 2080 Ti", "NVIDIA GeForce RTX 4090",
             "NVIDIA GeForce RTX 4090"]
    free = [(20, 24), (8, 24), (18, 24)]
    with patch.object(devices.torch.cuda, "is_available", return_value=True), \
            patch.object(devices.torch.cuda, "device_count", return_value=3), \
            patch.object(devices.torch.cuda, "get_device_name",
                         side_effect=lambda i: names[i]), \
            patch.object(devices.torch.cuda, "mem_get_info",
                         side_effect=lambda i: free[i]):
        got = devices.pick_device(
            env_var=None, prefer_cuda_name="4090", prefer_free_cuda=True)
    assert got == torch.device("cuda:2"), got
    print("PASS CUDA keeps the freest named 4090 route")


def test_cuda_free_memory_tie_keeps_lowest_ordinal() -> None:
    with patch.object(devices.torch.cuda, "is_available", return_value=True), \
            patch.object(devices.torch.cuda, "device_count", return_value=2), \
            patch.object(devices.torch.cuda, "get_device_name",
                         return_value="NVIDIA GeForce RTX 4090"), \
            patch.object(devices.torch.cuda, "mem_get_info",
                         return_value=(20, 24)):
        got = devices.pick_device(
            env_var=None, prefer_cuda_name="4090", prefer_free_cuda=True)
    assert got == torch.device("cuda:0"), got
    print("PASS equal-memory CUDA tie preserves the lowest ordinal")


def test_explicit_device_and_environment_override() -> None:
    with patch.dict(os.environ, {"SM64RL_DEVICE": "cpu"}), \
            patch.object(devices.torch.cuda, "is_available", return_value=True):
        assert devices.pick_device() == torch.device("cpu")
        assert devices.pick_device("cpu") == torch.device("cpu")
    print("PASS explicit device and SM64RL_DEVICE override auto")


def test_real_mps_training_kernels() -> None:
    if not devices.mps_available():
        print("SKIP real MPS training kernels (MPS unavailable)")
        return
    device = torch.device("mps")
    cfg = MindConfig(
        game="mock", obs_size=64, batch_size=2, batch_length=4,
        wm_deter=32, wm_stoch=4, wm_classes=4, wm_cnn_depth=4,
        wm_units=32, wm_horizon=3,
    )
    rng = np.random.default_rng(12)
    b, t, s = cfg.batch_size, cfg.batch_length, cfg.obs_size
    indices = np.stack([
        rng.integers(0, size, (b, t)) for size in POLICY_HEAD_SIZES
    ], axis=-1)
    tensors = {
        "pixels": torch.from_numpy(rng.integers(
            0, 256, (b, t, s, s, 3), dtype=np.uint8)).to(device),
        "goal": torch.from_numpy(rng.integers(
            0, 256, (b, t, s, s, 3), dtype=np.uint8)).to(device),
        "vec": torch.from_numpy(rng.standard_normal(
            (b, t, VEC_DIM)).astype(np.float32)).to(device),
        "action": torch.from_numpy(onehot_batch(indices)).to(device),
        "is_first": torch.zeros(b, t, dtype=torch.bool, device=device),
    }
    tensors["is_first"][:, 0] = True
    rewards = torch.from_numpy(
        rng.standard_normal((b, t)).astype(np.float32)).to(device)
    terminals = torch.zeros(b, t, device=device)
    weight = torch.ones(b, t, device=device)

    wm = WorldModel(cfg).to(device)
    ac = ActorCritic(cfg, wm.feat_dim).to(device)
    opt_wm = torch.optim.Adam(wm.parameters(), lr=cfg.wm_lr)
    opt_actor = torch.optim.Adam(ac.actor.parameters(), lr=cfg.ac_lr)
    opt_critic = torch.optim.Adam(ac.critic.parameters(), lr=cfg.ac_lr)
    loss, _metrics, post = wm.observe(tensors, rewards, terminals, weight)
    opt_wm.zero_grad(set_to_none=True)
    loss.backward()
    opt_wm.step()
    metrics = ac.train_step(wm, post, opt_actor, opt_critic, cfg)
    torch.mps.synchronize()
    assert torch.isfinite(loss)
    assert np.isfinite(metrics["actor_loss"])
    print("PASS real world-model + actor-critic kernels train on MPS")


def test_real_mps_rng_resume() -> None:
    if not devices.mps_available():
        print("SKIP real MPS RNG resume (MPS unavailable)")
        return
    device = torch.device("mps")
    torch.mps.manual_seed(991)
    state = _torch_rng_state()
    expected = torch.rand(16, device=device).cpu()
    torch.rand(32, device=device)
    _restore_torch_rng_state(state, log=lambda _message: None)
    actual = torch.rand(16, device=device).cpu()
    assert torch.equal(actual, expected)
    cpu_only = {"torch_cpu": torch.get_rng_state(), "torch_cuda": []}
    _restore_torch_rng_state(cpu_only, log=lambda _message: None)
    print("PASS MPS RNG resumes exactly and CPU-only checkpoints remain valid")


if __name__ == "__main__":
    test_auto_routes_cuda_then_mps_then_cpu()
    test_cuda_4090_routing_is_preserved()
    test_cuda_free_memory_tie_keeps_lowest_ordinal()
    test_explicit_device_and_environment_override()
    test_real_mps_training_kernels()
    test_real_mps_rng_resume()
    print("ALL PASS torch device")
