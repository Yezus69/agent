from __future__ import annotations

import time

import numpy as np
import pytest

from couch.adapter.base import CELLS, STICK
from couch.adapter.env_proto import DomainEnv, DomainFleet, EnvSpec, make_env, run_realtime_episode
from couch.adapter.sm64 import stick_xy
from couch.adapter.sm64_process import STRICT_EXE
from couch.adapter.sm64_unified import SM64_ACTION_BUTTONS, cont_to_stick_cell, cont_to_stick_cells


def _oracle_pick_and_place(env, seed: int) -> dict:
    env.reset(seed)
    info = env._eval_info(env.data.qpos[env._ee_qpos_adr].copy())
    phase = 0
    hold = 0
    saw_grasped = False
    saw_lifted = False
    saw_stage3 = False
    done_before_max = False
    empty_btn = np.zeros(0, dtype=np.uint8)
    for t in range(1, env.spec.max_ticks + 1):
        ee, cube, tray = info["ee_pos"], info["cube_pos"], info["tray_pos"]
        if phase == 0:
            tgt, grip = np.array([cube[0], cube[1], 0.13]), 1.0
            if np.linalg.norm(ee[:2] - cube[:2]) < 0.008 and abs(ee[2] - 0.13) < 0.015:
                phase = 1
        elif phase == 1:
            tgt, grip = np.array([cube[0], cube[1], 0.024]), 1.0
            if np.linalg.norm(ee - tgt) < 0.010:
                phase, hold = 2, 0
        elif phase == 2:
            tgt, grip = np.array([cube[0], cube[1], 0.024]), -1.0
            hold += 1
            if hold >= 6:
                phase = 3
        elif phase == 3:
            tgt, grip = np.array([cube[0], cube[1], 0.145]), -1.0
            if ee[2] > 0.13:
                phase = 4
        elif phase == 4:
            tgt, grip = np.array([tray[0], tray[1], 0.145]), -1.0
            if np.linalg.norm(ee[:2] - tray[:2]) < 0.010:
                phase = 5
        elif phase == 5:
            tgt, grip = np.array([tray[0], tray[1], 0.042]), -1.0
            if ee[2] < 0.050:
                phase, hold = 6, 0
        else:
            tgt, grip = np.array([tray[0], tray[1], 0.11]), 1.0
        err = tgt - ee
        cont = np.array(
            [np.clip(err[0] / 0.022, -1.0, 1.0), np.clip(err[1] / 0.022, -1.0, 1.0), np.clip(err[2] / 0.018, -1.0, 1.0), grip],
            dtype=np.float32,
        )
        rgb, done, info = env.step(cont, empty_btn)
        assert rgb.shape == (240, 320, 3) and rgb.dtype == np.uint8
        saw_grasped |= info["grasped"]
        saw_lifted |= info["lifted_over_barrier"]
        saw_stage3 |= info["stage"] == 3
        if t < env.spec.max_ticks and done:
            done_before_max = True
    return {
        "final_info": info,
        "final_done": done,
        "done_before_max": done_before_max,
        "saw_grasped": saw_grasped,
        "saw_lifted": saw_lifted,
        "saw_stage3": saw_stage3,
    }


def test_arm3d_spec_render_and_seed_randomization():
    with make_env("arm3d") as env:
        assert isinstance(env, DomainEnv)
        assert isinstance(env.spec, EnvSpec)
        assert env.spec.name == "arm3d"
        assert env.spec.cont_dim == 4
        assert env.spec.btn_dim == 0
        assert env.spec.action_labels == ("dx", "dy", "dz", "grip")
        assert env.spec.max_ticks == 180
        assert env.spec.hz == 10.0
        assert len(env.spec.brief) > 100

        f1 = env.reset(11)
        q1, m1 = env.data.qpos.copy(), env.data.mocap_pos.copy()
        f2 = env.reset(22)
        f1_again = env.reset(11)
        assert np.array_equal(q1, env.data.qpos)
        assert np.array_equal(m1, env.data.mocap_pos)
        for f in (f1, f2, f1_again):
            assert f.shape == (240, 320, 3)
            assert f.dtype == np.uint8
            assert float(f.std()) > 20.0
        assert int(np.max(np.abs(f1.astype(np.int16) - f1_again.astype(np.int16)))) <= 1
        assert float(np.mean(np.abs(f1.astype(np.float32) - f2.astype(np.float32)))) > 1.0


def test_arm3d_oracle_feasibility_and_h1_no_done_leak():
    with make_env("arm3d") as env:
        for seed in (101, 202, 303, 404, 505):
            res = _oracle_pick_and_place(env, seed)
            info = res["final_info"]
            assert res["saw_grasped"], f"seed {seed} never grasped"
            assert res["saw_lifted"], f"seed {seed} never lifted over barrier"
            assert res["saw_stage3"], f"seed {seed} never crossed barrier while lifted"
            assert info["cube_in_tray"], f"seed {seed} cube not in tray"
            assert info["success"], f"seed {seed} did not succeed"
            assert info["stage"] == 4
            assert info["first_success_tick"] is not None
            assert info["first_success_tick"] < env.spec.max_ticks
            assert not res["done_before_max"], "done must NEVER leak early success (H1)"
            assert res["final_done"]


def test_arm3d_barrier_blocks_pushing():
    with make_env("arm3d") as env:
        env.reset(42)
        info = env._eval_info(env.data.qpos[env._ee_qpos_adr].copy())
        empty_btn = np.zeros(0, dtype=np.uint8)
        max_cube_x = -1.0
        for t in range(80):
            ee, cube = info["ee_pos"], info["cube_pos"]
            tgt = np.array([cube[0] - 0.06, cube[1], 0.025]) if t < 20 else np.array([0.25, cube[1], 0.025])
            err = tgt - ee
            cont = np.array(
                [np.clip(err[0] / 0.022, -1.0, 1.0), np.clip(err[1] / 0.022, -1.0, 1.0), np.clip(err[2] / 0.018, -1.0, 1.0), -1.0],
                dtype=np.float32,
            )
            _, _, info = env.step(cont, empty_btn)
            max_cube_x = max(max_cube_x, float(info["cube_pos"][0]))
        assert max_cube_x < -0.02


def test_arm3d_random_policy_zero_success_on_20_episodes():
    rng = np.random.default_rng(1234)
    with DomainFleet("arm3d", 20) as fleet:
        frames = fleet.reset(list(range(2000, 2020)))
        assert frames.shape == (20, 240, 320, 3) and frames.dtype == np.uint8
        ever_success = np.zeros(20, dtype=bool)
        empty_btn = np.zeros((20, 0), dtype=np.uint8)
        for t in range(180):
            cont = rng.uniform(-1.0, 1.0, size=(20, 4)).astype(np.float32)
            frames, dones, infos = fleet.step(cont, empty_btn)
            assert frames.shape == (20, 240, 320, 3)
            assert len(infos) == 20
            ever_success |= np.array([i["success"] for i in infos], dtype=bool)
            if t < 179:
                assert not np.any(dones)
            else:
                assert np.all(dones)
        assert int(ever_success.sum()) == 0


def test_realtime_pacing_and_late_tick_detection():
    with make_env("arm3d", max_ticks=10) as env:
        t0 = time.perf_counter()
        res = run_realtime_episode(
            env,
            lambda rgb: (np.zeros(4, dtype=np.float32), np.zeros(0, dtype=np.uint8)),
            seed=7,
            max_ticks=5,
            hz=10.0,
        )
        elapsed = time.perf_counter() - t0
        assert res["total_ticks"] == 5
        assert res["late_ticks"] == 0
        assert elapsed >= 0.45
        assert res["frames"].shape == (6, 240, 320, 3)
        assert len(res["actions"]) == 5
        assert len(res["eval_info"]) == 5
        lat = res["frame_to_action_ms"]
        assert set(lat.keys()) == {"median", "p95", "max"}
        assert 0.0 <= lat["median"] <= lat["p95"] <= lat["max"] < 100.0

        def slow_actor(rgb):
            time.sleep(0.115)
            return np.zeros(4, dtype=np.float32), np.zeros(0, dtype=np.uint8)

        slow_res = run_realtime_episode(env, slow_actor, seed=8, max_ticks=2, hz=10.0)
        assert slow_res["total_ticks"] == 2
        assert slow_res["late_ticks"] == 2
        assert slow_res["frame_to_action_ms"]["median"] > 100.0


def test_sm64_stick_cell_mapping_exact():
    for cell in range(CELLS):
        sx, sy = stick_xy(cell)
        mapped = cont_to_stick_cell(np.array([sx / 127.0, sy / 127.0], dtype=np.float32))
        assert mapped == cell
    assert cont_to_stick_cell(np.array([0.0, 0.0])) == STICK["center"]
    assert cont_to_stick_cell(np.array([0.0, 1.0])) == STICK["forward"]
    assert cont_to_stick_cell(np.array([1.0, 0.0])) == STICK["right"]
    assert cont_to_stick_cell(np.array([-1.0, 0.0])) == STICK["left"]
    assert cont_to_stick_cell(np.array([0.0, -1.0])) == STICK["back"]
    assert cont_to_stick_cell(np.array([1.0, 1.0])) == STICK["forward_right"]
    assert cont_to_stick_cell(np.array([0.0, 0.32])) == STICK["half_forward"]

    batch = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [-1.0, 0.0]], dtype=np.float32)
    got = cont_to_stick_cells(batch)
    assert got.tolist() == [STICK["center"], STICK["forward"], STICK["right"], STICK["left"]]


@pytest.mark.skipif(not STRICT_EXE.is_file(), reason="sm64.us.strict binary not present")
def test_sm64_unified_lockstep_rt_and_fleet(tmp_path):
    required_keys = {"level", "x", "y", "z", "coins", "stars", "health", "dead", "water"}

    with make_env("sm64", run_dir=tmp_path / "lockstep", gpu=0) as env:
        assert env.spec.name == "sm64"
        assert env.spec.cont_dim == 2
        assert env.spec.btn_dim == len(SM64_ACTION_BUTTONS) == 7
        f0 = env.reset(42)
        assert f0.shape == (240, 320, 3) and f0.dtype == np.uint8
        positions = []
        for t in range(20):
            cont = np.array([0.0, 1.0], dtype=np.float32) if t < 10 else np.array([0.7, 0.7], dtype=np.float32)
            btn = np.zeros(7, dtype=np.uint8)
            if t % 6 == 0:
                btn[0] = 1
            rgb, done, info = env.step(cont, btn)
            assert rgb.shape == (240, 320, 3) and rgb.dtype == np.uint8
            assert not done
            assert required_keys.issubset(info.keys())
            positions.append((info["x"], info["y"], info["z"]))
        assert np.linalg.norm(np.array(positions[-1]) - np.array(positions[0])) > 10.0

    with make_env("sm64", realtime=True, run_dir=tmp_path / "rt", gpu=0) as rt:
        res = run_realtime_episode(
            rt,
            lambda rgb: (np.array([0.0, 1.0], dtype=np.float32), np.zeros(7, dtype=np.uint8)),
            seed=9,
            max_ticks=5,
            hz=10.0,
        )
        assert res["total_ticks"] == 5
        assert res["late_ticks"] == 0
        assert res["frames"].shape == (6, 240, 320, 3)
        assert required_keys.issubset(res["eval_info"][-1].keys())

    with DomainFleet("sm64", 2, run_dir=tmp_path / "fleet", gpus=(0,)) as fleet:
        f0 = fleet.reset([13, 29])
        assert f0.shape == (2, 240, 320, 3)
        f1, dones, infos = fleet.step(
            np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
            np.zeros((2, 7), dtype=np.uint8),
        )
        assert f1.shape == (2, 240, 320, 3)
        assert dones.shape == (2,) and not np.any(dones)
        assert len(infos) == 2
        for info in infos:
            assert required_keys.issubset(info.keys())
