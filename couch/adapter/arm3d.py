from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
from typing import Sequence

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from couch.adapter.env_proto import DomainEnv, EnvSpec
from couch.configs import load

FRAME_H = 240
FRAME_W = 320
DT = 0.002
SUBSTEPS = 50
MAX_TICKS = 180
MAX_SPEED_XY = 0.22
MAX_SPEED_Z = 0.18
GRIP_OPEN_HALF = 0.0425
GRIP_CLOSED_HALF = 0.0075
GRIP_HALF_SPEED = 0.18
EE_LOW = np.array([-0.33, -0.22, 0.020], dtype=np.float64)
EE_HIGH = np.array([0.33, 0.22, 0.28], dtype=np.float64)
LEASH = 0.035

_XML = """
<mujoco model="arm3d_barrier_pick_place">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="5" noslip_iterations="3"/>
  <visual>
    <quality shadowsize="4096"/>
    <map znear="0.05" zfar="3.0" shadowclip="1.2" shadowscale="0.5"/>
    <global offwidth="320" offheight="240"/>
    <headlight ambient="0.14 0.14 0.16" diffuse="0.10 0.10 0.12" specular="0.03 0.03 0.03"/>
  </visual>
  <asset>
    <texture name="sky_tex" type="skybox" builtin="gradient" rgb1="0.19 0.22 0.27" rgb2="0.10 0.12 0.16" width="64" height="64"/>
    <texture name="table_tex" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.79 0.78 0.75" rgb2="0.71 0.70 0.67" mark="edge" markrgb="0.55 0.54 0.51"/>
    <material name="table_mat" texture="table_tex" texrepeat="12 12" texuniform="true" reflectance="0.02" specular="0.08" shininess="0.15"/>
    <material name="barrier_mat" rgba="0.17 0.20 0.26 1" specular="0.12" shininess="0.2"/>
    <material name="barrier_top_mat" rgba="0.28 0.32 0.40 1" specular="0.12" shininess="0.2"/>
    <material name="tray_floor_mat" rgba="0.14 0.64 0.25 1" specular="0.08" shininess="0.15"/>
    <material name="tray_rim_mat" rgba="0.07 0.40 0.14 1" specular="0.12" shininess="0.2"/>
    <material name="cube_mat" rgba="0.88 0.13 0.11 1" specular="0.20" shininess="0.25"/>
    <material name="wrist_mat" rgba="0.04 0.74 0.94 1" specular="0.25" shininess="0.35"/>
    <material name="finger_orange_mat" rgba="0.98 0.45 0.05 1" specular="0.20" shininess="0.25"/>
    <material name="finger_pad_mat" rgba="0.95 0.95 0.92 1" specular="0.08" shininess="0.1"/>
    <material name="metal_dark_mat" rgba="0.22 0.25 0.30 1" specular="0.25" shininess="0.35"/>
    <material name="metal_light_mat" rgba="0.54 0.58 0.64 1" specular="0.30" shininess="0.35"/>
  </asset>

  <worldbody>
    <light name="overhead" pos="-0.10 -0.10 1.45" dir="0.06 0.06 -1.0" directional="true"
           castshadow="true" diffuse="0.72 0.72 0.71" specular="0.16 0.16 0.16" ambient="0.05 0.05 0.05"/>
    <light name="fill" pos="0.5 -0.7 0.9" dir="-0.3 0.5 -0.7" directional="true"
           castshadow="false" diffuse="0.14 0.14 0.16" specular="0.04 0.04 0.04"/>

    <camera name="main" pos="0.0 -0.80 0.54" xyaxes="1 0 0 0 0.514 0.858" fovy="43"/>

    <geom name="room_floor" type="plane" pos="0 0 -0.06" size="2.0 2.0 0.1" rgba="0.15 0.17 0.21 1" contype="1" conaffinity="1"/>
    <geom name="table" type="box" pos="0 0 -0.02" size="0.36 0.26 0.02" material="table_mat"
          condim="4" friction="1.0 0.008 0.001" solref="0.008 1.0" solimp="0.95 0.99 0.001"/>

    <body name="barrier" pos="0 0 0">
      <geom name="barrier_wall" type="box" pos="0 0 0.036" size="0.010 0.260 0.036" material="barrier_mat"
            condim="4" friction="0.8 0.005 0.001" solref="0.008 1.0" solimp="0.95 0.99 0.001"/>
      <geom name="barrier_cap" type="box" pos="0 0 0.0715" size="0.0102 0.260 0.001" material="barrier_top_mat"
            contype="0" conaffinity="0"/>
    </body>

    <body name="tray" mocap="true" pos="0.18 0.0 0.0">
      <geom name="tray_floor" type="box" pos="0 0 0.001" size="0.060 0.060 0.001" material="tray_floor_mat"
            condim="4" friction="1.2 0.01 0.001" solref="0.008 1.0" solimp="0.95 0.99 0.001"/>
      <geom name="tray_rim_l" type="box" pos="-0.064 0 0.008" size="0.004 0.068 0.008" material="tray_rim_mat"
            condim="4" friction="0.8 0.005 0.001" solref="0.008 1.0" solimp="0.95 0.99 0.001"/>
      <geom name="tray_rim_r" type="box" pos="0.064 0 0.008" size="0.004 0.068 0.008" material="tray_rim_mat"
            condim="4" friction="0.8 0.005 0.001" solref="0.008 1.0" solimp="0.95 0.99 0.001"/>
      <geom name="tray_rim_f" type="box" pos="0 -0.064 0.008" size="0.060 0.004 0.008" material="tray_rim_mat"
            condim="4" friction="0.8 0.005 0.001" solref="0.008 1.0" solimp="0.95 0.99 0.001"/>
      <geom name="tray_rim_b" type="box" pos="0 0.064 0.008" size="0.060 0.004 0.008" material="tray_rim_mat"
            condim="4" friction="0.8 0.005 0.001" solref="0.008 1.0" solimp="0.95 0.99 0.001"/>
    </body>

    <body name="cube" pos="-0.16 0.0 0.0225">
      <freejoint name="cube_free"/>
      <geom name="cube_geom" type="box" size="0.022 0.022 0.022" mass="0.06" material="cube_mat"
            condim="4" friction="1.7 0.02 0.005" solref="0.008 1.0" solimp="0.95 0.99 0.001"/>
    </body>

    <body name="gantry" pos="0 0 0" gravcomp="1">
      <inertial pos="0 0 0.06" mass="0.6" diaginertia="0.003 0.003 0.003"/>
      <joint name="ee_x" type="slide" axis="1 0 0" range="-0.33 0.33" damping="8.0"/>
      <joint name="ee_y" type="slide" axis="0 1 0" range="-0.22 0.22" damping="8.0"/>
      <joint name="ee_z" type="slide" axis="0 0 1" range="0.020 0.28" damping="8.0"/>

      <geom name="arm_mast" type="cylinder" pos="0 0 0.33" size="0.011 0.25" material="metal_light_mat" contype="0" conaffinity="0"/>
      <geom name="wrist_cuff" type="cylinder" pos="0 0 0.068" size="0.023 0.018" material="wrist_mat" contype="1" conaffinity="1"/>
      <geom name="palm" type="box" pos="0 0 0.041" size="0.056 0.015 0.009" material="metal_dark_mat" contype="1" conaffinity="1"/>

      <body name="left_finger" pos="0 0 0" gravcomp="1">
        <inertial pos="-0.008 0 0.006" mass="0.06" diaginertia="0.0001 0.0001 0.0001"/>
        <joint name="finger_l" type="slide" axis="-1 0 0" range="0.0075 0.0425" damping="1.8"/>
        <geom name="left_pad" type="box" pos="-0.005 0 0" size="0.005 0.014 0.017" material="finger_pad_mat"
              condim="4" friction="1.8 0.02 0.005" solref="0.008 1.0" solimp="0.95 0.99 0.001"/>
        <geom name="left_outer" type="box" pos="-0.012 0 0.010" size="0.003 0.013 0.024" material="finger_orange_mat"
              condim="4" friction="0.8 0.005 0.001" solref="0.008 1.0" solimp="0.95 0.99 0.001"/>
      </body>

      <body name="right_finger" pos="0 0 0" gravcomp="1">
        <inertial pos="0.008 0 0.006" mass="0.06" diaginertia="0.0001 0.0001 0.0001"/>
        <joint name="finger_r" type="slide" axis="1 0 0" range="0.0075 0.0425" damping="1.8"/>
        <geom name="right_pad" type="box" pos="0.005 0 0" size="0.005 0.014 0.017" material="finger_pad_mat"
              condim="4" friction="1.8 0.02 0.005" solref="0.008 1.0" solimp="0.95 0.99 0.001"/>
        <geom name="right_outer" type="box" pos="0.012 0 0.010" size="0.003 0.013 0.024" material="finger_orange_mat"
              condim="4" friction="0.8 0.005 0.001" solref="0.008 1.0" solimp="0.95 0.99 0.001"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <position name="act_x" joint="ee_x" kp="350" kv="38" forcerange="-35 35" ctrlrange="-0.33 0.33"/>
    <position name="act_y" joint="ee_y" kp="350" kv="38" forcerange="-35 35" ctrlrange="-0.22 0.22"/>
    <position name="act_z" joint="ee_z" kp="350" kv="38" forcerange="-35 35" ctrlrange="0.020 0.28"/>
    <position name="act_fl" joint="finger_l" kp="120" kv="8" forcerange="-15 15" ctrlrange="0.0075 0.0425"/>
    <position name="act_fr" joint="finger_r" kp="120" kv="8" forcerange="-15 15" ctrlrange="0.0075 0.0425"/>
  </actuator>
</mujoco>
"""

_SHARED_MODEL: mujoco.MjModel | None = None


def _get_model() -> mujoco.MjModel:
    global _SHARED_MODEL
    if _SHARED_MODEL is None:
        _SHARED_MODEL = mujoco.MjModel.from_xml_string(_XML)
    return _SHARED_MODEL


def make_spec(max_ticks: int = MAX_TICKS) -> EnvSpec:
    return EnvSpec(
        name="arm3d",
        cont_dim=4,
        btn_dim=0,
        action_labels=("dx", "dy", "dz", "grip"),
        brief=load("arm3d")["brief"],
        max_ticks=int(max_ticks),
        hz=10.0,
    )


class Arm3dEnv(DomainEnv):
    def __init__(self, max_ticks: int = MAX_TICKS, _renderer: mujoco.Renderer | None = None) -> None:
        self.spec = make_spec(max_ticks)
        self.model = _get_model()
        self.data = mujoco.MjData(self.model)
        self._owns_renderer = _renderer is None
        self._renderer = mujoco.Renderer(self.model, height=FRAME_H, width=FRAME_W) if _renderer is None else _renderer
        self._closed = False
        self._cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "main")
        self._tray_mocap_id = self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "tray")]
        self._cube_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self._cube_qpos_adr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")])
        self._ee_qpos_adr = np.array(
            [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ("ee_x", "ee_y", "ee_z")],
            dtype=np.int32,
        )
        self._fl_qpos_adr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_l")])
        self._fr_qpos_adr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_r")])
        self._cube_geom_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom"))
        self._left_pad_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_pad"))
        self._right_pad_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_pad"))
        self._gripper_geom_ids = frozenset(
            int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name))
            for name in ("wrist_cuff", "palm", "left_pad", "left_outer", "right_pad", "right_outer")
        )
        self._target_ee = np.array([0.0, 0.0, 0.18], dtype=np.float64)
        self._grip_target = GRIP_OPEN_HALF
        self._tick = 0
        self._release_streak = 0
        self._first_success_tick: int | None = None

    def reset_physics(self, seed: int) -> None:
        rng = np.random.default_rng(int(seed))
        mujoco.mj_resetData(self.model, self.data)
        tray_x = float(rng.uniform(0.13, 0.23))
        tray_y = float(rng.uniform(-0.11, 0.11))
        self.data.mocap_pos[self._tray_mocap_id] = [tray_x, tray_y, 0.0]
        self.data.mocap_quat[self._tray_mocap_id] = [1.0, 0.0, 0.0, 0.0]

        cube_x = float(rng.uniform(-0.24, -0.09))
        cube_y = float(rng.uniform(-0.13, 0.13))
        cube_yaw = float(rng.uniform(-math.pi, math.pi))
        adr = self._cube_qpos_adr
        self.data.qpos[adr : adr + 3] = [cube_x, cube_y, 0.0225]
        self.data.qpos[adr + 3 : adr + 7] = [math.cos(0.5 * cube_yaw), 0.0, 0.0, math.sin(0.5 * cube_yaw)]

        ee_x = float(rng.uniform(-0.18, 0.05))
        ee_y = float(rng.uniform(-0.12, 0.12))
        ee_z = float(rng.uniform(0.14, 0.24))
        self._target_ee = np.array([ee_x, ee_y, ee_z], dtype=np.float64)
        self._grip_target = GRIP_OPEN_HALF
        self.data.qpos[self._ee_qpos_adr] = self._target_ee
        self.data.qpos[self._fl_qpos_adr] = GRIP_OPEN_HALF
        self.data.qpos[self._fr_qpos_adr] = GRIP_OPEN_HALF
        self.data.qvel[:] = 0.0
        self.data.ctrl[:3] = self._target_ee
        self.data.ctrl[3] = GRIP_OPEN_HALF
        self.data.ctrl[4] = GRIP_OPEN_HALF
        mujoco.mj_forward(self.model, self.data)
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)
        self._tick = 0
        self._release_streak = 0
        self._first_success_tick = None

    def render(self, renderer: mujoco.Renderer | None = None) -> np.ndarray:
        r = self._renderer if renderer is None else renderer
        r.update_scene(self.data, camera=self._cam_id)
        return np.asarray(r.render(), dtype=np.uint8).copy()

    def reset(self, seed: int) -> np.ndarray:
        if self._closed:
            raise RuntimeError("Arm3dEnv is closed")
        self.reset_physics(seed)
        return self.render()

    def step_physics(self, cont: np.ndarray) -> tuple[bool, dict]:
        c = np.clip(np.asarray(cont, dtype=np.float64).reshape(4), -1.0, 1.0)
        vel = np.array([c[0] * MAX_SPEED_XY, c[1] * MAX_SPEED_XY, c[2] * MAX_SPEED_Z], dtype=np.float64)
        desired_grip = GRIP_OPEN_HALF if c[3] >= 0.0 else GRIP_CLOSED_HALF
        max_grip_step = GRIP_HALF_SPEED * DT
        sub_delta = vel * DT
        target_ee = self._target_ee.copy()
        grip_target = self._grip_target

        for _ in range(SUBSTEPS):
            target_ee = np.clip(target_ee + sub_delta, EE_LOW, EE_HIGH)
            diff = desired_grip - grip_target
            if abs(diff) <= max_grip_step:
                grip_target = desired_grip
            else:
                grip_target += math.copysign(max_grip_step, diff)
            self.data.ctrl[0] = target_ee[0]
            self.data.ctrl[1] = target_ee[1]
            self.data.ctrl[2] = target_ee[2]
            self.data.ctrl[3] = grip_target
            self.data.ctrl[4] = grip_target
            mujoco.mj_step(self.model, self.data)

        actual_ee = self.data.qpos[self._ee_qpos_adr].copy()
        self._target_ee = np.clip(target_ee, actual_ee - LEASH, actual_ee + LEASH)
        self._target_ee = np.clip(self._target_ee, EE_LOW, EE_HIGH)
        self._grip_target = grip_target
        self._tick += 1
        done = self._tick >= self.spec.max_ticks
        return done, self._eval_info(actual_ee)

    def _eval_info(self, ee_pos: np.ndarray) -> dict:
        cube_pos = self.data.xpos[self._cube_body_id].copy()
        tray_pos = self.data.mocap_pos[self._tray_mocap_id].copy()
        left_touch = False
        right_touch = False
        any_gripper_touch = False
        for i in range(int(self.data.ncon)):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 == self._cube_geom_id:
                other = g2
            elif g2 == self._cube_geom_id:
                other = g1
            else:
                continue
            if other == self._left_pad_id:
                left_touch = True
            elif other == self._right_pad_id:
                right_touch = True
            if other in self._gripper_geom_ids:
                any_gripper_touch = True

        grasped = bool(left_touch and right_touch and cube_pos[2] > 0.035)
        lifted_over_barrier = bool(grasped and cube_pos[2] > 0.085)
        cube_in_tray = bool(
            abs(cube_pos[0] - tray_pos[0]) < 0.058
            and abs(cube_pos[1] - tray_pos[1]) < 0.058
            and cube_pos[2] < 0.055
        )
        if cube_in_tray and not any_gripper_touch:
            self._release_streak += 1
        else:
            self._release_streak = 0
        success = self._release_streak >= 3
        if success and self._first_success_tick is None:
            self._first_success_tick = self._tick

        near_or_touched = bool(np.linalg.norm(ee_pos - cube_pos) < 0.065 or any_gripper_touch)
        if success:
            stage = 4
        elif cube_pos[0] > 0.02 and (grasped or cube_in_tray):
            stage = 3
        elif grasped:
            stage = 2
        elif near_or_touched:
            stage = 1
        else:
            stage = 0

        return {
            "grasped": grasped,
            "lifted_over_barrier": lifted_over_barrier,
            "cube_in_tray": cube_in_tray,
            "success": success,
            "stage": stage,
            "first_success_tick": self._first_success_tick,
            "cube_pos": cube_pos.astype(np.float32),
            "ee_pos": ee_pos.astype(np.float32),
            "tray_pos": tray_pos.astype(np.float32),
        }

    def step(self, cont: np.ndarray, btn: np.ndarray) -> tuple[np.ndarray, bool, dict]:
        if self._closed:
            raise RuntimeError("Arm3dEnv is closed")
        done, info = self.step_physics(cont)
        return self.render(), done, info

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_renderer and self._renderer is not None:
            self._renderer.close()
        self._renderer = None


class Arm3dFleet:
    def __init__(self, n: int, max_ticks: int = MAX_TICKS, workers: int | None = None) -> None:
        self.n = int(n)
        self.spec = make_spec(max_ticks)
        self._model = _get_model()
        self._renderer = mujoco.Renderer(self._model, height=FRAME_H, width=FRAME_W)
        self._envs = [Arm3dEnv(max_ticks=max_ticks, _renderer=self._renderer) for _ in range(self.n)]
        max_w = min(self.n, os.cpu_count() or 4) if workers is None else int(workers)
        self._pool = ThreadPoolExecutor(max_workers=max_w) if self.n > 1 and max_w > 1 else None
        self._frames = np.empty((self.n, FRAME_H, FRAME_W, 3), dtype=np.uint8)
        self._closed = False

    def reset(self, seeds: Sequence[int]) -> np.ndarray:
        if self._closed:
            raise RuntimeError("Arm3dFleet is closed")
        if self._pool is not None:
            list(self._pool.map(lambda args: args[0].reset_physics(args[1]), zip(self._envs, seeds, strict=True)))
        else:
            for env, s in zip(self._envs, seeds, strict=True):
                env.reset_physics(s)
        for i, env in enumerate(self._envs):
            self._frames[i] = env.render(self._renderer)
        return self._frames.copy()

    def step(self, cont: np.ndarray, btn: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict]]:
        if self._closed:
            raise RuntimeError("Arm3dFleet is closed")
        if self._pool is not None:
            results = list(self._pool.map(lambda args: args[0].step_physics(args[1]), zip(self._envs, cont, strict=True)))
        else:
            results = [env.step_physics(c) for env, c in zip(self._envs, cont, strict=True)]
        dones = np.empty(self.n, dtype=bool)
        infos: list[dict] = []
        for i, (done, info) in enumerate(results):
            dones[i] = done
            infos.append(info)
            self._frames[i] = self._envs[i].render(self._renderer)
        return self._frames.copy(), dones, infos

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        for env in self._envs:
            env.close()
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
