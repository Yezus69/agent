from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Sequence

os.environ.setdefault("MUJOCO_GL", "egl")

import genesis
import mujoco
import numpy as np

from couch.adapter.env_proto import DomainEnv, EnvSpec
from couch.configs import load

FRAME_H = 240
FRAME_W = 320
DT = 0.002
SUBSTEPS = 50
MAX_TICKS = 140

PANDA_DIR = Path(genesis.__file__).resolve().parent / "assets" / "xml" / "franka_emika_panda"
# Base sits at (0, 0.76, 0) facing -y (joint1 = -pi/2 points Panda forward toward the belt at y=0.36 & bin at y=0.14)
PANDA_HOME_QPOS = np.array([-math.pi / 2.0, 0.12, 0.0, -2.05, 0.0, 2.15, 0.7853], dtype=np.float64)
JOINT_VEL_MAX = np.array([1.45, 1.35, 1.45, 1.45, 1.8, 1.8, 1.8], dtype=np.float64)
JOINT_LOW = np.array([-2.85, -1.70, -2.80, -3.00, -2.80, 0.05, -2.80], dtype=np.float64)
JOINT_HIGH = np.array([2.85, 1.70, 2.80, -0.15, 2.80, 3.65, 2.80], dtype=np.float64)
GRIP_OPEN_CTRL = 255.0
GRIP_CLOSED_CTRL = 0.0
GRIP_RATE = 900.0
LEASH_RAD = 0.25

BELT_X_MIN = -0.44
BELT_X_MAX = 0.44
BELT_Y_CENTER = 0.36
BELT_Y_HALF = 0.105
BELT_Y_MIN = BELT_Y_CENTER - BELT_Y_HALF
BELT_Y_MAX = BELT_Y_CENTER + BELT_Y_HALF
BELT_TOP_Z = 0.020
BIN_Y = 0.135
BIN_HALF_X = 0.105
BIN_HALF_Y = 0.085
CUBE_HALF = 0.027
CUBE_MASS = 0.075
BELT_GAIN = 14.0
BELT_MAX_FORCE = 2.0


def _build_scene_xml() -> str:
    panda_txt = (PANDA_DIR / "panda.xml").read_text(encoding="utf-8")
    body_start = panda_txt.index("<default>")
    body_end = panda_txt.rindex("</mujoco>")
    panda_inner = re.sub(r"<keyframe>[\s\S]*?</keyframe>", "", panda_txt[body_start:body_end])
    # Mount the Panda base at the back of the workbench (0, 0.76, 0) so the camera has a clean unobstructed view
    panda_inner = panda_inner.replace(
        '<body name="link0" childclass="panda">',
        '<body name="link0" pos="0 0.76 0.0" childclass="panda">',
        1,
    )
    return f"""
<mujoco model="panda_dynamic_conveyor_sort">
  <compiler angle="radian" meshdir="{(PANDA_DIR / 'assets').resolve()}" autolimits="true"/>
  <option timestep="{DT}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="5" noslip_iterations="3"/>
  <visual>
    <quality shadowsize="4096"/>
    <map znear="0.05" zfar="4.5" shadowclip="2.0" shadowscale="0.5"/>
    <global offwidth="{FRAME_W}" offheight="{FRAME_H}"/>
    <headlight ambient="0.20 0.20 0.22" diffuse="0.16 0.16 0.18" specular="0.04 0.04 0.04"/>
  </visual>

  {panda_inner}

  <asset>
    <texture name="sky_tex" type="skybox" builtin="gradient" rgb1="0.16 0.19 0.25" rgb2="0.08 0.10 0.14" width="64" height="64"/>
    <texture name="floor_tex" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.68 0.69 0.71" rgb2="0.59 0.60 0.62" mark="edge" markrgb="0.48 0.49 0.51"/>
    <texture name="belt_tex" type="2d" builtin="checker" width="256" height="256"
             rgb1="0.18 0.20 0.24" rgb2="0.24 0.27 0.32" mark="edge" markrgb="0.32 0.36 0.42"/>
    <material name="bench_mat" texture="floor_tex" texrepeat="10 10" texuniform="true" reflectance="0.02" specular="0.08"/>
    <material name="belt_mat" texture="belt_tex" texrepeat="14 4" texuniform="true" specular="0.10" shininess="0.15"/>
    <material name="rail_mat" rgba="0.38 0.41 0.48 1" specular="0.2" shininess="0.25"/>
    <material name="discard_mat" rgba="0.72 0.15 0.13 1" specular="0.08"/>
    <material name="bin_floor_mat" rgba="0.12 0.72 0.26 1" specular="0.08"/>
    <material name="bin_wall_mat" rgba="0.06 0.44 0.15 1" specular="0.14"/>
    <material name="target_cube_mat" rgba="0.96 0.12 0.10 1" specular="0.24" shininess="0.3"/>
    <material name="distractor_cube_mat" rgba="0.10 0.38 0.96 1" specular="0.24" shininess="0.3"/>
    <material name="pedestal_mat" rgba="0.22 0.24 0.28 1" specular="0.2"/>
    <material name="belt_stripe_mat" rgba="0.92 0.76 0.12 1" specular="0.1"/>
  </asset>

  <worldbody>
    <light name="sun_top" pos="-0.25 -0.45 1.85" dir="0.10 0.25 -1.0" directional="true"
           castshadow="true" diffuse="0.80 0.80 0.78" specular="0.18 0.18 0.18" ambient="0.06 0.06 0.06"/>
    <light name="fill_side" pos="0.85 -0.40 1.15" dir="-0.55 0.30 -0.70" directional="true"
           castshadow="false" diffuse="0.22 0.22 0.24" specular="0.05 0.05 0.05"/>

    <camera name="main" pos="0.18 -0.58 0.76" xyaxes="0.96 0.28 0 -0.18 0.62 0.76" fovy="47"/>

    <geom name="room_floor" type="plane" pos="0 0 -0.30" size="3.5 3.5 0.1" rgba="0.12 0.14 0.18 1"/>
    <geom name="pedestal" type="cylinder" pos="0 0.76 -0.15" size="0.12 0.15" material="pedestal_mat"/>

    <geom name="work_table" type="box" pos="0 0.30 -0.02" size="0.60 0.34 0.02" material="bench_mat"
          condim="4" friction="0.45 0.008 0.001" solref="0.008 1.0" solimp="0.95 0.99 0.001"/>

    <body name="conveyor" pos="0 {BELT_Y_CENTER} 0.0">
      <geom name="belt_surface" type="box" pos="0 0 0.010" size="0.44 {BELT_Y_HALF} 0.010" material="belt_mat"
            condim="4" friction="0.16 0.004 0.001" solref="0.008 1.0" solimp="0.95 0.99 0.001"/>
      <geom name="belt_back_rail" type="box" pos="0 {BELT_Y_HALF + 0.005} 0.018" size="0.44 0.005 0.012" material="rail_mat"
            condim="4" friction="0.3 0.005 0.001"/>
      <geom name="belt_front_trim" type="box" pos="0 -{BELT_Y_HALF + 0.003} 0.011" size="0.44 0.003 0.006" material="rail_mat"
            condim="4" friction="0.2 0.005 0.001"/>
      <geom name="belt_arrow_1" type="box" pos="-0.22 0 0.0204" size="0.055 0.009 0.0005" material="belt_stripe_mat" contype="0" conaffinity="0"/>
      <geom name="belt_arrow_2" type="box" pos="0.0 0 0.0204" size="0.055 0.009 0.0005" material="belt_stripe_mat" contype="0" conaffinity="0"/>
      <geom name="belt_arrow_3" type="box" pos="0.22 0 0.0204" size="0.055 0.009 0.0005" material="belt_stripe_mat" contype="0" conaffinity="0"/>
      <geom name="discard_zone" type="box" pos="0.51 0 0.002" size="0.065 0.11 0.002" material="discard_mat" contype="0" conaffinity="0"/>
    </body>

    <body name="goal_bin" mocap="true" pos="0.0 {BIN_Y} 0.0">
      <geom name="bin_floor" type="box" pos="0 0 0.002" size="{BIN_HALF_X} {BIN_HALF_Y} 0.002" material="bin_floor_mat"
            condim="4" friction="1.1 0.01 0.001" solref="0.008 1.0" solimp="0.95 0.99 0.001"/>
      <geom name="bin_wall_l" type="box" pos="-{BIN_HALF_X + 0.006} 0 0.018" size="0.006 {BIN_HALF_Y + 0.012} 0.018" material="bin_wall_mat"
            condim="4" friction="0.7 0.005 0.001"/>
      <geom name="bin_wall_r" type="box" pos="{BIN_HALF_X + 0.006} 0 0.018" size="0.006 {BIN_HALF_Y + 0.012} 0.018" material="bin_wall_mat"
            condim="4" friction="0.7 0.005 0.001"/>
      <geom name="bin_wall_front" type="box" pos="0 -{BIN_HALF_Y + 0.006} 0.024" size="{BIN_HALF_X + 0.012} 0.006 0.024" material="bin_wall_mat"
            condim="4" friction="0.7 0.005 0.001"/>
    </body>

    <body name="target_cube" pos="-0.30 {BELT_Y_CENTER} {BELT_TOP_Z + CUBE_HALF + 0.001}">
      <freejoint name="target_free"/>
      <geom name="target_geom" type="box" size="{CUBE_HALF} {CUBE_HALF} {CUBE_HALF}" mass="{CUBE_MASS}" material="target_cube_mat"
            condim="4" friction="0.35 0.012 0.003" solref="0.008 1.0" solimp="0.95 0.99 0.001"/>
    </body>

    <body name="distractor_cube" pos="-0.10 {BELT_Y_CENTER} {BELT_TOP_Z + CUBE_HALF + 0.001}">
      <freejoint name="distractor_free"/>
      <geom name="distractor_geom" type="box" size="{CUBE_HALF} {CUBE_HALF} {CUBE_HALF}" mass="{CUBE_MASS}" material="distractor_cube_mat"
            condim="4" friction="0.35 0.012 0.003" solref="0.008 1.0" solimp="0.95 0.99 0.001"/>
    </body>
  </worldbody>
</mujoco>
"""


_SHARED_MODEL: mujoco.MjModel | None = None


def _get_model() -> mujoco.MjModel:
    global _SHARED_MODEL
    if _SHARED_MODEL is None:
        _SHARED_MODEL = mujoco.MjModel.from_xml_string(_build_scene_xml())
    return _SHARED_MODEL


def make_spec(max_ticks: int = MAX_TICKS) -> EnvSpec:
    return EnvSpec(
        name="panda_dyn",
        cont_dim=8,
        btn_dim=0,
        action_labels=("j1_pan", "j2_shldr", "j3_roll", "j4_elbow", "j5_farm", "j6_wrist", "j7_rot", "grip"),
        brief=load("panda_dyn")["brief"],
        max_ticks=int(max_ticks),
        hz=10.0,
    )


class PandaDynEnv(DomainEnv):
    def __init__(self, max_ticks: int = MAX_TICKS, _renderer: mujoco.Renderer | None = None) -> None:
        self.spec = make_spec(max_ticks)
        self.model = _get_model()
        self.data = mujoco.MjData(self.model)
        self._owns_renderer = _renderer is None
        self._renderer = mujoco.Renderer(self.model, height=FRAME_H, width=FRAME_W) if _renderer is None else _renderer
        self._closed = False

        self._cam_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "main"))
        self._bin_mocap_id = int(self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "goal_bin")])
        self._hand_body_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand"))
        self._target_body_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_cube"))
        self._dist_body_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "distractor_cube"))
        self._target_geom_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "target_geom"))
        self._dist_geom_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "distractor_geom"))

        self._arm_qpos_adr = np.array(
            [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}")] for i in range(1, 8)],
            dtype=np.int32,
        )
        self._arm_qvel_adr = np.array(
            [self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}")] for i in range(1, 8)],
            dtype=np.int32,
        )
        self._f1_qpos_adr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint1")])
        self._f2_qpos_adr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint2")])
        self._target_qpos_adr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "target_free")])
        self._target_qvel_adr = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "target_free")])
        self._dist_qpos_adr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "distractor_free")])
        self._dist_qvel_adr = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "distractor_free")])

        robot_bodies = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in ("link4", "link5", "link6", "link7", "hand", "left_finger", "right_finger")
        }
        self._robot_geom_ids = frozenset(
            g for g in range(self.model.ngeom) if int(self.model.geom_bodyid[g]) in robot_bodies
        )

        self._target_q = PANDA_HOME_QPOS.copy()
        self._grip_ctrl = GRIP_OPEN_CTRL
        self._belt_speed = 0.075
        self._tick = 0
        self._touched_target_ever = False
        self._success_streak = 0
        self._first_success_tick: int | None = None

    def _ee_world_pos(self) -> np.ndarray:
        hand_pos = self.data.xpos[self._hand_body_id]
        hand_mat = self.data.xmat[self._hand_body_id].reshape(3, 3)
        return (hand_pos + hand_mat @ np.array([0.0, 0.0, 0.095], dtype=np.float64)).copy()

    def _apply_conveyor_forces(self) -> None:
        self.data.xfrc_applied[self._target_body_id, :] = 0.0
        self.data.xfrc_applied[self._dist_body_id, :] = 0.0
        for bid, vadr in ((self._target_body_id, self._target_qvel_adr), (self._dist_body_id, self._dist_qvel_adr)):
            pos = self.data.xpos[bid]
            if (
                BELT_X_MIN <= pos[0] <= BELT_X_MAX
                and BELT_Y_MIN <= pos[1] <= BELT_Y_MAX
                and (BELT_TOP_Z - 0.005) <= pos[2] <= (BELT_TOP_Z + CUBE_HALF + 0.015)
            ):
                vx = float(self.data.qvel[vadr])
                fx = float(np.clip(BELT_GAIN * (self._belt_speed - vx), -BELT_MAX_FORCE, BELT_MAX_FORCE))
                self.data.xfrc_applied[bid, 0] = fx

    def reset_physics(self, seed: int) -> None:
        rng = np.random.default_rng(int(seed))
        mujoco.mj_resetData(self.model, self.data)

        self._belt_speed = float(rng.uniform(0.062, 0.088))
        bin_x = float(rng.uniform(-0.14, 0.16))
        self.data.mocap_pos[self._bin_mocap_id] = [bin_x, BIN_Y, 0.0]
        self.data.mocap_quat[self._bin_mocap_id] = [1.0, 0.0, 0.0, 0.0]

        red_x = float(rng.uniform(-0.37, -0.22))
        red_y = float(rng.uniform(BELT_Y_MIN + 0.04, BELT_Y_MAX - 0.04))
        red_yaw = float(rng.uniform(-math.pi, math.pi))

        blue_ahead = bool(rng.random() < 0.5)
        dx_sep = float(rng.uniform(0.16, 0.23))
        blue_x = float(np.clip(red_x + (dx_sep if blue_ahead else -dx_sep), -0.40, 0.05))
        if abs(blue_x - red_x) < 0.13:
            blue_x = red_x + 0.19
        blue_y = float(rng.uniform(BELT_Y_MIN + 0.04, BELT_Y_MAX - 0.04))
        blue_yaw = float(rng.uniform(-math.pi, math.pi))

        z0 = BELT_TOP_Z + CUBE_HALF + 0.001
        self.data.qpos[self._target_qpos_adr : self._target_qpos_adr + 3] = [red_x, red_y, z0]
        self.data.qpos[self._target_qpos_adr + 3 : self._target_qpos_adr + 7] = [
            math.cos(0.5 * red_yaw), 0.0, 0.0, math.sin(0.5 * red_yaw)
        ]
        self.data.qpos[self._dist_qpos_adr : self._dist_qpos_adr + 3] = [blue_x, blue_y, z0]
        self.data.qpos[self._dist_qpos_adr + 3 : self._dist_qpos_adr + 7] = [
            math.cos(0.5 * blue_yaw), 0.0, 0.0, math.sin(0.5 * blue_yaw)
        ]

        q_jitter = rng.uniform(
            [-0.25, -0.14, -0.16, -0.16, -0.16, -0.16, -0.25],
            [0.25, 0.14, 0.16, 0.16, 0.16, 0.16, 0.25],
        )
        q_init = np.clip(PANDA_HOME_QPOS + q_jitter, JOINT_LOW, JOINT_HIGH)
        self._target_q = q_init.copy()
        self._grip_ctrl = GRIP_OPEN_CTRL

        self.data.qpos[self._arm_qpos_adr] = q_init
        self.data.qpos[self._f1_qpos_adr] = 0.04
        self.data.qpos[self._f2_qpos_adr] = 0.04
        self.data.qvel[:] = 0.0
        self.data.qvel[self._target_qvel_adr] = self._belt_speed
        self.data.qvel[self._dist_qvel_adr] = self._belt_speed
        self.data.ctrl[:7] = q_init
        self.data.ctrl[7] = GRIP_OPEN_CTRL
        mujoco.mj_forward(self.model, self.data)
        for _ in range(10):
            self._apply_conveyor_forces()
            mujoco.mj_step(self.model, self.data)

        self._tick = 0
        self._touched_target_ever = False
        self._success_streak = 0
        self._first_success_tick = None

    def render(self, renderer: mujoco.Renderer | None = None) -> np.ndarray:
        r = self._renderer if renderer is None else renderer
        r.update_scene(self.data, camera=self._cam_id)
        return np.asarray(r.render(), dtype=np.uint8).copy()

    def reset(self, seed: int) -> np.ndarray:
        if self._closed:
            raise RuntimeError("PandaDynEnv is closed")
        self.reset_physics(seed)
        return self.render()

    def step_physics(self, cont: np.ndarray) -> tuple[bool, dict]:
        c = np.clip(np.asarray(cont, dtype=np.float64).reshape(8), -1.0, 1.0)
        q_vel = c[:7] * JOINT_VEL_MAX
        desired_grip = GRIP_OPEN_CTRL if c[7] >= 0.0 else GRIP_CLOSED_CTRL
        grip_step = GRIP_RATE * DT
        target_q = self._target_q.copy()
        grip_ctrl = self._grip_ctrl
        sub_dq = q_vel * DT

        touched_now = False
        for _ in range(SUBSTEPS):
            target_q = np.clip(target_q + sub_dq, JOINT_LOW, JOINT_HIGH)
            diff = desired_grip - grip_ctrl
            if abs(diff) <= grip_step:
                grip_ctrl = desired_grip
            else:
                grip_ctrl += math.copysign(grip_step, diff)
            self.data.ctrl[:7] = target_q
            self.data.ctrl[7] = grip_ctrl
            self._apply_conveyor_forces()
            mujoco.mj_step(self.model, self.data)

        actual_q = self.data.qpos[self._arm_qpos_adr].copy()
        self._target_q = np.clip(target_q, actual_q - LEASH_RAD, actual_q + LEASH_RAD)
        self._target_q = np.clip(self._target_q, JOINT_LOW, JOINT_HIGH)
        self._grip_ctrl = grip_ctrl
        self._tick += 1

        for i in range(int(self.data.ncon)):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 == self._target_geom_id and g2 in self._robot_geom_ids) or (
                g2 == self._target_geom_id and g1 in self._robot_geom_ids
            ):
                touched_now = True
                break
        if touched_now:
            self._touched_target_ever = True

        done = self._tick >= self.spec.max_ticks
        return done, self._eval_info(touched_now)

    def _in_bin(self, pos: np.ndarray, bin_pos: np.ndarray) -> bool:
        return bool(
            abs(pos[0] - bin_pos[0]) < (BIN_HALF_X - 0.004)
            and abs(pos[1] - bin_pos[1]) < (BIN_HALF_Y - 0.004)
            and -0.02 < pos[2] < 0.095
        )

    def _eval_info(self, touched_now: bool) -> dict:
        red_pos = self.data.xpos[self._target_body_id].copy()
        blue_pos = self.data.xpos[self._dist_body_id].copy()
        bin_pos = self.data.mocap_pos[self._bin_mocap_id].copy()
        ee_pos = self._ee_world_pos()

        red_in_bin = self._in_bin(red_pos, bin_pos)
        blue_in_bin = self._in_bin(blue_pos, bin_pos)
        red_off_belt_toward_bin = bool(red_pos[1] < BELT_Y_MIN - 0.005 and red_pos[2] > -0.02)
        red_discarded = bool(red_pos[0] > BELT_X_MAX + 0.01 or red_pos[2] < -0.04)

        if red_in_bin and not blue_in_bin:
            self._success_streak += 1
        else:
            self._success_streak = 0
        success = self._success_streak >= 3
        if success and self._first_success_tick is None:
            self._first_success_tick = self._tick

        ee_to_red = float(np.linalg.norm(ee_pos - red_pos))
        red_to_bin = float(np.linalg.norm(red_pos[:2] - bin_pos[:2]))
        if success:
            stage = 4
        elif red_in_bin:
            stage = 3
        elif red_off_belt_toward_bin:
            stage = 2
        elif self._touched_target_ever or ee_to_red < 0.09:
            stage = 1
        else:
            stage = 0

        return {
            "touched_target": bool(touched_now),
            "touched_ever": bool(self._touched_target_ever),
            "red_off_belt": red_off_belt_toward_bin,
            "red_in_bin": red_in_bin,
            "blue_in_bin": blue_in_bin,
            "red_discarded": red_discarded,
            "success": success,
            "stage": stage,
            "first_success_tick": self._first_success_tick,
            "ee_to_red": round(ee_to_red, 4),
            "red_to_bin": round(red_to_bin, 4),
            "belt_speed": round(self._belt_speed, 4),
            "red_pos": red_pos.astype(np.float32),
            "ee_pos": ee_pos.astype(np.float32),
            "bin_pos": bin_pos.astype(np.float32),
        }

    def step(self, cont: np.ndarray, btn: np.ndarray) -> tuple[np.ndarray, bool, dict]:
        if self._closed:
            raise RuntimeError("PandaDynEnv is closed")
        done, info = self.step_physics(cont)
        return self.render(), done, info

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_renderer and self._renderer is not None:
            self._renderer.close()
        self._renderer = None


class PandaDynRealtimeEnv(DomainEnv):
    """True wall-clock real-time physics thread: MuJoCo NEVER pauses for slow models."""

    def __init__(self, max_ticks: int = MAX_TICKS, hz: float = 10.0) -> None:
        self._env = PandaDynEnv(max_ticks=max_ticks)
        self.spec = self._env.spec
        self._hz = float(hz)
        self._period_s = 1.0 / self._hz
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cmd_cont = np.zeros(8, dtype=np.float32)
        self._latest_qpos: np.ndarray | None = None
        self._latest_mocap: np.ndarray | None = None
        self._latest_info: dict = {}
        self._latest_capture_ns: int = 0
        self._sim_ticks = 0
        self._sim_done = False
        self._closed = False
        self._render_data = mujoco.MjData(self._env.model)

    def _stop_thread(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._stop.clear()

    def _snapshot_locked(self) -> None:
        self._latest_qpos = self._env.data.qpos.copy()
        self._latest_mocap = self._env.data.mocap_pos.copy()
        self._latest_capture_ns = time.perf_counter_ns()

    def _render_latest(self) -> tuple[np.ndarray, int, dict, bool]:
        with self._lock:
            qpos = self._latest_qpos.copy()
            mocap = self._latest_mocap.copy()
            cap_ns = int(self._latest_capture_ns)
            info = dict(self._latest_info)
            done = bool(self._sim_done)
        self._render_data.qpos[:] = qpos
        self._render_data.mocap_pos[:] = mocap
        mujoco.mj_forward(self._env.model, self._render_data)
        self._env._renderer.update_scene(self._render_data, camera=self._env._cam_id)
        rgb = np.asarray(self._env._renderer.render(), dtype=np.uint8).copy()
        return rgb, cap_ns, info, done

    def _physics_loop(self) -> None:
        # Advance continuous physics & refresh camera state at 30 Hz (real 30 fps camera, 10 Hz control ticks)
        cam_sub_per_tick = 3
        sub_period_s = self._period_s / cam_sub_per_tick
        sub_count = 0
        next_t = time.perf_counter() + sub_period_s
        while not self._stop.is_set():
            now = time.perf_counter()
            if now < next_t:
                time.sleep(min(0.001, next_t - now))
                continue
            with self._lock:
                cmd = self._cmd_cont.copy()
                # Step 1/3 of a 10 Hz tick so camera timestamps stay fresh at 30 Hz while total physics time is identical
                c = np.clip(cmd.astype(np.float64), -1.0, 1.0)
                q_vel = c[:7] * JOINT_VEL_MAX
                desired_grip = GRIP_OPEN_CTRL if c[7] >= 0.0 else GRIP_CLOSED_CTRL
                grip_step = GRIP_RATE * DT
                n_sub = SUBSTEPS // cam_sub_per_tick + (1 if sub_count < (SUBSTEPS % cam_sub_per_tick) else 0)
                target_q = self._env._target_q.copy()
                grip_ctrl = self._env._grip_ctrl
                for _ in range(n_sub):
                    target_q = np.clip(target_q + q_vel * DT, JOINT_LOW, JOINT_HIGH)
                    diff = desired_grip - grip_ctrl
                    grip_ctrl = desired_grip if abs(diff) <= grip_step else grip_ctrl + math.copysign(grip_step, diff)
                    self._env.data.ctrl[:7] = target_q
                    self._env.data.ctrl[7] = grip_ctrl
                    self._env._apply_conveyor_forces()
                    mujoco.mj_step(self._env.model, self._env.data)
                actual_q = self._env.data.qpos[self._env._arm_qpos_adr].copy()
                self._env._target_q = np.clip(np.clip(target_q, actual_q - LEASH_RAD, actual_q + LEASH_RAD), JOINT_LOW, JOINT_HIGH)
                self._env._grip_ctrl = grip_ctrl
                sub_count += 1
                if sub_count >= cam_sub_per_tick:
                    sub_count = 0
                    self._env._tick += 1
                    self._sim_ticks += 1
                    touched_now = False
                    for i in range(int(self._env.data.ncon)):
                        con = self._env.data.contact[i]
                        g1, g2 = int(con.geom1), int(con.geom2)
                        if (g1 == self._env._target_geom_id and g2 in self._env._robot_geom_ids) or (
                            g2 == self._env._target_geom_id and g1 in self._env._robot_geom_ids
                        ):
                            touched_now = True
                            break
                    if touched_now:
                        self._env._touched_target_ever = True
                    self._latest_info = self._env._eval_info(touched_now)
                    self._sim_done = self._env._tick >= self._env.spec.max_ticks
                self._snapshot_locked()
                done = self._sim_done
            next_t += sub_period_s
            if done:
                break

    def reset(self, seed: int) -> np.ndarray:
        if self._closed:
            raise RuntimeError("PandaDynRealtimeEnv is closed")
        self._stop_thread()
        with self._lock:
            self._cmd_cont.fill(0.0)
            self._env.reset_physics(int(seed))
            self._sim_ticks = 0
            self._sim_done = False
            self._latest_info = self._env._eval_info(False)
            self._snapshot_locked()
        rgb, cap_ns, _, _ = self._render_latest()
        self._last_obs_cap_ns = cap_ns
        self._thread = threading.Thread(target=self._physics_loop, daemon=True)
        self._thread.start()
        return rgb

    def step_rt(self, cont: np.ndarray, btn: np.ndarray, deadline_ns: int) -> tuple[np.ndarray, bool, dict, float]:
        if self._closed:
            raise RuntimeError("PandaDynRealtimeEnv is closed")
        c = np.clip(np.asarray(cont, dtype=np.float32).reshape(8), -1.0, 1.0)
        with self._lock:
            self._cmd_cont[:] = c
        sent_ns = time.perf_counter_ns()
        dt_ms = (sent_ns - int(self._last_obs_cap_ns)) / 1e6
        while (rem_ns := deadline_ns - time.perf_counter_ns()) > 0:
            time.sleep(min(0.002, rem_ns / 1e9))
        rgb, cap_ns, info, done = self._render_latest()
        self._last_obs_cap_ns = cap_ns
        return rgb, done, info, float(dt_ms)

    def step(self, cont: np.ndarray, btn: np.ndarray) -> tuple[np.ndarray, bool, dict]:
        deadline_ns = time.perf_counter_ns() + round(1_000_000_000 / self._hz)
        rgb, done, info, _ = self.step_rt(cont, btn, deadline_ns)
        return rgb, done, info

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_thread()
        self._env.close()


class PandaDynFleet:
    def __init__(self, n: int, max_ticks: int = MAX_TICKS, workers: int | None = None) -> None:
        self.n = int(n)
        self.spec = make_spec(max_ticks)
        self._model = _get_model()
        self._renderer = mujoco.Renderer(self._model, height=FRAME_H, width=FRAME_W)
        self._envs = [PandaDynEnv(max_ticks=max_ticks, _renderer=self._renderer) for _ in range(self.n)]
        max_w = min(self.n, os.cpu_count() or 4) if workers is None else int(workers)
        self._pool = ThreadPoolExecutor(max_workers=max_w) if self.n > 1 and max_w > 1 else None
        self._frames = np.empty((self.n, FRAME_H, FRAME_W, 3), dtype=np.uint8)
        self._closed = False

    def reset(self, seeds: Sequence[int]) -> np.ndarray:
        if self._closed:
            raise RuntimeError("PandaDynFleet is closed")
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
            raise RuntimeError("PandaDynFleet is closed")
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
