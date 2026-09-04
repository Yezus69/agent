"""Starts without restore (tier C2): reach the practice start by playing.

When a platform cannot snapshot state or replay inputs deterministically, the
only way back to a place is the way a person gets there: from the game's own
restart, play the skills already learned until the leg being practised
begins. An *approach* drives an instance during that phase; the practice
records those steps with ``valid=0`` so PPO learns nothing from them, and
the episode starts the moment the approach reports arrival.

Cost, stated plainly: every episode of leg N pays for legs 1..N-1 in real
time. Short legs, reliable prerequisite skills and a cheap restart are what
keep it affordable; the tiers above (savestate, snapshot, replay) are always
preferred when the platform has them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


class ScriptedApproach:
    """A test/bootstrap approach: ``policy(i, step, measure) -> action or None``
    (None = arrived). ``max_steps`` restarts the attempt."""

    def __init__(self, fleet, policy, max_steps: int = 400) -> None:
        self.fleet = fleet
        self.policy = policy
        self.max_steps = int(max_steps)
        self.steps: dict[int, int] = {}
        self.restarts = 0

    def begin(self, i: int) -> None:
        self.fleet.restart([i])
        self.steps[i] = 0
        self.restarts += 1

    def act(self, i: int, frame: np.ndarray, prev_frame: np.ndarray, measure: dict):
        """Returns (action, arrived). action is None when arrived."""
        a = self.policy(i, self.steps.get(i, 0), measure)
        if a is None:
            return None, True
        self.steps[i] = self.steps.get(i, 0) + 1
        return np.asarray(a, dtype=np.int64), False

    def after_step(self, i: int, measure: dict) -> str:
        """'' to continue, 'arrived' when the start is reached, 'restart' to try again."""
        if self.policy(i, self.steps.get(i, 0), measure) is None:
            return "arrived"
        if self.steps.get(i, 0) >= self.max_steps:
            return "restart"
        return ""


@dataclass
class _Leg:
    body: torch.nn.Module
    programs: object
    goal: dict | None
    chain: list
    horizon: int
    skill_id: int


@dataclass
class _EnvState:
    k: int = 0
    step: int = 0
    h: torch.Tensor | None = None
    prev_action: np.ndarray | None = None
    prev_frame: np.ndarray | None = None
    ctx: dict = field(default_factory=dict)
    prev_measure: dict | None = None


class SkillChainApproach:
    """Play learned skills in sequence, each with its own body, until the
    last one succeeds; that state is where the practice starts."""

    def __init__(self, fleet, legs: list[tuple], device, space, restart_grace: int = 0) -> None:
        """legs: [(body, programs, goal_measure_or_None, chain_measures, horizon, skill_id), ...]."""
        self.fleet = fleet
        self.legs = [_Leg(*leg) for leg in legs]
        self.device = device
        self.space = space
        self.env: dict[int, _EnvState] = {}
        self.restarts = 0
        self.arrivals = 0

    def begin(self, i: int) -> None:
        self.fleet.restart([i])
        frame, m = self.fleet.current(i)
        st = _EnvState()
        st.prev_frame = frame
        st.prev_measure = dict(m)
        st.prev_action = self.space.neutral()
        self._enter_leg(st, 0, m)
        self.env[i] = st
        self.restarts += 1

    def _enter_leg(self, st: _EnvState, k: int, m: dict) -> None:
        st.k = k
        st.step = 0
        st.h = None
        if k < len(self.legs):
            leg = self.legs[k]
            st.ctx = {"step": 0, "start": dict(m), "goal": leg.goal, "chain": leg.chain, "state": {}, "frame_change": 0.0}

    @torch.no_grad()
    def act(self, i: int, frame: np.ndarray, prev_frame: np.ndarray, measure: dict):
        st = self.env[i]
        if st.k >= len(self.legs):
            return None, True
        leg = self.legs[st.k]
        body = leg.body
        if st.h is None:
            st.h = body.initial_state(1, self.device)
        obs = torch.as_tensor(np.concatenate([st.prev_frame if st.prev_frame is not None else frame, frame], axis=-1)[None],
                              device=self.device)
        prev_oh = torch.as_tensor(self.space.onehot(st.prev_action[None]), device=self.device)
        skill = torch.full((1,), leg.skill_id, dtype=torch.long, device=self.device)
        body.eval()
        acts, _, _, st.h = body.act(obs, prev_oh, skill, st.h)
        a = acts[0].cpu().numpy()
        st.prev_action = a
        st.prev_frame = frame
        st.step += 1
        return a, False

    def after_step(self, i: int, measure: dict) -> str:
        st = self.env[i]
        if st.k >= len(self.legs):
            return "arrived"
        leg = self.legs[st.k]
        st.ctx["step"] = st.step
        prev = st.prev_measure if st.prev_measure is not None else measure
        try:
            done = bool(leg.programs.success(prev, measure, st.ctx))
            failed = (not done) and bool(leg.programs.failure(prev, measure, st.ctx))
        except Exception:  # noqa: BLE001
            done, failed = False, True
        st.prev_measure = dict(measure)
        if done:
            self._enter_leg(st, st.k + 1, measure)
            if st.k >= len(self.legs):
                self.arrivals += 1
                return "arrived"
            return ""
        if failed or st.step >= leg.horizon:
            return "restart"
        return ""


__all__ = ["ScriptedApproach", "SkillChainApproach"]
