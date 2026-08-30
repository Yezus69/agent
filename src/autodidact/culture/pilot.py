"""Pixel-only VLM pilots for menus and internally generated seed play."""

from __future__ import annotations

from collections.abc import Callable
from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol, Sequence, TypeVar

import numpy as np
from pydantic import BaseModel

from autodidact.contracts import Action, Observation
from autodidact.device import GameDevice

from .macros import (
    MacroCommand,
    MacroCompiler,
)


ResponseModel = TypeVar("ResponseModel", bound=BaseModel)
ImageInput = np.ndarray | Path
TerminalVerifier = Callable[[Observation], bool]


class StructuredCultureClient(Protocol):
    """The narrow transport surface required by a visual pilot."""

    def complete_model(
        self,
        images: Sequence[ImageInput],
        prompt: str,
        response_model: type[ResponseModel],
        *,
        max_tokens: int | None = None,
    ) -> ResponseModel: ...


@dataclass(frozen=True, slots=True)
class PilotDecision:
    """One auditable visual decision and its compiled pad actions."""

    observed_at_ms: int
    command: MacroCommand
    actions: tuple[Action, ...]


class PilotRunStatus(str, Enum):
    MODEL_DECLARED_DONE = "model_declared_done"
    SIM_TIME_BUDGET = "sim_time_budget"
    DECISION_BUDGET = "decision_budget"


@dataclass(frozen=True, slots=True)
class PilotRunResult:
    """Bounded pilot stop reason, never a verified outcome or reward signal."""

    status: PilotRunStatus
    decisions: int
    simulated_ms: int
    last_target: str | None

    @property
    def declared_done(self) -> bool:
        """Whether the acting model asked to stop, not whether a goal passed."""

        return self.status is PilotRunStatus.MODEL_DECLARED_DONE


class VisualMacroPilot:
    """Turn canonical pixel observations into bounded controller macros.

    No status text, game state, or adapter telemetry enters this class.  The
    prompt may contain a human-readable goal, while every situational input is
    a frame carried by the canonical Observation contract.
    """

    def __init__(
        self,
        client: StructuredCultureClient,
        compiler: MacroCompiler,
        prompt: str,
        *,
        history_frames: int = 4,
        max_tokens: int = 192,
        require_high_resolution: bool = False,
        terminal_verifier: TerminalVerifier | None = None,
    ) -> None:
        if not isinstance(compiler, MacroCompiler):
            raise TypeError("compiler must be a MacroCompiler")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("pilot prompt must be non-blank")
        for name, value in (
            ("history_frames", history_frames),
            ("max_tokens", max_tokens),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(require_high_resolution, bool):
            raise TypeError("require_high_resolution must be a bool")
        if terminal_verifier is not None and not callable(terminal_verifier):
            raise TypeError("terminal_verifier must be callable or None")

        self._client = client
        self._compiler = compiler
        self._prompt = _with_controller_vocabulary(prompt.strip(), compiler)
        self._max_tokens = max_tokens
        self._require_high_resolution = require_high_resolution
        self._terminal_verifier = terminal_verifier
        self._terminal_rejected = False
        self._history: deque[np.ndarray] = deque(maxlen=history_frames)
        self._response_model = compiler.response_model

    @property
    def prompt(self) -> str:
        return self._prompt

    def reset(self) -> None:
        """Forget visual history at an episode or reset boundary."""

        self._history.clear()
        self._terminal_rejected = False

    def decide(self, observation: Observation) -> PilotDecision:
        """Request and compile one decision without mutating a device."""

        if not isinstance(observation, Observation):
            raise TypeError("observation must be the canonical Observation contract")
        frame = _owned_visual_frame(observation)
        self._history.append(frame)
        decision_prompt = self._prompt
        if self._terminal_rejected:
            decision_prompt = (
                f"{decision_prompt}\nA separate pixel-only terminal check rejected "
                "your previous declared_done request on the newest scene. The "
                "objective is not yet visibly verified. Continue acting and do not "
                "declare done again until newer pixels satisfy every terminal "
                "condition."
            )
        command = self._client.complete_model(
            tuple(self._history),
            decision_prompt,
            self._response_model,
            max_tokens=self._max_tokens,
        )
        if not isinstance(command, MacroCommand):
            raise TypeError("culture client returned the wrong response model")
        return PilotDecision(
            observed_at_ms=observation.t_game_ms,
            command=command,
            actions=self._compiler.compile(command),
        )

    def step(self, device: GameDevice) -> PilotDecision:
        """Read pixels once, decide once, and execute the resulting macro."""

        observation = self._refresh_keyframe(device, _canonical_observation(device.read()))
        decision = self.decide(observation)
        for action in decision.actions:
            device.write(action)
        return decision

    def run(
        self,
        device: GameDevice,
        *,
        max_simulated_ms: int,
        max_decisions: int,
    ) -> PilotRunResult:
        """Run within both game-time and decision-count hard limits.

        The decision cap is independent of game time, so a stalled clock or a
        device returning repeated frames cannot trap the caller in a loop.
        """

        for name, value in (
            ("max_simulated_ms", max_simulated_ms),
            ("max_decisions", max_decisions),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        self.reset()
        observation = _canonical_observation(device.read())
        first_ms = observation.t_game_ms
        last_ms = first_ms
        last_target: str | None = None
        for decision_number in range(max_decisions):
            _require_monotone_time(observation.t_game_ms, last_ms)
            last_ms = observation.t_game_ms
            elapsed = last_ms - first_ms
            if elapsed >= max_simulated_ms:
                return PilotRunResult(
                    status=PilotRunStatus.SIM_TIME_BUDGET,
                    decisions=decision_number,
                    simulated_ms=elapsed,
                    last_target=last_target,
                )

            if self._needs_keyframe(observation):
                keyframe_ms = 1_000
                if elapsed + keyframe_ms > max_simulated_ms:
                    return PilotRunResult(
                        status=PilotRunStatus.SIM_TIME_BUDGET,
                        decisions=decision_number,
                        simulated_ms=elapsed,
                        last_target=last_target,
                    )
                observation = self._refresh_keyframe(device, observation)
                _require_monotone_time(observation.t_game_ms, last_ms)
                last_ms = observation.t_game_ms
                elapsed = last_ms - first_ms
                if elapsed >= max_simulated_ms:
                    return PilotRunResult(
                        status=PilotRunStatus.SIM_TIME_BUDGET,
                        decisions=decision_number,
                        simulated_ms=elapsed,
                        last_target=last_target,
                    )

            decision = self.decide(observation)
            last_target = decision.command.target
            if decision.command.declared_done:
                if self._terminal_is_accepted(observation):
                    return PilotRunResult(
                        status=PilotRunStatus.MODEL_DECLARED_DONE,
                        decisions=decision_number + 1,
                        simulated_ms=elapsed,
                        last_target=last_target,
                    )
                self._terminal_rejected = True
                correction_ms = 1_000
                if elapsed + correction_ms > max_simulated_ms:
                    return PilotRunResult(
                        status=PilotRunStatus.SIM_TIME_BUDGET,
                        decisions=decision_number + 1,
                        simulated_ms=elapsed,
                        last_target=last_target,
                    )
                device.write(
                    Action(
                        stick=(0.0, 0.0),
                        buttons=0,
                        chunk_len=self._compiler.tick_hz,
                    )
                )
                observation = _canonical_observation(device.read())
                _require_monotone_time(observation.t_game_ms, last_ms)
                last_ms = observation.t_game_ms
                continue
            self._terminal_rejected = False
            action_frames = sum(action.chunk_len for action in decision.actions)
            remaining_ms = max_simulated_ms - elapsed
            if action_frames * 1_000 > remaining_ms * self._compiler.tick_hz:
                return PilotRunResult(
                    status=PilotRunStatus.SIM_TIME_BUDGET,
                    decisions=decision_number + 1,
                    simulated_ms=elapsed,
                    last_target=last_target,
                )
            for action in decision.actions:
                device.write(action)
            previous_ms = last_ms
            observation = _canonical_observation(device.read())
            _require_monotone_time(observation.t_game_ms, previous_ms)
            last_ms = observation.t_game_ms
            elapsed = last_ms - first_ms
            if elapsed >= max_simulated_ms:
                return PilotRunResult(
                    status=PilotRunStatus.SIM_TIME_BUDGET,
                    decisions=decision_number + 1,
                    simulated_ms=elapsed,
                    last_target=last_target,
                )

        return PilotRunResult(
            status=PilotRunStatus.DECISION_BUDGET,
            decisions=max_decisions,
            simulated_ms=last_ms - first_ms,
            last_target=last_target,
        )

    def _needs_keyframe(self, observation: Observation) -> bool:
        return self._require_high_resolution and observation.frame_hi_u8 is None

    def _terminal_is_accepted(self, observation: Observation) -> bool:
        if self._terminal_verifier is None:
            return True
        accepted = self._terminal_verifier(observation)
        if not isinstance(accepted, bool):
            raise TypeError("terminal_verifier must return a bool")
        return accepted

    def _refresh_keyframe(
        self,
        device: GameDevice,
        observation: Observation,
    ) -> Observation:
        if not self._needs_keyframe(observation):
            return observation
        device.write(
            Action(
                stick=(0.0, 0.0),
                buttons=0,
                chunk_len=self._compiler.tick_hz,
            )
        )
        refreshed = _canonical_observation(device.read())
        if refreshed.frame_hi_u8 is None:
            raise RuntimeError(
                "device did not emit a high-resolution frame after one second"
            )
        return refreshed


class MenuPilot(VisualMacroPilot):
    """Culture role that crosses boot, file-select, and game menus."""


class SeedPlayer(VisualMacroPilot):
    """Culture role that generates I2-legal gameplay experience."""


def _owned_visual_frame(observation: Observation) -> np.ndarray:
    source = (
        observation.frame_hi_u8
        if observation.frame_hi_u8 is not None
        else observation.frame_u8
    )
    frame = np.array(source, dtype=np.uint8, copy=True, order="C")
    frame.setflags(write=False)
    return frame


def _canonical_observation(value: object) -> Observation:
    if not isinstance(value, Observation):
        raise TypeError("device must return the canonical Observation contract")
    return value


def _require_monotone_time(current_ms: int, previous_ms: int) -> None:
    if current_ms < previous_ms:
        raise RuntimeError(
            f"pilot observation time regressed from {previous_ms} to {current_ms} ms"
        )


def _with_controller_vocabulary(prompt: str, compiler: MacroCompiler) -> str:
    buttons = ", ".join(compiler.layout.buttons)
    return (
        f"{prompt}\n\n"
        f"AVAILABLE BUTTONS: {buttons}. Use only these exact names. "
        f"A command using buttons needs hold_ms >= {compiler.minimum_button_ms}. "
        "A declared-done command must use stick [0, 0] with empty press and hold "
        "lists."
    )


__all__ = [
    "MenuPilot",
    "PilotDecision",
    "PilotRunResult",
    "PilotRunStatus",
    "SeedPlayer",
    "StructuredCultureClient",
    "TerminalVerifier",
    "VisualMacroPilot",
]
