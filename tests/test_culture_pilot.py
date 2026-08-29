"""Menu and seed pilots consume only canonical pixels and always terminate."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Sequence, TypeVar

import numpy as np
from pydantic import BaseModel
import pytest

from autodidact.contracts import Action, Observation
from autodidact.culture.macros import MacroCommand, MacroCompiler, SM64_CONTROLLER
from autodidact.culture.pilot import (
    MenuPilot,
    PilotRunStatus,
    SeedPlayer,
)
from autodidact.culture.sm64 import (
    build_sm64_menu_pilot,
    build_sm64_seed_player,
    sm64_macro_contract,
)


ResponseModel = TypeVar("ResponseModel", bound=BaseModel)


def _observation(value: int, t_game_ms: int, *, high: bool = True) -> Observation:
    return Observation(
        frame_u8=np.full((90, 160, 3), value, dtype=np.uint8),
        frame_hi_u8=(
            np.full((360, 640, 3), value + 1, dtype=np.uint8) if high else None
        ),
        audio_i16=None,
        t_game_ms=t_game_ms,
    )


def _command(
    *,
    declared_done: bool = False,
    hold_ms: int = 1_000,
    press: tuple[str, ...] = (),
) -> MacroCommand:
    return MacroCommand(
        stick=(0.0, 0.0) if declared_done else (0.0, 1.0),
        hold_ms=hold_ms,
        press=press,
        hold=(),
        target="playable world" if declared_done else "visible doorway",
        declared_done=declared_done,
    )


class FakeClient:
    def __init__(self, replies: Sequence[MacroCommand]) -> None:
        self.replies = deque(replies)
        self.calls: list[
            tuple[tuple[np.ndarray | Path, ...], str, type, int | None]
        ] = []

    def complete_model(
        self,
        images: Sequence[np.ndarray | Path],
        prompt: str,
        response_model: type[ResponseModel],
        *,
        max_tokens: int | None = None,
    ) -> ResponseModel:
        self.calls.append((tuple(images), prompt, response_model, max_tokens))
        reply = self.replies.popleft()
        return response_model.model_validate(reply.model_dump())


class FakeDevice:
    def __init__(self, observations: Sequence[Observation]) -> None:
        self.observations = deque(observations)
        self.writes: list[Action] = []

    def read(self) -> Observation:
        if len(self.observations) > 1:
            return self.observations.popleft()
        return self.observations[0]

    def write(self, action: Action) -> None:
        self.writes.append(action)


class AdvancingDevice:
    def __init__(self, *, tick_hz: int = 30) -> None:
        self.tick_hz = tick_hz
        self.t_game_ms = 0
        self.writes: list[Action] = []

    def read(self) -> Observation:
        return _observation(1, self.t_game_ms)

    def write(self, action: Action) -> None:
        self.writes.append(action)
        self.t_game_ms += action.chunk_len * 1_000 // self.tick_hz


def _pilot(client: FakeClient, *, history_frames: int = 4) -> MenuPilot:
    return MenuPilot(
        client,
        MacroCompiler(SM64_CONTROLLER, tick_hz=30),
        "Drive menus using only what is visible.",
        history_frames=history_frames,
    )


def test_decide_prefers_high_resolution_pixels_and_owns_visual_history() -> None:
    client = FakeClient([_command(), _command(press=("A",))])
    pilot = _pilot(client, history_frames=2)
    first = _observation(10, 100)
    first_source = first.frame_hi_u8
    assert first_source is not None

    decision = pilot.decide(first)
    assert decision.observed_at_ms == 100
    sent_first = client.calls[0][0][0]
    assert isinstance(sent_first, np.ndarray)
    assert sent_first.shape == (360, 640, 3)
    assert not sent_first.flags.writeable
    first_source.fill(99)
    assert np.all(sent_first == 11)

    pilot.decide(_observation(20, 200, high=False))
    sent_history = client.calls[1][0]
    assert [image.shape for image in sent_history if isinstance(image, np.ndarray)] == [
        (360, 640, 3),
        (90, 160, 3),
    ]
    assert issubclass(client.calls[1][2], MacroCommand)


def test_step_compiles_and_writes_only_the_returned_canonical_actions() -> None:
    client = FakeClient([_command(press=("A",))])
    device = FakeDevice([_observation(1, 0)])
    decision = _pilot(client).step(device)
    assert device.writes == list(decision.actions)
    assert device.writes == [
        Action(stick=(0.0, 1.0), buttons=0x8000, chunk_len=3),
        Action(stick=(0.0, 1.0), buttons=0, chunk_len=27),
    ]


def test_declared_done_decision_never_writes_to_the_device() -> None:
    client = FakeClient([_command(declared_done=True)])
    device = FakeDevice([_observation(1, 0)])
    decision = _pilot(client).step(device)
    assert decision.command.declared_done
    assert decision.actions == ()
    assert device.writes == []


def test_run_has_an_independent_decision_cap_for_a_stalled_game_clock() -> None:
    client = FakeClient([_command(), _command(), _command()])
    device = FakeDevice([_observation(1, 50)])
    result = _pilot(client).run(
        device,
        max_simulated_ms=180_000,
        max_decisions=3,
    )
    assert result.status is PilotRunStatus.DECISION_BUDGET
    assert result.decisions == 3
    assert result.simulated_ms == 0
    assert len(client.calls) == 3
    assert len(device.writes) == 3


def test_run_checks_simulated_time_before_requesting_or_writing_again() -> None:
    client = FakeClient([_command(hold_ms=100), _command(hold_ms=100)])
    device = FakeDevice(
        [
            _observation(1, 100),
            _observation(2, 200),
            _observation(3, 1_200),
        ]
    )
    result = _pilot(client).run(
        device,
        max_simulated_ms=1_000,
        max_decisions=10,
    )
    assert result.status is PilotRunStatus.SIM_TIME_BUDGET
    assert result.decisions == 2
    assert result.simulated_ms == 1_100
    assert len(client.calls) == 2
    assert len(device.writes) == 2


def test_decision_budget_accounts_for_the_final_executed_macro() -> None:
    client = FakeClient([_command(hold_ms=5_000)])
    device = AdvancingDevice()
    result = _pilot(client).run(
        device,
        max_simulated_ms=10_000,
        max_decisions=1,
    )
    assert result.status is PilotRunStatus.DECISION_BUDGET
    assert result.simulated_ms == 5_000
    assert len(device.writes) == 1


def test_run_does_not_start_a_macro_that_would_cross_its_time_budget() -> None:
    client = FakeClient([_command(hold_ms=5_000)])
    device = AdvancingDevice()
    result = _pilot(client).run(
        device,
        max_simulated_ms=1_000,
        max_decisions=2,
    )
    assert result.status is PilotRunStatus.SIM_TIME_BUDGET
    assert result.decisions == 1
    assert result.simulated_ms == 0
    assert device.writes == []


def test_run_fails_on_a_regressing_device_clock() -> None:
    client = FakeClient([_command(hold_ms=100)])
    device = FakeDevice([_observation(1, 100), _observation(2, 99)])
    with pytest.raises(RuntimeError, match="regressed"):
        _pilot(client).run(
            device,
            max_simulated_ms=1_000,
            max_decisions=2,
        )


def test_run_reports_model_declaration_and_seed_goal_is_prompt_only() -> None:
    client = FakeClient([_command(declared_done=True)])
    seed = SeedPlayer(
        client,
        MacroCompiler(SM64_CONTROLLER, tick_hz=30),
        "Play from pixels. CURRENT GOAL: Collect the first Power Star",
    )
    device = FakeDevice([_observation(7, 500)])
    result = seed.run(device, max_simulated_ms=5_000, max_decisions=2)
    assert result.declared_done
    assert result.status is PilotRunStatus.MODEL_DECLARED_DONE
    assert result.decisions == 1
    assert result.simulated_ms == 0
    assert "Collect the first Power Star" in client.calls[0][1]
    assert "AVAILABLE BUTTONS: A, B, Z, START" in client.calls[0][1]
    assert len(client.calls[0][0]) == 1
    assert device.writes == []


def test_pilot_rejects_noncanonical_input_and_unbounded_run_settings() -> None:
    client = FakeClient([_command()])
    pilot = _pilot(client)
    with pytest.raises(TypeError, match="canonical Observation"):
        pilot.decide(object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_decisions"):
        pilot.run(
            FakeDevice([_observation(1, 0)]),
            max_simulated_ms=1_000,
            max_decisions=0,
        )


def test_sm64_factories_render_the_closed_macro_contract_and_goal() -> None:
    menu_client = FakeClient([_command(declared_done=True)])
    menu = build_sm64_menu_pilot(menu_client)
    menu.decide(_observation(1, 0))
    menu_prompt = menu_client.calls[0][1]
    assert "Bob-omb Battlefield" in menu_prompt
    assert "positive y moves forward" in menu_prompt
    assert '"stick"' in menu_prompt
    assert "action_id" not in menu_prompt

    seed_client = FakeClient([_command(declared_done=True)])
    seed = build_sm64_seed_player(seed_client, "Collect the first Power Star")
    seed.decide(_observation(2, 0))
    seed_prompt = seed_client.calls[0][1]
    assert "Collect the first Power Star" in seed_prompt
    assert "King Bob-omb" in seed_prompt
    assert "A, B, Z, START" in sm64_macro_contract()

    with pytest.raises(ValueError, match="non-blank"):
        build_sm64_seed_player(seed_client, "   ")
