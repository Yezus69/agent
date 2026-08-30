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
    VisibleBobOmbScene,
    VisibleSm64MenuScene,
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


def _menu_scene(
    scene: str,
    *,
    mario: bool = False,
    hud: bool = False,
    text: bool = False,
    pause: bool = False,
    lakitu: bool = False,
    landmark: bool = False,
    castle: bool = False,
) -> VisibleSm64MenuScene:
    return VisibleSm64MenuScene(
        scene=scene,
        mario_visible=mario,
        gameplay_hud_visible=hud,
        text_overlay_visible=text,
        pause_word_visible=pause,
        lakitu_camera_visible=lakitu,
        actual_bob_omb_landmark_visible=landmark,
        castle_or_intro_pipe_visible=castle,
        visible_evidence=f"visible {scene}",
    )


class FakeClient:
    def __init__(self, replies: Sequence[BaseModel]) -> None:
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


class KeyframeDevice:
    def __init__(self) -> None:
        self.t_game_ms = 0
        self.high = False
        self.writes: list[Action] = []

    def read(self) -> Observation:
        return _observation(50, self.t_game_ms, high=self.high)

    def write(self, action: Action) -> None:
        self.writes.append(action)
        self.t_game_ms += action.chunk_len * 1_000 // 30
        self.high = action.chunk_len >= 30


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


def test_sm64_menu_pilot_refreshes_a_high_resolution_decision_frame() -> None:
    client = FakeClient(
        [
            _menu_scene("bob_omb_mission_select"),
            _menu_scene(
                "playable_bob_omb_battlefield",
                mario=True,
                hud=True,
                landmark=True,
            ),
            *(
                VisibleBobOmbScene(
                    mario_visible=True,
                    gameplay_hud_visible=True,
                    recognizable_battlefield_view=True,
                    bob_omb_landmark_visible=True,
                    castle_or_intro_pipe_visible=False,
                    in_bob_omb_battlefield=True,
                    visible_evidence="Mario, HUD, and battlefield are visible",
                )
                for _ in range(3)
            ),
        ]
    )
    pilot = build_sm64_menu_pilot(client)
    device = KeyframeDevice()

    result = pilot.run(device, max_simulated_ms=4_000, max_decisions=3)

    assert result.declared_done
    assert device.writes == [
        Action(stick=(0.0, 0.0), buttons=0, chunk_len=30),
        Action(stick=(0.0, 0.0), buttons=0x8000, chunk_len=3),
        Action(stick=(0.0, 0.0), buttons=0, chunk_len=27),
        Action(stick=(0.0, 0.0), buttons=0, chunk_len=30),
    ]
    sent = client.calls[0][0][0]
    assert isinstance(sent, np.ndarray)
    assert sent.shape == (360, 640, 3)


def test_sm64_menu_pilot_advances_black_pixels_without_calling_the_model() -> None:
    client = FakeClient([])
    decision = build_sm64_menu_pilot(client).decide(_observation(0, 0))

    assert client.calls == []
    assert decision.command.target == "wait for a visibly different menu scene"
    assert decision.actions == (
        Action(stick=(0.0, 0.0), buttons=0, chunk_len=30),
    )


def test_sm64_menu_pilot_canonicalizes_visible_title_and_pause_edges() -> None:
    client = FakeClient(
        [_menu_scene("title_screen"), _menu_scene("pause_overlay", pause=True)]
    )
    pilot = build_sm64_menu_pilot(client)

    title = pilot.decide(_observation(50, 0))
    pause = pilot.decide(_observation(51, 1_000))

    expected = (
        Action(stick=(0.0, 0.0), buttons=0x1000, chunk_len=1),
        Action(stick=(0.0, 0.0), buttons=0, chunk_len=1),
    )
    assert title.actions == expected
    assert pause.actions == (
        Action(stick=(0.0, 0.0), buttons=0x1000, chunk_len=3),
        Action(stick=(0.0, 0.0), buttons=0, chunk_len=27),
    )


def test_sm64_menu_pilot_uses_the_observed_bounded_lobby_route() -> None:
    client = FakeClient([_menu_scene("castle_lobby")])
    pilot = build_sm64_menu_pilot(client)

    commands = [pilot.decide(_observation(50, 0)).command]
    commands.extend(pilot.decide(_observation(50, 0)).command for _ in range(9))

    assert len(client.calls) == 1
    assert [(item.stick, item.hold_ms, item.press) for item in commands] == [
        ((0.0, 0.0), 3_000, ()),
        ((0.0, 1.0), 1_000, ()),
        ((0.0, 1.0), 4_000, ()),
        ((1.0, 0.0), 2_000, ()),
        ((-1.0, 0.0), 2_000, ()),
        ((0.0, 1.0), 4_000, ()),
        ((0.0, 1.0), 3_000, ()),
        ((0.0, 0.0), 3_000, ()),
        ((0.0, 1.0), 2_000, ()),
        ((0.0, 0.0), 2_000, ()),
    ]


def test_sm64_menu_pilot_waits_for_instruction_and_camera_trigger() -> None:
    client = FakeClient(
        [
            _menu_scene("castle_pipe_cinematic", mario=True, hud=True, castle=True),
            _menu_scene("unknown", mario=True, hud=True),
            _menu_scene("castle_path_ready", mario=True, hud=True, castle=True),
            _menu_scene(
                "dialog_letter_or_save_menu",
                mario=True,
                hud=True,
                text=True,
                castle=True,
            ),
            _menu_scene("castle_path_ready", mario=True, hud=True, castle=True),
            _menu_scene("unknown", mario=True, hud=True),
            _command(hold_ms=1_500),
        ]
    )
    pilot = build_sm64_menu_pilot(client)

    before_instruction = [
        pilot.decide(_observation(50 + index, index * 1_000)).command
        for index in range(4)
    ]
    route = [
        pilot.decide(_observation(60 + index, (index + 4) * 1_000)).command
        for index in range(6)
    ]
    fallback = pilot.decide(_observation(70, 10_000)).command

    assert [(item.stick, item.hold_ms) for item in before_instruction] == [
        ((0.0, 0.0), 5_000),
        ((0.0, 0.0), 1_000),
        ((0.0, 0.0), 1_000),
        ((0.0, 0.0), 1_000),
    ]
    assert route[-1].target == "step onto the gray bridge camera trigger"
    assert fallback.stick == (0.0, 0.0)
    assert fallback.hold_ms == 1_000


def test_sm64_menu_pilot_runs_verified_post_camera_door_route() -> None:
    client = FakeClient(
        [
            _menu_scene("castle_pipe_cinematic", mario=True, hud=True, castle=True),
            _menu_scene(
                "dialog_letter_or_save_menu",
                mario=True,
                hud=True,
                text=True,
                lakitu=True,
                castle=True,
            ),
            _menu_scene("castle_doors_close", mario=True, hud=True, castle=True),
        ]
    )
    pilot = build_sm64_menu_pilot(client)

    cinematic = pilot.decide(_observation(50, 0)).command
    dialog = pilot.decide(_observation(51, 1_000)).command
    route = [pilot.decide(_observation(52, 2_000)).command]
    route.extend(pilot.decide(_observation(53, 3_000)).command for _ in range(3))

    assert cinematic.stick == (0.0, 0.0)
    assert dialog.press == ("A",)
    assert len(client.calls) == 3
    assert [(item.stick, item.hold_ms) for item in route] == [
        ((0.0, 1.0), 4_000),
        ((-1.0, 0.0), 333),
        ((0.0, 1.0), 1_500),
        ((0.0, 0.0), 2_000),
    ]


def test_sm64_menu_pilot_runs_calibrated_route_after_grounds_instruction() -> None:
    client = FakeClient(
        [
            _menu_scene("castle_pipe_cinematic", mario=True, hud=True, castle=True),
            _menu_scene(
                "dialog_letter_or_save_menu",
                mario=True,
                hud=True,
                text=True,
                castle=True,
            ),
            _menu_scene("castle_path_ready", mario=True, hud=True, castle=True),
        ]
    )
    pilot = build_sm64_menu_pilot(client)

    pilot.decide(_observation(50, 0))
    instruction = pilot.decide(_observation(51, 5_000)).command
    route = [pilot.decide(_observation(52, 6_000)).command]
    route.extend(pilot.decide(_observation(53, 7_000)).command for _ in range(5))

    assert instruction.press == ("A",)
    assert len(client.calls) == 3
    assert [(item.stick, item.hold_ms) for item in route] == [
        ((0.0, 1.0), 2_000),
        ((-0.35, 1.0), 667),
        ((0.35, 1.0), 1_000),
        ((0.0, 1.0), 2_000),
        ((1.0, 1.0), 1_500),
        ((0.0, 1.0), 3_000),
    ]


def test_sm64_menu_pilot_needs_a_seen_course_transition_before_stopping() -> None:
    playable = _menu_scene(
        "playable_bob_omb_battlefield", mario=True, hud=True, landmark=True
    )
    client = FakeClient([playable, _menu_scene("bob_omb_mission_select"), playable])
    pilot = build_sm64_menu_pilot(client)

    premature = pilot.decide(_observation(50, 0)).command
    mission = pilot.decide(_observation(51, 1_000)).command
    terminal = pilot.decide(_observation(52, 2_000)).command

    assert not premature.declared_done
    assert mission.press == ("A",)
    assert terminal.declared_done


def test_sm64_menu_scene_refuses_an_ungrounded_playable_terminal() -> None:
    with pytest.raises(ValueError, match="needs Mario, HUD"):
        _menu_scene("playable_bob_omb_battlefield")


def test_sm64_menu_pilot_rejects_an_unverified_terminal_request() -> None:
    client = FakeClient(
        [
            _menu_scene("bob_omb_mission_select"),
            _menu_scene(
                "playable_bob_omb_battlefield",
                mario=True,
                hud=True,
                landmark=True,
            ),
            VisibleBobOmbScene(
                mario_visible=False,
                gameplay_hud_visible=False,
                recognizable_battlefield_view=False,
                bob_omb_landmark_visible=False,
                castle_or_intro_pipe_visible=True,
                in_bob_omb_battlefield=False,
                visible_evidence="opening castle flyover",
            ),
            _menu_scene("unknown"),
            _menu_scene(
                "playable_bob_omb_battlefield",
                mario=True,
                hud=True,
                landmark=True,
            ),
            *(
                VisibleBobOmbScene(
                    mario_visible=True,
                    gameplay_hud_visible=True,
                    recognizable_battlefield_view=True,
                    bob_omb_landmark_visible=True,
                    castle_or_intro_pipe_visible=False,
                    in_bob_omb_battlefield=True,
                    visible_evidence="Mario, HUD, and battlefield are visible",
                )
                for _ in range(3)
            ),
        ]
    )
    pilot = build_sm64_menu_pilot(client)
    device = KeyframeDevice()

    result = pilot.run(device, max_simulated_ms=6_000, max_decisions=5)

    assert result.declared_done
    assert result.decisions == 4
    assert result.simulated_ms == 5_000
    assert device.writes == [
        Action(stick=(0.0, 0.0), buttons=0, chunk_len=30),
        Action(stick=(0.0, 0.0), buttons=0x8000, chunk_len=3),
        Action(stick=(0.0, 0.0), buttons=0, chunk_len=27),
        Action(stick=(0.0, 0.0), buttons=0, chunk_len=30),
        Action(stick=(0.0, 0.0), buttons=0, chunk_len=30),
        Action(stick=(0.0, 0.0), buttons=0, chunk_len=30),
    ]
    assert client.calls[2][2] is VisibleBobOmbScene
    assert client.calls[3][2] is VisibleSm64MenuScene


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
    menu_client = FakeClient([_menu_scene("unknown")])
    menu = build_sm64_menu_pilot(menu_client)
    menu.decide(_observation(50, 0))
    menu_prompt = menu.prompt
    assert "Bob-omb Battlefield" in menu_prompt
    assert "white glove" in menu_prompt
    assert "upper-left MARIO A" in menu_prompt
    assert "already starts visibly overlapping" in menu_prompt
    assert "Do not move the cursor first" in menu_prompt
    assert "never repeat a direction" in menu_prompt
    assert "opening cinematic" in menu_prompt
    assert "yellow turtle on a white cloud" in menu_prompt
    assert "Good afternoon. The Lakitu Bros." in menu_prompt
    assert "advance every visible page" in menu_prompt
    assert "large green pipe on the castle grounds" in menu_prompt
    assert "cross outdoor lawn to distant entrance" in menu_prompt
    assert "hold_ms 5000" in menu_prompt
    assert "close it with exactly one neutral-stick START press" in menu_prompt
    assert "Never press START on two consecutive decisions" in menu_prompt
    assert "Never use that lawn macro" in menu_prompt
    assert "central red-carpet staircase" in menu_prompt
    assert "one A jump" in menu_prompt
    assert "forward A jump into it" in menu_prompt
    assert "BIG BOB-OMB ON THE SUMMIT" in menu_prompt
    assert "Lakitu tutorial text" in menu_prompt
    assert "SAVE & CONTINUE" in menu_prompt
    assert "stone bridge below Peach" in menu_prompt
    assert "wooden double doors" in menu_prompt
    assert "first unnumbered door" in menu_prompt
    assert "course title card" in menu_prompt
    assert "black Bob-ombs" in menu_prompt
    assert "large gray mountain" in menu_prompt
    assert "no castle or green intro pipe" in menu_prompt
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
