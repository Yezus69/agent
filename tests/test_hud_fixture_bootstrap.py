from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
import pytest

from autodidact.contracts import Action, Observation
from autodidact.culture.fixture_tools.sm64_bootstrap import (
    BootMacroSpec,
    LoadedSm64BootManifest,
    RouteSegmentSpec,
    Sm64BootstrapError,
    Sm64FixtureBootstrap,
    VisibleBobOmbTerminal,
    VisibleSm64FixtureScene,
    WaypointVerdict,
    _RunBudget,
    load_sm64_boot_manifest,
)
from autodidact.culture.hud_fixture import (
    GenerationLimits,
    HudAnchor,
    HudFixtureError,
    PlayableBobOmbScene,
    _capture_anchor,
    _clear_blocking_gameplay_text,
    _reach_playable_bob,
    _scene_is_playable_bob,
)
from autodidact.culture.pilot import PilotRunResult, PilotRunStatus
from autodidact.culture.transport import CultureOutputError


def _observation(value: int) -> Observation:
    low_rows, low_columns = np.indices((90, 160), dtype=np.uint16)
    high_rows, high_columns = np.indices((360, 640), dtype=np.uint16)

    def pixels(rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
        return np.stack(
            (
                (columns + value) % 256,
                (rows * 2 + value) % 256,
                (rows + columns + value) % 256,
            ),
            axis=-1,
        ).astype(np.uint8)

    return Observation(
        frame_u8=pixels(low_rows, low_columns),
        frame_hi_u8=pixels(high_rows, high_columns),
        audio_i16=None,
        t_game_ms=value * 34,
    )


class CheckpointDevice:
    def __init__(self, events: list[tuple[Any, ...]]) -> None:
        self.events = events
        self.value = 10
        self.slots: dict[str, int] = {}
        self.writes: list[Action] = []

    def read(self) -> Observation:
        self.events.append(("read", self.value))
        return _observation(self.value)

    def write(self, action: Action) -> None:
        self.events.append(
            ("write", action.stick, action.buttons, action.chunk_len)
        )
        self.writes.append(action)
        self.value += action.chunk_len

    def save_state(self) -> str:
        slot = f"slot-{len(self.slots)}"
        self.slots[slot] = self.value
        self.events.append(("save", slot, self.value))
        return slot

    def reset(self, _tier: object, slot: str | None = None) -> Observation:
        assert slot is not None
        self.value = self.slots[slot] + 1
        self.events.append(("reset", slot, self.value))
        return _observation(self.value)


class RouteClient:
    def __init__(
        self,
        events: list[tuple[Any, ...]],
        verdicts: list[bool | tuple[bool, bool]],
        *,
        nav_hold_ms: int = 5_000,
        nav_press: tuple[str, ...] = ("A",),
        blocking_text: list[bool] | None = None,
        scenes: list[str] | None = None,
    ) -> None:
        self.events = events
        self.verdicts = deque(verdicts)
        self.nav_hold_ms = nav_hold_ms
        self.nav_press = nav_press
        self.nav_calls = 0
        self.blocking_text = deque(() if blocking_text is None else blocking_text)
        self.scenes = deque(() if scenes is None else scenes)

    def complete_model(
        self,
        images: object,
        prompt: str,
        response_model: type[Any],
        *,
        max_tokens: int,
    ) -> Any:
        assert max_tokens > 0
        assert len(images) == 1  # type: ignore[arg-type]
        if response_model is WaypointVerdict:
            is_blocking_check = (
                "visible waypoint is: A large dialog, tutorial, sign" in prompt
            )
            blocking = (
                self.blocking_text.popleft() if self.blocking_text else False
            )
            verdict = blocking if is_blocking_check else self.verdicts.popleft()
            matched, safe = verdict if isinstance(verdict, tuple) else (verdict, verdict)
            self.events.append(("verdict", matched, safe, prompt))
            return WaypointVerdict(
                at_waypoint=matched,
                safe_to_continue=safe,
                blocking_text_visible=blocking,
                visible_evidence="visible waypoint" if matched else "wrong view",
            )
        if response_model is VisibleSm64FixtureScene:
            scene = self.scenes.popleft() if self.scenes else "unknown"
            self.events.append(("scene", scene))
            return VisibleSm64FixtureScene(
                scene=scene,
                mario_visible=True,
                gameplay_hud_visible=True,
                text_overlay_visible=False,
                pause_word_visible=False,
                lakitu_camera_visible=False,
                actual_bob_omb_landmark_visible=False,
                castle_or_intro_pipe_visible=False,
                course_one_text_visible=scene == "bob_omb_mission_select",
                bob_omb_painting_visible=False,
                painting_room_interior_visible=False,
                visible_evidence=f"visible {scene} scene",
            )
        self.nav_calls += 1
        self.events.append(("nav", prompt))
        return response_model.model_validate(
            {
                "stick": (0.5, 1.0),
                "hold_ms": self.nav_hold_ms,
                "press": self.nav_press,
                "hold": (),
                "target": "visible opening",
                "declared_done": False,
            }
        )


def _segment(
    name: str,
    *,
    stick: tuple[float, float] = (0.0, 1.0),
    hold_ms: int = 1_000,
) -> RouteSegmentSpec:
    return RouteSegmentSpec(
        id=name,
        stick=stick,
        hold_ms=hold_ms,
        press=(),
        target=f"execute {name}",
        expected_after=f"visible destination for {name}",
        fallback_buttons=(),
    )


def _bootstrap(
    client: RouteClient,
    route: tuple[RouteSegmentSpec, ...],
    *,
    segment_attempts: int = 2,
    fallback_max_decisions: int = 2,
) -> Sm64FixtureBootstrap:
    loaded = load_sm64_boot_manifest()
    routes = dict(loaded.manifest.routes)
    routes["grounds_pre_camera"] = route
    manifest = loaded.manifest.model_copy(
        update={
            "routes": routes,
            "segment_attempts": segment_attempts,
            "fallback_max_decisions": fallback_max_decisions,
        }
    )
    return Sm64FixtureBootstrap(
        client,
        LoadedSm64BootManifest(manifest=manifest, sha256=loaded.sha256),
    )


def test_packaged_boot_manifest_is_versioned_closed_and_digest_bound() -> None:
    first = load_sm64_boot_manifest()
    second = load_sm64_boot_manifest()

    assert first == second
    assert len(first.sha256) == 64
    assert first.manifest.schema_version == 1
    assert first.manifest.game_revision == "sm64-port-native-wp04"
    assert set(first.manifest.routes) == {
        "grounds_pre_camera",
        "grounds_post_camera",
        "lobby_to_painting",
        "painting_to_mission",
    }
    assert len(
        {
            segment.id
            for route in first.manifest.routes.values()
            for segment in route
        }
    ) == sum(len(route) for route in first.manifest.routes.values())


def test_route_segment_rejects_a_contradictory_overlay_policy() -> None:
    with pytest.raises(ValueError, match="allow_blocking_text requires"):
        RouteSegmentSpec(
            id="contradictory_overlay",
            stick=(0.0, 0.0),
            hold_ms=1_000,
            press=(),
            target="wait for overlay",
            expected_after="an exact tutorial overlay is visible",
            allow_blocking_text=True,
        )


def test_manifest_preserves_exact_early_transitions_and_scopes_dialog_clears() -> None:
    manifest = load_sm64_boot_manifest().manifest
    segments = {
        segment.id: segment
        for route in manifest.routes.values()
        for segment in route
    }

    assert segments["bridge_camera_trigger"].allow_blocking_text
    assert not segments["bridge_camera_trigger"].require_safe_to_continue
    assert "large world-space Lakitu" in segments[
        "bridge_camera_trigger"
    ].expected_after
    assert segments["wait_bridge_camera"].allow_preexisting
    assert {
        segment_id
        for segment_id, segment in segments.items()
        if segment.clear_blocking_text
    } == {
        "settle_castle_lobby",
        "settle_lobby_camera",
        "leave_exterior_doors",
        "cross_lobby_left",
    }
    assert all(
        segment.fallback_guard is not None
        for segment in segments.values()
        if segment.clear_blocking_text
    )
    assert not segments["clear_brick_lip"].allow_preexisting
    assert "feet are visibly settled" in (
        segments["settle_painting_platform"].expected_after
    )
    assert "must not be airborne" in (
        segments["settle_painting_platform"].expected_after
    )
    assert "close to the painting wall" in segments["reach_painting"].expected_after
    assert not segments["reach_painting"].allow_preexisting
    assert segments["reach_painting"].require_safe_to_continue
    assert segments["reach_painting"].stick == (0.0, 1.0)
    assert segments["reach_painting"].press == ("A",)
    assert segments["reach_painting"].fallback_guard is not None
    assert "directly beneath" in segments["align_painting_wall"].expected_after
    assert segments["align_painting_wall"].stick == (1.0, 1.0)
    assert not segments["enter_painting"].allow_preexisting
    assert segments["enter_painting"].stick == (0.0, 0.0)
    assert segments["enter_painting"].press == ("A",)
    assert "warp ripple" in segments["enter_painting"].expected_after
    assert segments["enter_painting"].fallback_guard is not None
    assert segments["enter_painting"].required_scene == "bob_omb_mission_select"
    assert segments["settle_mission_screen"].required_scene == (
        "bob_omb_mission_select"
    )
    assert len(segments["enter_painting"].retry_actions) == 7
    assert len(
        {
            (candidate.stick, candidate.hold_ms, candidate.press)
            for candidate in (
                segments["enter_painting"],
                *segments["enter_painting"].retry_actions,
            )
        }
    ) == 8
    painting_route_ids = [
        segment.id for segment in manifest.routes["painting_to_mission"]
    ]
    assert painting_route_ids.index("settle_mission_screen") == (
        painting_route_ids.index("enter_painting") + 1
    )


def test_mission_scene_requires_literal_course_one_evidence() -> None:
    payload = {
        "scene": "bob_omb_mission_select",
        "mario_visible": False,
        "gameplay_hud_visible": False,
        "text_overlay_visible": False,
        "pause_word_visible": False,
        "lakitu_camera_visible": False,
        "actual_bob_omb_landmark_visible": False,
        "castle_or_intro_pipe_visible": False,
        "course_one_text_visible": False,
        "bob_omb_painting_visible": False,
        "painting_room_interior_visible": False,
        "visible_evidence": "castle arrival tutorial",
    }

    with pytest.raises(ValueError, match="literal COURSE 1"):
        VisibleSm64FixtureScene.model_validate(payload)
    payload["course_one_text_visible"] = True
    payload["visible_evidence"] = "literal COURSE 1 and mission title"
    assert VisibleSm64FixtureScene.model_validate(payload).scene == (
        "bob_omb_mission_select"
    )

    payload.update(
        {
            "scene": "bob_omb_painting_room",
            "course_one_text_visible": False,
            "visible_evidence": "exterior castle alcove",
        }
    )
    with pytest.raises(ValueError, match="black Bob-omb painting"):
        VisibleSm64FixtureScene.model_validate(payload)
    payload["bob_omb_painting_visible"] = True
    payload["painting_room_interior_visible"] = True
    payload["visible_evidence"] = "black Bob-omb painting and checkered platform"
    assert VisibleSm64FixtureScene.model_validate(payload).scene == (
        "bob_omb_painting_room"
    )


def test_required_scene_quorum_rejects_a_generic_waypoint_false_positive() -> None:
    events: list[tuple[Any, ...]] = []
    client = RouteClient(events, [True, True])
    bootstrap = _bootstrap(client, (_segment("strict_scene"),))

    assert not bootstrap._waypoint_matches(
        _observation(10),
        "the literal white Course 1 mission screen is visible",
        require_safe=False,
        required_scene="bob_omb_mission_select",
    )
    assert "required scene 'bob_omb_mission_select'" in (
        bootstrap._last_waypoint_evidence
    )


def test_terminal_verifiers_fail_closed_with_nontruncated_output_budget() -> None:
    class InvalidClient:
        def __init__(self) -> None:
            self.token_limits: list[int] = []

        def complete_model(
            self,
            _images: object,
            _prompt: str,
            _response_model: type[Any],
            *,
            max_tokens: int,
        ) -> Any:
            self.token_limits.append(max_tokens)
            raise CultureOutputError(
                attempts=3,
                validation_errors=("truncated JSON",),
                metrics=(),
            )

    client = InvalidClient()
    bootstrap = Sm64FixtureBootstrap(client)  # type: ignore[arg-type]
    observation = _observation(10)

    assert not bootstrap._terminal_is_playable(observation)
    assert not _scene_is_playable_bob(client, observation)  # type: ignore[arg-type]
    assert client.token_limits
    assert set(client.token_limits) == {256}


def test_pixel_verified_gameplay_text_is_dismissed_with_bounded_a_presses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[Any, ...]] = []
    device = CheckpointDevice(events)
    visible = iter((True, False))
    monkeypatch.setattr(
        "autodidact.culture.hud_fixture._blocking_gameplay_text_visible",
        lambda _client, _observation: next(visible),
    )

    observation, cleared = _clear_blocking_gameplay_text(
        object(),  # type: ignore[arg-type]
        device,  # type: ignore[arg-type]
        device.read(),
    )

    assert cleared
    assert observation.t_game_ms > 0
    assert [action.buttons for action in device.writes] == [0x8000, 0]
    assert len(device.writes) == 2


def test_invalid_gameplay_text_verdict_aborts_without_pressing_a() -> None:
    class InvalidClient:
        def complete_model(
            self,
            _images: object,
            _prompt: str,
            _response_model: type[Any],
            *,
            max_tokens: int,
        ) -> Any:
            assert max_tokens == 192
            raise CultureOutputError(
                attempts=3,
                validation_errors=("invalid blocking-text JSON",),
                metrics=(),
            )

    events: list[tuple[Any, ...]] = []
    device = CheckpointDevice(events)
    with pytest.raises(HudFixtureError, match="valid pixel quorum"):
        _clear_blocking_gameplay_text(
            InvalidClient(),  # type: ignore[arg-type]
            device,  # type: ignore[arg-type]
            device.read(),
        )

    assert device.writes == []


@pytest.mark.parametrize(
    "model",
    [PlayableBobOmbScene, VisibleBobOmbTerminal],
)
def test_playable_bob_terminal_requires_grounded_visible_evidence(
    model: type[PlayableBobOmbScene] | type[VisibleBobOmbTerminal],
) -> None:
    payload = {
        "mario_visible": False,
        "gameplay_hud_visible": True,
        "recognizable_battlefield_view": True,
        "bob_omb_landmark_visible": True,
        "text_overlay_visible": False,
        "castle_or_intro_pipe_visible": False,
        "in_bob_omb_battlefield": True,
        "visible_evidence": "ambiguous course-like view without Mario",
    }

    with pytest.raises(ValueError, match="requires Mario, HUD"):
        model.model_validate(payload)
    payload["mario_visible"] = True
    assert model.model_validate(payload).in_bob_omb_battlefield


def test_route_verifies_one_waypoint_before_executing_the_next_segment() -> None:
    events: list[tuple[Any, ...]] = []
    client = RouteClient(events, [True, True, True, True])
    device = CheckpointDevice(events)
    bootstrap = _bootstrap(
        client,
        (
            _segment("first", hold_ms=1_000),
            _segment("second", stick=(1.0, 0.0), hold_ms=500),
        ),
    )
    budget = _RunBudget(30_000, 10)

    bootstrap._run_route(
        device,
        device.read(),
        "grounds_pre_camera",
        budget,
    )

    write_positions = [
        index for index, event in enumerate(events) if event[0] == "write"
    ]
    assert len(write_positions) == 2
    between = events[write_positions[0] + 1 : write_positions[1]]
    assert [event[1] for event in between if event[0] == "verdict"] == [True, True]
    assert not [event for event in events if event[0] == "reset"]
    assert client.nav_calls == 0


def test_route_restores_and_retries_a_failed_script_segment() -> None:
    events: list[tuple[Any, ...]] = []
    client = RouteClient(events, [False, False, True, True])
    device = CheckpointDevice(events)
    bootstrap = _bootstrap(client, (_segment("retry_me"),))

    bootstrap._run_route(
        device,
        device.read(),
        "grounds_pre_camera",
        _RunBudget(30_000, 10),
    )

    route_writes = [event for event in events if event[0] == "write"]
    source_resets = [
        event for event in events if event[:2] == ("reset", "slot-0")
    ]
    assert len(route_writes) == 2
    assert len(source_resets) == 1
    assert client.nav_calls == 0


def test_route_tries_declared_retry_actions_from_the_verified_source() -> None:
    events: list[tuple[Any, ...]] = []
    client = RouteClient(events, [False, False, True, True])
    device = CheckpointDevice(events)
    segment = _segment("alternate_vector").model_copy(
        update={
            "retry_actions": (
                BootMacroSpec(
                    stick=(-1.0, 0.0),
                    hold_ms=500,
                    press=(),
                    target="try the alternate visible direction",
                ),
            ),
        }
    )
    bootstrap = _bootstrap(client, (segment,), segment_attempts=3)

    bootstrap._run_route(
        device,
        device.read(),
        "grounds_pre_camera",
        _RunBudget(30_000, 10),
    )

    route_writes = [event for event in events if event[0] == "write"]
    assert [event[1] for event in route_writes] == [
        (0.0, 1.0),
        (-1.0, 0.0),
    ]
    assert [event[1] for event in events if event[0] == "reset"] == ["slot-0"]
    assert client.nav_calls == 0


def test_route_retry_requires_positive_required_scene_quorum() -> None:
    events: list[tuple[Any, ...]] = []
    client = RouteClient(
        events,
        [True, True, True, True],
        scenes=[
            "castle_lobby",
            "castle_lobby",
            "bob_omb_mission_select",
            "bob_omb_mission_select",
        ],
    )
    device = CheckpointDevice(events)
    segment = _segment("strict_scene_retry").model_copy(
        update={
            "required_scene": "bob_omb_mission_select",
            "retry_actions": (
                BootMacroSpec(
                    stick=(-1.0, 0.0),
                    hold_ms=500,
                    press=(),
                    target="retry toward the visible mission screen",
                ),
            ),
        }
    )
    bootstrap = _bootstrap(client, (segment,), segment_attempts=3)

    bootstrap._run_route(
        device,
        device.read(),
        "grounds_pre_camera",
        _RunBudget(30_000, 10),
    )

    route_writes = [event for event in events if event[0] == "write"]
    assert [event[1] for event in route_writes] == [
        (0.0, 1.0),
        (-1.0, 0.0),
    ]
    assert [event[1:3] for event in events if event[0] == "verdict"] == [
        (True, True),
        (True, True),
        (True, True),
        (True, True),
    ]
    assert [event[1] for event in events if event[0] == "scene"] == [
        "castle_lobby",
        "castle_lobby",
        "bob_omb_mission_select",
        "bob_omb_mission_select",
    ]
    assert [event[1] for event in events if event[0] == "reset"] == ["slot-0"]
    assert client.nav_calls == 0


def test_route_segment_rejects_duplicate_physical_retry_actions() -> None:
    duplicate = BootMacroSpec(
        stick=(0.0, 1.0),
        hold_ms=1_000,
        press=(),
        target="same physical action with different prose",
    )
    payload = _segment("duplicate_retry").model_dump()
    payload["retry_actions"] = (duplicate.model_dump(),)
    with pytest.raises(ValueError, match="physically unique"):
        RouteSegmentSpec.model_validate(payload)


def test_route_segment_rejects_button_permutation_retry_duplicates() -> None:
    primary = RouteSegmentSpec(
        id="button_permutation",
        stick=(0.0, 0.0),
        hold_ms=1_000,
        press=("A", "B"),
        target="press two buttons",
        expected_after="an exact visible destination",
        retry_actions=(),
    )
    payload = primary.model_dump()
    payload["retry_actions"] = (
        BootMacroSpec(
            stick=(0.0, 0.0),
            hold_ms=1_000,
            press=("B", "A"),
            target="same simultaneous buttons in reverse order",
        ).model_dump(),
    )

    with pytest.raises(ValueError, match="physically unique"):
        RouteSegmentSpec.model_validate(payload)


def test_route_clears_blocking_text_then_replays_the_same_segment() -> None:
    events: list[tuple[Any, ...]] = []
    client = RouteClient(
        events,
        [False, False, True, True, True, True],
        blocking_text=[True, True],
    )
    device = CheckpointDevice(events)
    bootstrap = _bootstrap(
        client,
        (
            _segment("dialog_candidate").model_copy(
                update={"clear_blocking_text": True}
            ),
        ),
        segment_attempts=1,
    )

    bootstrap._run_route(
        device,
        device.read(),
        "grounds_pre_camera",
        _RunBudget(30_000, 10),
    )

    assert client.nav_calls == 0
    assert any(action.buttons != 0 for action in device.writes)
    assert not [event for event in events if event[0] == "reset"]
    route_actions = [
        action for action in device.writes if action.stick == (0.0, 1.0)
    ]
    assert len(route_actions) == 2


def test_intentional_overlay_waypoint_is_accepted_without_dismissal() -> None:
    events: list[tuple[Any, ...]] = []
    client = RouteClient(
        events,
        [(True, False), (True, False)],
        blocking_text=[True, True],
    )
    device = CheckpointDevice(events)
    segment = _segment("expected_dialog", stick=(0.0, 0.0)).model_copy(
        update={
            "require_safe_to_continue": False,
            "allow_blocking_text": True,
        }
    )
    bootstrap = _bootstrap(client, (segment,), segment_attempts=1)

    bootstrap._run_route(
        device,
        device.read(),
        "grounds_pre_camera",
        _RunBudget(30_000, 10),
    )

    assert len(device.writes) == 1
    assert device.writes[0].buttons == 0
    assert client.nav_calls == 0
    assert not [event for event in events if event[0] == "reset"]


def test_intentional_overlay_waypoint_can_succeed_at_fallback_entry() -> None:
    events: list[tuple[Any, ...]] = []
    client = RouteClient(
        events,
        [
            False,
            False,
            (True, False),
            (True, False),
            (True, False),
            (True, False),
        ],
        blocking_text=[False, False, True, True, True, True],
    )
    device = CheckpointDevice(events)
    segment = _segment("late_expected_dialog", stick=(0.0, 0.0)).model_copy(
        update={
            "require_safe_to_continue": False,
            "allow_blocking_text": True,
            "fallback_guard": "the exact bridge corridor remains visible",
        }
    )
    bootstrap = _bootstrap(client, (segment,), segment_attempts=1)

    bootstrap._run_route(
        device,
        device.read(),
        "grounds_pre_camera",
        _RunBudget(30_000, 10),
    )

    assert client.nav_calls == 0
    assert len(device.writes) == 1
    assert [event[1] for event in events if event[0] == "reset"] == ["slot-0"]


def test_unsafe_cleared_dialog_retains_the_verified_source_checkpoint() -> None:
    events: list[tuple[Any, ...]] = []
    client = RouteClient(
        events,
        [False] * 8,
        blocking_text=[True, True],
        nav_hold_ms=500,
        nav_press=(),
    )
    device = CheckpointDevice(events)
    segment = _segment("wrong_door_dialog").model_copy(
        update={"clear_blocking_text": True}
    )
    bootstrap = _bootstrap(
        client,
        (segment,),
        segment_attempts=1,
        fallback_max_decisions=1,
    )

    with pytest.raises(Sm64BootstrapError, match="wrong_door_dialog"):
        bootstrap._run_route(
            device,
            device.read(),
            "grounds_pre_camera",
            _RunBudget(30_000, 10),
        )

    resets = [event for event in events if event[0] == "reset"]
    assert resets[-1][1] == "slot-0"
    first_source_restore = next(
        index
        for index, event in enumerate(events)
        if event[:2] == ("reset", "slot-0")
    )
    assert [
        event for event in events[:first_source_restore] if event[0] == "save"
    ] == [("save", "slot-0", 10)]


def test_repeated_dialog_is_bounded_and_restores_verified_source() -> None:
    events: list[tuple[Any, ...]] = []
    client = RouteClient(
        events,
        ([False, False, True, True] * 3) + ([False, False] * 3),
        blocking_text=([True, True, False, False, False, False] * 3)
        + [True, True],
        nav_hold_ms=500,
        nav_press=(),
    )
    device = CheckpointDevice(events)
    segment = _segment("repeating_dialog").model_copy(
        update={"clear_blocking_text": True}
    )
    bootstrap = _bootstrap(
        client,
        (segment,),
        segment_attempts=1,
        fallback_max_decisions=1,
    )

    with pytest.raises(Sm64BootstrapError, match="repeating_dialog"):
        bootstrap._run_route(
            device,
            device.read(),
            "grounds_pre_camera",
            _RunBudget(30_000, 20),
        )

    resets = [event for event in events if event[0] == "reset"]
    assert resets[-1][1] == "slot-0"
    scripted = [
        action for action in device.writes if action.stick == (0.0, 1.0)
    ]
    assert len(scripted) == 4
    assert client.nav_calls == 1


def test_route_falls_back_to_bounded_single_frame_vlm_navigation() -> None:
    events: list[tuple[Any, ...]] = []
    # Two failed scripted attempts, a failed check at fallback start, then a
    # successful independently verified VLM step.
    client = RouteClient(
        events,
        [False, False, False, False, False, False, True, True],
        nav_hold_ms=5_000,
        nav_press=("A",),
    )
    device = CheckpointDevice(events)
    bootstrap = _bootstrap(client, (_segment("needs_nav"),))

    bootstrap._run_route(
        device,
        device.read(),
        "grounds_pre_camera",
        _RunBudget(30_000, 10),
    )

    assert client.nav_calls == 1
    fallback_action = device.writes[-1]
    assert fallback_action.chunk_len == 15  # proposed 5 s was capped to 500 ms
    assert fallback_action.buttons == 0  # A was not allowed for this waypoint


def test_unsafe_vlm_step_is_rolled_back_before_the_next_proposal() -> None:
    events: list[tuple[Any, ...]] = []
    client = RouteClient(
        events,
        [
            False,
            False,
            False,
            False,
            False,
            False,
            (False, True),
            (False, True),
            (False, False),
            (False, False),
            True,
            True,
        ],
        nav_hold_ms=500,
        nav_press=(),
    )
    device = CheckpointDevice(events)
    bootstrap = _bootstrap(
        client,
        (_segment("guarded_nav"),),
        fallback_max_decisions=3,
    )

    bootstrap._run_route(
        device,
        device.read(),
        "grounds_pre_camera",
        _RunBudget(30_000, 10),
    )

    assert client.nav_calls == 3
    write_positions = [
        index for index, event in enumerate(events) if event[0] == "write"
    ]
    second_nav, third_nav = write_positions[-2:]
    assert any(
        event[:2] == ("reset", "slot-2")
        for event in events[second_nav + 1 : third_nav]
    )


def test_failed_vlm_fallback_restores_the_last_verified_checkpoint() -> None:
    events: list[tuple[Any, ...]] = []
    client = RouteClient(
        events,
        [False] * 8,
        nav_hold_ms=500,
        nav_press=(),
    )
    device = CheckpointDevice(events)
    bootstrap = _bootstrap(
        client,
        (_segment("never_visible"),),
        fallback_max_decisions=1,
    )

    with pytest.raises(Sm64BootstrapError, match="never_visible"):
        bootstrap._run_route(
            device,
            device.read(),
            "grounds_pre_camera",
            _RunBudget(30_000, 10),
        )

    assert events[-2][0] == "reset"
    assert events[-2][1] == "slot-0"


def test_capture_checks_every_branch_and_uses_no_blind_one_second_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[Any, ...]] = []
    device = CheckpointDevice(events)
    device.slots["anchor"] = device.value
    scene_checks: list[int] = []
    hud_checks: list[int] = []

    def scene_ok(_client: object, observation: Observation) -> bool:
        scene_checks.append(observation.t_game_ms)
        return True

    def hud_ok(
        _client: object,
        observation: Observation,
        _expected: object,
        *,
        samples: int,
        required: int,
    ) -> bool:
        assert samples >= required
        hud_checks.append(observation.t_game_ms)
        return True

    monkeypatch.setattr(
        "autodidact.culture.hud_fixture._scene_is_playable_bob", scene_ok
    )
    monkeypatch.setattr("autodidact.culture.hud_fixture._hud_matches", hud_ok)
    captures = _capture_anchor(
        object(),  # type: ignore[arg-type]
        device,  # type: ignore[arg-type]
        HudAnchor("fresh_bob", 0, 0, "anchor", 2),
        seen_pixel_digests=set(),
    )

    assert len(captures) == 2
    assert len(scene_checks) == len(hud_checks) == 2
    assert len({capture.pixels.tobytes() for capture in captures}) == 2
    assert all(action.chunk_len < 30 for action in device.writes)


def test_capture_restores_anchor_and_retries_a_bad_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[Any, ...]] = []
    device = CheckpointDevice(events)
    device.slots["anchor"] = device.value
    scene_results = iter((False, True))

    monkeypatch.setattr(
        "autodidact.culture.hud_fixture._scene_is_playable_bob",
        lambda _client, _observation: next(scene_results),
    )
    monkeypatch.setattr(
        "autodidact.culture.hud_fixture._hud_matches",
        lambda *_args, **_kwargs: True,
    )
    monkeypatch.setattr(
        "autodidact.culture.hud_fixture.vlm_ground_nav_to_waypoint",
        lambda *_args, **_kwargs: pytest.fail("retry should succeed before fallback"),
    )

    captures = _capture_anchor(
        object(),  # type: ignore[arg-type]
        device,  # type: ignore[arg-type]
        HudAnchor("fresh_bob", 0, 0, "anchor", 1),
        seen_pixel_digests=set(),
    )

    assert len(captures) == 1
    assert [action.chunk_len for action in device.writes] == [1, 2]
    anchor_resets = [event for event in events if event[:2] == ("reset", "anchor")]
    assert len(anchor_resets) == 2


def test_reach_playable_saves_only_after_temporal_and_restore_verification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[Any, ...]] = []
    device = CheckpointDevice(events)
    verification_events: list[str] = []

    class SuccessfulBootstrap:
        def __init__(self, _client: object) -> None:
            pass

        def run(self, _device: object, **_limits: int) -> PilotRunResult:
            return PilotRunResult(
                status=PilotRunStatus.MODEL_DECLARED_DONE,
                decisions=3,
                simulated_ms=3_000,
                last_target="playable",
            )

    def scene_ok(_client: object, _observation: Observation) -> bool:
        verification_events.append("scene")
        return True

    def hud_ok(*_args: object, **_kwargs: object) -> bool:
        verification_events.append("hud")
        return True

    monkeypatch.setattr(
        "autodidact.culture.hud_fixture.Sm64FixtureBootstrap",
        SuccessfulBootstrap,
    )
    monkeypatch.setattr(
        "autodidact.culture.hud_fixture._scene_is_playable_bob", scene_ok
    )
    monkeypatch.setattr("autodidact.culture.hud_fixture._hud_matches", hud_ok)
    monkeypatch.setattr(
        "autodidact.culture.hud_fixture._clear_blocking_gameplay_text",
        lambda _client, _device, observation: (observation, False),
    )

    _result, slot = _reach_playable_bob(
        object(),  # type: ignore[arg-type]
        device,  # type: ignore[arg-type]
        expected_stars=0,
        limits=GenerationLimits(),
    )

    assert slot in device.slots
    assert verification_events == ["scene", "hud"] * 3
    writes_before_first_save = []
    for event in events:
        if event[0] == "save":
            break
        if event[0] == "write":
            writes_before_first_save.append(event)
    assert writes_before_first_save[-1][-1] == 30
