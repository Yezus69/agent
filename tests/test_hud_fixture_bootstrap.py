from __future__ import annotations

from collections import Counter, deque
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pydantic import ValidationError
import pytest
import yaml

from autodidact.contracts import Action, EpisodeMeta, Observation
from autodidact.culture import hud_fixture, scene_anchor
from autodidact.culture.config import CultureModelSpec
from autodidact.culture.hud_fixture import (
    BABBLE_PAIRS,
    COURSE_ENTRY_CASES,
    DEFAULT_MAX_WALL_SECONDS,
    DEFAULT_MENU_MAX_DECISIONS,
    DEFAULT_MENU_MAX_SIMULATED_MS,
    FILE_SELECT_CASES,
    FIXTURE_CASES,
    FIXTURE_SCHEMA_VERSION,
    FIXTURE_SOURCE,
    OCR_IDENTITY,
    FileSelectGateEvidence,
    GenerationLimits,
    HudAuditEvidence,
    HudAuditSample,
    HudFixtureError,
    HudFixtureManifest,
    HudReadings,
    InCourseGateEvidence,
    _CapturedFrame,
    _Deadline,
    _DeadlineCultureClient,
    _capture_babble_pairs,
    _capture_course_entry,
    _publish_fixture,
    load_hud_fixture,
)
from autodidact.culture.scene_anchor import (
    ANCHOR_SCHEMA_VERSION,
    AnchorGateEvidence,
    AnchorRuntimeLineage,
    EarnedAnchorOrigin,
    PowerOnAnchorOrigin,
    SceneAnchorCandidateRejected,
    SceneAnchorError,
    load_scene_anchor,
    mint_scene_anchor,
    restore_scene_anchor,
)
from autodidact.culture.hud_ocr import Sm64HudOcr
from autodidact.culture.scene_gate import InCourseScene, verify_in_course_scene
from autodidact.culture.transport import CultureOutputError


def _pixels(value: int) -> np.ndarray:
    rows, columns = np.indices((360, 640), dtype=np.uint16)
    return np.stack(
        (
            (columns + value * 7) % 256,
            (rows * 3 + value * 11) % 256,
            (rows + columns * 2 + value * 13) % 256,
        ),
        axis=-1,
    ).astype(np.uint8)


def _observation(value: int = 1) -> Observation:
    high = _pixels(value)
    return Observation(
        frame_u8=np.ascontiguousarray(high[::4, ::4]),
        frame_hi_u8=high,
        audio_i16=None,
        t_game_ms=value * 34,
    )


def _readings(stars: int, coins: int | None) -> HudReadings:
    return HudReadings(star_count=stars, coin_count=coins)


def _audit(expected: HudReadings) -> HudAuditEvidence:
    fields = (
        ("star_count",) if expected.coin_count is None else ("star_count", "coin_count")
    )
    samples = tuple(
        HudAuditSample(
            valid=True,
            readings=expected,
            evidence=("counter glyphs are visible",),
            uncertain=(),
        )
        for _ in range(3)
    )
    return HudAuditEvidence(
        authority="test-model@pinned:sample-quorum-2-of-3",
        requested_fields=fields,
        required=2,
        samples=samples,
        consensus=expected,
    )


def _file_select_vote() -> hud_fixture.FileSelectScene:
    return hud_fixture.FileSelectScene(
        select_file_text_visible=True,
        file_panels_visible=True,
        fresh_file_visible=True,
        interactive_cursor_visible=True,
        gameplay_hud_visible=False,
        file_select=True,
        visible_evidence="fresh SELECT FILE panel and cursor",
    )


def _visual_gate(context: str) -> FileSelectGateEvidence | InCourseGateEvidence:
    if context == "file_select":
        return FileSelectGateEvidence(
            kind="fresh_file_select",
            accepted=True,
            samples_planned=3,
            samples_run=2,
            required=2,
            invalid_samples=0,
            votes=(_file_select_vote(), _file_select_vote()),
        )
    votes = (_scene_vote(True), _scene_vote(True), _scene_vote(False))
    return InCourseGateEvidence(
        kind="in_course",
        accepted=True,
        samples=3,
        required=2,
        invalid_samples=0,
        votes=votes,
    )


def _capture(
    frame_id: str,
    value: int,
    context: str,
    expected: HudReadings,
    *,
    episode_key: str,
    frame_index: int,
    segment_id: str | None = None,
    segment_order: str | None = None,
) -> _CapturedFrame:
    return _CapturedFrame(
        frame_id=frame_id,
        pixels=_pixels(value),
        context=context,  # type: ignore[arg-type]
        expected=expected,
        ocr=None if context == "file_select" else expected,
        auditor=_audit(expected),
        visual_gate=_visual_gate(context),
        episode_key=episode_key,
        frame_index=frame_index,
        t_game_ms=value * 34,
        segment_id=segment_id,
        segment_order=segment_order,  # type: ignore[arg-type]
    )


def _captures() -> list[_CapturedFrame]:
    captures: list[_CapturedFrame] = []
    value = 1
    for index in range(FILE_SELECT_CASES):
        captures.append(
            _capture(
                f"file-select-{index:02d}",
                value,
                "file_select",
                _readings(0, None),
                episode_key="file-select",
                frame_index=index,
            )
        )
        value += 1
    for index in range(COURSE_ENTRY_CASES):
        captures.append(
            _capture(
                f"course-entry-{index:02d}",
                value,
                "course_entry",
                _readings(0, 0),
                episode_key="course-entry",
                frame_index=index,
            )
        )
        value += 1
    for index in range(BABBLE_PAIRS):
        segment_id = f"babble-{index:02d}"
        before = _readings(10 + index, index * 2)
        after = _readings(11 + index, index * 2 + 1)
        captures.append(
            _capture(
                f"{segment_id}-before",
                value,
                "babble",
                before,
                episode_key=segment_id,
                frame_index=0,
                segment_id=segment_id,
                segment_order="before",
            )
        )
        value += 1
        captures.append(
            _capture(
                f"{segment_id}-after",
                value,
                "babble",
                after,
                episode_key=segment_id,
                frame_index=1,
                segment_id=segment_id,
                segment_order="after",
            )
        )
        value += 1
    return captures


def _published_fixture(root: Path) -> Path:
    root.mkdir()
    _publish_fixture(
        root,
        _captures(),
        b"{}\n",
        run_id="test-run",
        speed_x=1.0,
        anchor_id=f"anchor_{'a' * 64}",
    )
    return root / "manifest.json"


def _rewrite_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def _replace_frame_readings(
    payload: dict[str, Any],
    frame_id: str,
    *,
    stars: int,
    coins: int,
) -> None:
    frame = next(item for item in payload["frames"] if item["frame_id"] == frame_id)
    readings = {"star_count": stars, "coin_count": coins}
    frame["expected"] = readings
    frame["ocr"] = readings
    frame["auditor"]["consensus"] = readings
    for sample in frame["auditor"]["samples"]:
        sample["readings"] = readings


def test_manifest_is_exactly_twenty_frames_with_required_distribution_and_pairs(
    tmp_path: Path,
) -> None:
    loaded = load_hud_fixture(_published_fixture(tmp_path / "fixture"))
    manifest = loaded.manifest

    assert manifest.schema_version == FIXTURE_SCHEMA_VERSION
    assert manifest.source == FIXTURE_SOURCE
    assert len(manifest.frames) == FIXTURE_CASES == 20
    assert Counter(frame.context for frame in manifest.frames) == {
        "file_select": 4,
        "course_entry": 4,
        "babble": 12,
    }
    assert all(
        frame.episode_meta.save_slot_origin is None
        for frame in manifest.frames
        if frame.context == "file_select"
    )
    assert all(
        frame.episode_meta.save_slot_origin == f"anchor_{'a' * 64}"
        for frame in manifest.frames
        if frame.context != "file_select"
    )
    assert len(manifest.differential_pairs) == BABBLE_PAIRS == 6
    by_id = {frame.frame_id: frame for frame in manifest.frames}
    for pair in manifest.differential_pairs:
        before = by_id[pair.before_frame_id]
        after = by_id[pair.after_frame_id]
        assert before.segment_id == after.segment_id == pair.segment_id
        assert before.episode_meta.episode_id == after.episode_meta.episode_id
        assert before.segment_order == "before"
        assert after.segment_order == "after"
        assert after.expected.star_count >= before.expected.star_count  # type: ignore[operator]
        assert after.expected.coin_count >= before.expected.coin_count  # type: ignore[operator]


def test_manifest_rejects_wrong_frame_count_and_context_distribution(
    tmp_path: Path,
) -> None:
    valid = load_hud_fixture(_published_fixture(tmp_path / "fixture")).manifest
    payload = valid.model_dump(mode="python")

    with pytest.raises(ValidationError, match="exactly 20 frames"):
        HudFixtureManifest.model_validate({**payload, "frames": payload["frames"][:-1]})

    replacement = dict(payload["frames"][0])
    replacement["context"] = "course_entry"
    replacement["expected"] = {"star_count": 0, "coin_count": 0}
    replacement["ocr"] = {"star_count": 0, "coin_count": 0}
    replacement["auditor"] = _audit(_readings(0, 0)).model_dump(mode="python")
    replacement["visual_gate"] = _visual_gate("course_entry").model_dump(mode="python")
    replacement["episode_meta"] = {
        **replacement["episode_meta"],
        "save_slot_origin": f"anchor_{'a' * 64}",
    }
    frames = (replacement, *payload["frames"][1:])
    with pytest.raises(ValidationError, match="distribution is not 4/4/12"):
        HudFixtureManifest.model_validate({**payload, "frames": frames})


def test_manifest_rejects_cross_segment_and_decreasing_pairs(tmp_path: Path) -> None:
    valid = load_hud_fixture(_published_fixture(tmp_path / "fixture")).manifest
    payload = valid.model_dump(mode="python")

    cross_segment = list(payload["differential_pairs"])
    cross_segment[0] = {
        **cross_segment[0],
        "after_frame_id": "babble-01-after",
    }
    with pytest.raises(ValidationError, match="share one ordered segment"):
        HudFixtureManifest.model_validate(
            {**payload, "differential_pairs": tuple(cross_segment)}
        )

    decreasing = valid.model_dump(mode="python")
    _replace_frame_readings(
        decreasing,
        "babble-00-after",
        stars=9,
        coins=1,
    )
    with pytest.raises(ValidationError, match="star_count decreased"):
        HudFixtureManifest.model_validate(decreasing)


def test_manifest_rejects_unaccounted_visual_gate_votes(tmp_path: Path) -> None:
    valid = load_hud_fixture(_published_fixture(tmp_path / "fixture")).manifest
    payload = valid.model_dump(mode="python")
    first_gate = payload["frames"][0]["visual_gate"]
    first_gate["votes"] = ()

    with pytest.raises(ValidationError, match="account for every run sample"):
        HudFixtureManifest.model_validate(payload)


def test_manifest_rejects_state_digest_as_gameplay_save_origin(
    tmp_path: Path,
) -> None:
    valid = load_hud_fixture(_published_fixture(tmp_path / "fixture")).manifest
    payload = valid.model_dump(mode="python")
    gameplay = next(
        frame for frame in payload["frames"] if frame["context"] != "file_select"
    )
    gameplay["episode_meta"]["save_slot_origin"] = "a" * 64

    with pytest.raises(ValidationError, match="anchor_id"):
        HudFixtureManifest.model_validate(payload)


def test_recorded_in_course_gates_cannot_weaken_the_two_of_three_quorum() -> None:
    vote = _scene_vote(True)

    with pytest.raises(ValidationError, match="2-of-3 quorum"):
        InCourseGateEvidence(
            kind="in_course",
            accepted=True,
            samples=1,
            required=1,
            invalid_samples=0,
            votes=(vote,),
        )
    with pytest.raises(ValidationError, match="2-of-3 quorum"):
        AnchorGateEvidence(
            accepted=True,
            samples=1,
            required=1,
            invalid_samples=0,
            votes=(vote,),
        )


def test_loader_rejects_capture_config_byte_tamper(tmp_path: Path) -> None:
    manifest_path = _published_fixture(tmp_path / "fixture")
    (manifest_path.parent / "capture-config.json").write_bytes(b'{"changed":true}\n')

    with pytest.raises(HudFixtureError, match="capture-config digest"):
        load_hud_fixture(manifest_path)


def test_loader_rejects_image_byte_tamper(tmp_path: Path) -> None:
    manifest_path = _published_fixture(tmp_path / "fixture")
    loaded = load_hud_fixture(manifest_path)
    loaded.image_paths["file-select-00"].write_bytes(b"not a png")

    with pytest.raises(HudFixtureError, match="image digest"):
        load_hud_fixture(manifest_path)


def test_loader_rechecks_pixels_after_matching_digest(tmp_path: Path) -> None:
    manifest_path = _published_fixture(tmp_path / "fixture")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    frame = payload["frames"][0]
    image_path = manifest_path.parent / frame["image"]
    Image.fromarray(np.zeros((360, 640, 3), dtype=np.uint8)).save(image_path)
    frame["image_sha256"] = hashlib.sha256(image_path.read_bytes()).hexdigest()
    _rewrite_manifest(manifest_path, payload)

    with pytest.raises(HudFixtureError, match="degenerate"):
        load_hud_fixture(manifest_path)


def test_generation_limits_cap_wall_time_and_retry_counts() -> None:
    limits = GenerationLimits()
    acceptance_path = Path(__file__).parents[1] / "configs" / "acceptance.yaml"
    acceptance = yaml.safe_load(acceptance_path.read_text(encoding="utf-8"))

    assert limits.max_wall_seconds == DEFAULT_MAX_WALL_SECONDS == 600
    assert (
        DEFAULT_MAX_WALL_SECONDS
        == acceptance["culture"]["hud_fixture_max_wall_seconds"]
    )
    assert limits.menu_max_simulated_ms == DEFAULT_MENU_MAX_SIMULATED_MS == 180_000
    assert (
        limits.menu_max_simulated_ms
        == acceptance["culture"]["menu_pilot_max_sim_seconds"] * 1_000
    )
    assert limits.menu_max_decisions == DEFAULT_MENU_MAX_DECISIONS == 360
    assert limits.frame_attempts == 3
    assert limits.pair_attempts == 3
    with pytest.raises(ValueError, match="10-minute DoD"):
        GenerationLimits(max_wall_seconds=601)
    with pytest.raises(ValueError, match="positive integer"):
        GenerationLimits(pair_attempts=0)
    with pytest.raises(ValueError, match="bounded default"):
        GenerationLimits(frame_attempts=4)
    with pytest.raises(ValueError, match="bounded default"):
        GenerationLimits(pair_attempts=4)


def test_babble_pair_failure_stops_after_configured_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0

    def restore(*_args: object, **_kwargs: object) -> Observation:
        nonlocal attempts
        attempts += 1
        return _observation(attempts)

    def reject(*_args: object, **_kwargs: object) -> object:
        raise HudFixtureError("no trustworthy HUD reading")

    monkeypatch.setattr(hud_fixture, "_restore_anchor_observation", restore)
    monkeypatch.setattr(hud_fixture, "_gameplay_evidence", reject)
    limits = GenerationLimits(pair_attempts=2)
    deadline = _Deadline(started=0.0, seconds=600, clock=lambda: 0.0)

    with pytest.raises(HudFixtureError, match="failed after bounded attempts"):
        _capture_babble_pairs(
            object(),  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            limits,
            deadline,
            set(),
            seed=76,
        )

    assert attempts == limits.pair_attempts


def test_anchor_capture_offsets_and_pixel_identities_are_globally_disjoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    restored_ticks: list[int] = []

    def restore(*_args: object, ticks: int, **_kwargs: object) -> Observation:
        restored_ticks.append(ticks)
        return _observation(ticks)

    def evidence(
        _client: object,
        _ocr: object,
        observation: Observation,
        **_kwargs: object,
    ) -> tuple[np.ndarray, HudReadings, HudAuditEvidence, InCourseGateEvidence]:
        assert observation.frame_hi_u8 is not None
        readings = _readings(0, 0)
        return (
            observation.frame_hi_u8,
            readings,
            _audit(readings),
            _visual_gate("course_entry"),  # type: ignore[return-value]
        )

    class Device:
        def __init__(self) -> None:
            self.next_frame = 100

        def write(self, _action: Action) -> None:
            return None

        def read(self) -> Observation:
            observation = _observation(self.next_frame)
            self.next_frame += 1
            return observation

    monkeypatch.setattr(hud_fixture, "_restore_anchor_observation", restore)
    monkeypatch.setattr(hud_fixture, "_gameplay_evidence", evidence)
    limits = GenerationLimits()
    deadline = _Deadline(started=0.0, seconds=600, clock=lambda: 0.0)
    used_pixel_digests: set[str] = set()
    device = Device()

    course_frames = _capture_course_entry(
        object(),  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
        device,  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
        limits,
        deadline,
        used_pixel_digests,
    )
    babble_frames = _capture_babble_pairs(
        object(),  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
        device,  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
        limits,
        deadline,
        used_pixel_digests,
        seed=76,
    )

    assert restored_ticks[:COURSE_ENTRY_CASES] == [1, 4, 7, 10]
    assert restored_ticks[COURSE_ENTRY_CASES:] == [13, 16, 19, 22, 25, 28]
    assert len(course_frames) == COURSE_ENTRY_CASES
    assert all(frame.expected == _readings(0, 0) for frame in course_frames)
    assert all(frame.ocr == _readings(0, 0) for frame in course_frames)
    assert all(frame.auditor.consensus == _readings(0, 0) for frame in course_frames)
    assert len(babble_frames) == BABBLE_PAIRS * 2
    assert len(used_pixel_digests) == COURSE_ENTRY_CASES + BABBLE_PAIRS * 2


def test_fixture_ocr_identity_is_bound_to_the_canonical_reader() -> None:
    assert Sm64HudOcr.identity == OCR_IDENTITY


def test_generator_contains_no_gameplay_navigation_or_route_machinery() -> None:
    module_source = inspect.getsource(hud_fixture)
    babble_source = inspect.getsource(hud_fixture._capture_babble_pairs)

    for forbidden in (
        "Sm64FixtureBootstrap",
        "_LOBBY_ROUTE",
        "_PAINTING_ROUTE",
        "_CAMERA_ROUTE",
        "RouteSegmentSpec",
        "WaypointVerdict",
        "SeedPlayer",
        "fixture_tools",
    ):
        assert forbidden not in module_source
    assert "MenuPilot" not in babble_source
    assert "complete_action" not in babble_source
    assert "_babble_actions" in babble_source


def _scene_vote(in_course: bool) -> InCourseScene:
    return InCourseScene(
        mario_visible=in_course,
        gameplay_hud_visible=in_course,
        playable_course_world_visible=in_course,
        course_landmark_visible=in_course,
        blocking_overlay_visible=False,
        castle_or_menu_visible=not in_course,
        in_course=in_course,
        visible_evidence="Mario and a level landmark" if in_course else "menu visible",
    )


class _SceneClient:
    def __init__(self, votes: list[InCourseScene | Exception]) -> None:
        self._votes = deque(votes)
        self.max_tokens: list[int] = []

    def complete_model(
        self,
        images: tuple[np.ndarray, ...],
        prompt: str,
        response_model: type[Any],
        *,
        max_tokens: int,
    ) -> Any:
        assert len(images) == 1
        assert "current Super Mario 64 framebuffer" in prompt
        assert response_model is InCourseScene
        self.max_tokens.append(max_tokens)
        result = self._votes.popleft()
        if isinstance(result, Exception):
            raise result
        return result


def _invalid_output() -> CultureOutputError:
    return CultureOutputError(
        attempts=3,
        validation_errors=("malformed JSON",),
        metrics=(),
    )


def test_scene_gate_accepts_only_a_grounded_two_of_three_quorum() -> None:
    client = _SceneClient([_scene_vote(True), _invalid_output(), _scene_vote(True)])

    result = verify_in_course_scene(client, _observation())  # type: ignore[arg-type]

    assert result.accepted
    assert result.invalid_samples == 1
    assert len(result.votes) == 2
    assert client.max_tokens == [256, 256, 256]


def test_scene_gate_counts_invalid_output_as_no_and_fails_closed() -> None:
    client = _SceneClient([_scene_vote(True), _invalid_output(), _scene_vote(False)])

    result = verify_in_course_scene(client, _observation())  # type: ignore[arg-type]

    assert not result.accepted
    assert result.invalid_samples == 1
    assert sum(vote.in_course for vote in result.votes) == 1


def test_positive_scene_verdict_requires_all_visible_evidence() -> None:
    with pytest.raises(ValidationError, match="requires Mario"):
        InCourseScene(
            mario_visible=False,
            gameplay_hud_visible=True,
            playable_course_world_visible=True,
            course_landmark_visible=True,
            blocking_overlay_visible=False,
            castle_or_menu_visible=False,
            in_course=True,
            visible_evidence="Mario is not actually visible",
        )


def _model_spec() -> CultureModelSpec:
    return CultureModelSpec(
        backend="llama_cpp_server",
        model_id="test/model",
        revision="deadbeef",
        model_file="model.gguf",
        projector_file="mmproj.gguf",
        local_files_only=True,
        base_url="http://127.0.0.1:8080",
        request_timeout_seconds=10.0,
        max_attempts=1,
    )


def test_fixture_wrapper_passes_its_remaining_wall_budget_to_transport() -> None:
    class BudgetAwareClient:
        def __init__(self) -> None:
            self.spec = _model_spec()
            self.budgets: list[float] = []

        def complete_model_with_budget(
            self,
            _images: object,
            _prompt: str,
            _response_model: object,
            *,
            time_budget_seconds: float,
            max_tokens: int | None,
        ) -> InCourseScene:
            assert max_tokens == 64
            self.budgets.append(time_budget_seconds)
            return _scene_vote(True)

    client = BudgetAwareClient()
    wrapped = _DeadlineCultureClient(
        client,  # type: ignore[arg-type]
        _Deadline(started=0.0, seconds=600, clock=lambda: 100.0),
    )

    result = wrapped.complete_model((), "judge", InCourseScene, max_tokens=64)

    assert result.in_course
    assert client.budgets == [500.0]


class _AnchorClient(_SceneClient):
    def __init__(self) -> None:
        super().__init__([_scene_vote(True) for _ in range(9)])
        self.spec = _model_spec()


class _AnchorDevice:
    def __init__(self) -> None:
        self.value = 1
        self.actions: list[Action] = []
        self.restored: list[Path] = []
        self.saved: list[Path] = []
        self.saved_values: dict[str, int] = {}

    def read(self) -> Observation:
        self.value += 1
        return _observation(self.value)

    def write(self, action: Action) -> None:
        self.actions.append(action)
        self.value += action.chunk_len

    def save_anchor(self, destination: str | Path) -> str:
        path = Path(destination)
        path.write_bytes(b"opaque native state")
        self.saved.append(path)
        self.saved_values[path.name] = self.value
        return "anchor:save"

    def restore_anchor(self, source: str | Path) -> str:
        path = Path(source)
        assert path.is_file()
        self.restored.append(path)
        self.value = self.saved_values[path.name]
        return "anchor:restore"


def _anchor_episode(
    *,
    source: str = "actor",
    save_slot_origin: str | None = None,
    adapter: str = "sm64",
) -> EpisodeMeta:
    return EpisodeMeta.model_validate(
        {
            "episode_id": "ep-runtime-1",
            "source": source,
            "config_hash": "sha256:runtime-config",
            "adapter": adapter,
            "speed_x": 4.0,
            "save_slot_origin": save_slot_origin,
        }
    )


def _power_on_lineage(
    *,
    observed_t_game_ms: int = 68,
    source: str = "actor",
) -> AnchorRuntimeLineage:
    return AnchorRuntimeLineage(
        run_id="run-session-c",
        lineage_id="lineage-session-c",
        place_node="place-bob-omb-entry",
        episode_meta=_anchor_episode(source=source),
        origin=PowerOnAnchorOrigin(),
        observed_t_game_ms=observed_t_game_ms,
    )


def _parent_origin() -> EarnedAnchorOrigin:
    return EarnedAnchorOrigin(
        anchor_id=f"anchor_{'a' * 64}",
        manifest_sha256="b" * 64,
        state_sha256="c" * 64,
    )


def test_anchor_mint_load_restore_and_tamper_detection(tmp_path: Path) -> None:
    client = _AnchorClient()
    device = _AnchorDevice()
    destination = tmp_path / "anchor"

    manifest_path = mint_scene_anchor(
        client,  # type: ignore[arg-type]
        device,
        destination,
        lineage=_power_on_lineage(),
    )
    loaded = load_scene_anchor(manifest_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert loaded.manifest.schema_version == ANCHOR_SCHEMA_VERSION == 2
    assert loaded.manifest.anchor_id.startswith("anchor_")
    assert len(loaded.manifest.anchor_id) == len("anchor_") + 64
    assert loaded.manifest.lineage == _power_on_lineage()
    assert loaded.manifest.context == "in_course"
    assert "known_readings" not in payload
    assert len(loaded.manifest.gates) == 3
    assert all(gate.accepted for gate in loaded.manifest.gates)
    assert loaded.state_path.read_bytes() == b"opaque native state"
    assert loaded.scene_image_path.is_file()
    assert (
        loaded.manifest_sha256 == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    )
    assert len(device.saved) == 1
    assert len(device.restored) == 1
    assert device.restored[0].name == "state.bin"

    slot, restored = restore_scene_anchor(device, manifest_path)
    assert slot == "anchor:restore"
    assert restored.manifest == loaded.manifest
    assert device.restored[-1] == loaded.state_path

    loaded.state_path.write_bytes(b"tampered state")
    with pytest.raises(SceneAnchorError, match="state digest"):
        load_scene_anchor(manifest_path)
    loaded.state_path.write_bytes(b"opaque native state")
    loaded.scene_image_path.write_bytes(b"tampered scene")
    with pytest.raises(SceneAnchorError, match="scene image digest"):
        load_scene_anchor(manifest_path)


def test_anchor_mint_rejects_failed_scene_gate_without_publishing(
    tmp_path: Path,
) -> None:
    client = _SceneClient([_scene_vote(False) for _ in range(3)])
    client.spec = _model_spec()  # type: ignore[attr-defined]
    destination = tmp_path / "anchor"

    with pytest.raises(
        SceneAnchorCandidateRejected,
        match="candidate did not pass",
    ):
        mint_scene_anchor(
            client,  # type: ignore[arg-type]
            _AnchorDevice(),
            destination,
            lineage=_power_on_lineage(),
        )

    assert not destination.exists()
    assert not list(tmp_path.glob(".anchor.staging-*"))


def test_anchor_temporal_rejection_restores_trigger_before_returning(
    tmp_path: Path,
) -> None:
    client = _SceneClient(
        [_scene_vote(True) for _ in range(3)]
        + [_scene_vote(False) for _ in range(3)]
    )
    client.spec = _model_spec()  # type: ignore[attr-defined]
    device = _AnchorDevice()
    destination = tmp_path / "anchor"

    with pytest.raises(SceneAnchorCandidateRejected, match="temporal candidate"):
        mint_scene_anchor(
            client,  # type: ignore[arg-type]
            device,
            destination,
            lineage=_power_on_lineage(),
        )

    assert device.value == 2
    assert len(device.saved) == 1
    assert device.restored == device.saved
    assert not destination.exists()


def test_anchor_restore_failure_supersedes_temporal_rejection(
    tmp_path: Path,
) -> None:
    client = _SceneClient(
        [_scene_vote(True) for _ in range(3)]
        + [_scene_vote(False) for _ in range(3)]
    )
    client.spec = _model_spec()  # type: ignore[attr-defined]

    class _RestoreFailure(_AnchorDevice):
        def restore_anchor(self, source: str | Path) -> str:
            del source
            raise RuntimeError("native restore failed")

    with pytest.raises(RuntimeError, match="native restore failed"):
        mint_scene_anchor(
            client,  # type: ignore[arg-type]
            _RestoreFailure(),
            tmp_path / "anchor",
            lineage=_power_on_lineage(),
        )


def test_anchor_mint_has_no_manual_state_or_cli_surface(tmp_path: Path) -> None:
    signature = inspect.signature(mint_scene_anchor)
    assert "source_state" not in signature.parameters
    assert "fresh_course_entry" not in signature.parameters
    assert signature.parameters["lineage"].default is inspect.Parameter.empty
    assert not hasattr(scene_anchor, "main")

    destination = tmp_path / "anchor"
    with pytest.raises(TypeError, match="AnchorRuntimeLineage"):
        mint_scene_anchor(
            _AnchorClient(),  # type: ignore[arg-type]
            _AnchorDevice(),
            destination,
            lineage={},  # type: ignore[arg-type]
        )
    assert not destination.exists()


@pytest.mark.parametrize("source", ["actor", "director_seed", "hint_biased"])
def test_anchor_runtime_lineage_accepts_only_training_runtime_sources(
    source: str,
) -> None:
    assert _power_on_lineage(source=source).episode_meta.source == source


def test_anchor_runtime_lineage_rejects_eval_episodes() -> None:
    with pytest.raises(ValidationError, match="anchor episodes must come from"):
        AnchorRuntimeLineage(
            run_id="run-session-c",
            lineage_id="lineage-session-c",
            place_node="place-bob-omb-entry",
            episode_meta=_anchor_episode(source="eval"),
            origin=PowerOnAnchorOrigin(),
            observed_t_game_ms=68,
        )


def test_anchor_runtime_lineage_rejects_non_sm64_episode_adapter() -> None:
    with pytest.raises(ValidationError, match="adapter='sm64'"):
        AnchorRuntimeLineage(
            run_id="run-session-c",
            lineage_id="lineage-session-c",
            place_node="place-bob-omb-entry",
            episode_meta=_anchor_episode(adapter="generic-pad"),
            origin=PowerOnAnchorOrigin(),
            observed_t_game_ms=68,
        )


def test_anchor_runtime_lineage_fails_closed_on_save_origin_mismatch() -> None:
    with pytest.raises(ValidationError, match="cannot claim a save-slot origin"):
        AnchorRuntimeLineage(
            run_id="run-session-c",
            lineage_id="lineage-session-c",
            place_node="place-bob-omb-entry",
            episode_meta=_anchor_episode(
                save_slot_origin=f"anchor_{'d' * 64}",
            ),
            origin=PowerOnAnchorOrigin(),
            observed_t_game_ms=68,
        )

    parent = _parent_origin()
    with pytest.raises(ValidationError, match="must match EpisodeMeta"):
        AnchorRuntimeLineage(
            run_id="run-session-c",
            lineage_id="lineage-session-c",
            place_node="place-mountain-base",
            episode_meta=_anchor_episode(
                source="director_seed",
                save_slot_origin=f"anchor_{'d' * 64}",
            ),
            origin=parent,
            observed_t_game_ms=68,
        )

    lineage = AnchorRuntimeLineage(
        run_id="run-session-c",
        lineage_id="lineage-session-c",
        place_node="place-mountain-base",
        episode_meta=_anchor_episode(
            source="director_seed",
            save_slot_origin=parent.anchor_id,
        ),
        origin=parent,
        observed_t_game_ms=68,
    )
    assert lineage.origin == parent


def test_parent_earned_anchor_lineage_round_trips(tmp_path: Path) -> None:
    parent = _parent_origin()
    lineage = AnchorRuntimeLineage(
        run_id="run-session-c",
        lineage_id="lineage-session-c",
        place_node="place-mountain-base",
        episode_meta=_anchor_episode(
            source="hint_biased",
            save_slot_origin=parent.anchor_id,
        ),
        origin=parent,
        observed_t_game_ms=68,
    )
    manifest_path = mint_scene_anchor(
        _AnchorClient(),  # type: ignore[arg-type]
        _AnchorDevice(),
        tmp_path / "anchor",
        lineage=lineage,
    )

    loaded = load_scene_anchor(manifest_path)
    assert loaded.manifest.lineage == lineage
    assert loaded.manifest.lineage.origin == parent


def test_anchor_mint_rejects_stale_runtime_observation_without_publishing(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "anchor"
    device = _AnchorDevice()

    with pytest.raises(SceneAnchorError, match="observed time"):
        mint_scene_anchor(
            _AnchorClient(),  # type: ignore[arg-type]
            device,
            destination,
            lineage=_power_on_lineage(observed_t_game_ms=67),
        )

    assert not destination.exists()
    assert not device.saved
    assert not device.restored
    assert not list(tmp_path.glob(".anchor.staging-*"))


def test_anchor_manifest_identity_binds_runtime_lineage(tmp_path: Path) -> None:
    manifest_path = mint_scene_anchor(
        _AnchorClient(),  # type: ignore[arg-type]
        _AnchorDevice(),
        tmp_path / "anchor",
        lineage=_power_on_lineage(),
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["lineage"]["run_id"] = "forged-run"
    _rewrite_manifest(manifest_path, payload)

    with pytest.raises(SceneAnchorError, match="anchor_id"):
        load_scene_anchor(manifest_path)


def test_anchor_manifest_rejects_legacy_unbound_schema(tmp_path: Path) -> None:
    manifest_path = mint_scene_anchor(
        _AnchorClient(),  # type: ignore[arg-type]
        _AnchorDevice(),
        tmp_path / "anchor",
        lineage=_power_on_lineage(),
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["schema_version"] = 1
    _rewrite_manifest(manifest_path, payload)

    with pytest.raises(SceneAnchorError, match="schema_version"):
        load_scene_anchor(manifest_path)
