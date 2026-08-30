from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

from autodidact.contracts import (
    Action,
    EpisodeMeta,
    GoalContext,
    GoalPredicate,
    GoalSpec,
    GoalVerification,
    Observation,
    PlaceNode,
    Verdict,
    VerdictEvidence,
)
from autodidact.culture.config import CultureModelSpec
from autodidact.culture.scene_anchor import (
    AnchorRuntimeLineage,
    PowerOnAnchorOrigin,
    load_scene_anchor,
    mint_scene_anchor,
)
from autodidact.culture.scene_gate import InCourseScene
from autodidact.memory import Ledger
from autodidact.selfplay import (
    FrontierArchive,
    ReachabilityLineage,
    ReverseCurriculum,
    ReverseCurriculumError,
    TierAAnchorReference,
    TierACaptureIntent,
)
from autodidact.selfplay._ledger_receipts import LedgerReceiptError


def _meta(episode_id: str, *, origin: str | None = None) -> EpisodeMeta:
    return EpisodeMeta(
        episode_id=episode_id,
        source="actor",
        config_hash="config-fixture",
        adapter="sm64",
        speed_x=4.0,
        save_slot_origin=origin,
    )


def _place(node_id: str) -> PlaceNode:
    embedding = np.full(384, 1.0 / np.sqrt(384), dtype=np.float32)
    return PlaceNode(
        node_id=node_id,
        embedding=embedding,
        thumb_ref=f"thumb:{node_id}",
        name=f"Place {node_id}",
        visits=1,
    )


def _goal(root) -> GoalSpec:
    return GoalSpec(
        goal_id="goal_s3",
        text="Reach the visible objective",
        predicate=GoalPredicate(checker_id="sm64/reach@v1", params={}),
        difficulty_est=0.5,
        proposer="director",
        context=GoalContext(
            place_node=root.place_node.node_id,
            save_slot=root.anchor_ref,
        ),
        verify=GoalVerification(
            clip_pre_s=1.0,
            clip_post_s=1.0,
            vlm_spotcheck_p=0.1,
        ),
    )


def _verdict(
    goal: GoalSpec,
    episode_id: str,
    *,
    goal_id: str | None = None,
    t_ms: int = 12_000,
) -> Verdict:
    return Verdict(
        goal_id=goal.goal_id if goal_id is None else goal_id,
        episode_id=episode_id,
        result="achieved",
        confidence=0.95,
        source="checker",
        evidence=(VerdictEvidence(t_ms=t_ms, note="visible outcome"),),
        flips=0,
    )


class _Device:
    def __init__(self, refs: list[str], *, before_return=None) -> None:
        self.refs = refs
        self.before_return = before_return
        self.calls = 0
        self.generation = 0
        self.restores: list[tuple[str, str]] = []

    def save_state(self) -> str:
        self.calls += 1
        if self.before_return is not None:
            self.before_return()
        return self.refs.pop(0)

    def reset(self, tier: str, slot: str) -> None:
        self.restores.append((tier, slot))

    def restore_anchor(self, source: str | Path) -> str:
        self.restores.append(("anchor_manifest", str(source)))
        return "slot:root"


class _AnchorCulture:
    spec = CultureModelSpec(
        backend="llama_cpp_server",
        model_id="test/model",
        revision="revision",
        model_file="model.gguf",
        projector_file="projector.gguf",
        local_files_only=True,
        base_url="http://127.0.0.1:8080",
        request_timeout_seconds=1.0,
        max_attempts=1,
    )

    def complete_model(
        self,
        images: tuple[np.ndarray, ...],
        prompt: str,
        response_model: type[Any],
        *,
        max_tokens: int,
    ) -> InCourseScene:
        assert len(images) == 1
        assert prompt and max_tokens > 0
        assert response_model is InCourseScene
        return InCourseScene(
            mario_visible=True,
            gameplay_hud_visible=True,
            playable_course_world_visible=True,
            course_landmark_visible=True,
            blocking_overlay_visible=False,
            castle_or_menu_visible=False,
            in_course=True,
            visible_evidence="Mario, HUD, and a course landmark are visible",
        )


class _AnchorDevice:
    def __init__(self) -> None:
        self.t_game_ms = 1_000

    def read(self) -> Observation:
        frame = np.zeros((90, 160, 3), dtype=np.uint8)
        frame[0, 0] = 255
        frame_hi = np.zeros((360, 640, 3), dtype=np.uint8)
        frame_hi[0, 0] = 255
        return Observation(
            frame_u8=frame,
            frame_hi_u8=frame_hi,
            audio_i16=None,
            t_game_ms=self.t_game_ms,
        )

    def write(self, action: Action) -> None:
        self.t_game_ms += action.chunk_len * 1_000 // 30

    def save_anchor(self, destination: str | Path) -> str:
        Path(destination).write_bytes(b"opaque device state")
        return "slot:root"

    def restore_anchor(self, state_path: str | Path) -> str:
        assert Path(state_path).is_file()
        return "slot:root"


class _ActiveLineages:
    def __init__(self, archive: FrontierArchive) -> None:
        self.archive = archive
        self.bindings: dict[int, tuple[object, ReachabilityLineage]] = {}

    @contextmanager
    def activate(self, lineage: ReachabilityLineage, device: object):
        active = self.archive.activate_lineage(lineage, device=device)
        self.bind(device, active)
        try:
            yield active
        finally:
            self.unbind(device)
            self.archive.deactivate_lineage(active, device=device)

    def bind(self, device: object, lineage: ReachabilityLineage) -> None:
        self.bindings[id(device)] = (device, lineage)

    def unbind(self, device: object) -> None:
        self.bindings.pop(id(device), None)

    def require_active(self, device: object) -> ReachabilityLineage:
        binding = self.bindings.get(id(device))
        if binding is None or binding[0] is not device:
            raise RuntimeError("device has no active lineage")
        return binding[1]


def _assert_force_mutation_rejected(
    target: object,
    field_name: str,
    forged_value: object,
    operation: Callable[[], object],
) -> None:
    original = getattr(target, field_name)
    object.__setattr__(target, field_name, forged_value)
    try:
        with pytest.raises(ReverseCurriculumError, match="mutated after issuance"):
            operation()
    finally:
        object.__setattr__(target, field_name, original)


def _mint_root(
    archive: FrontierArchive,
    authority: _ActiveLineages,
    tmp_path: Path,
):
    lineage = archive.begin_power_on_episode(_meta("episode_root"), run_id="run_root")
    place = _place("node_root")
    device = _AnchorDevice()
    runtime_lineage = AnchorRuntimeLineage(
        run_id=lineage.run_id,
        lineage_id=lineage.lineage_id,
        place_node=place.node_id,
        episode_meta=lineage.episode_meta,
        origin=PowerOnAnchorOrigin(),
        observed_t_game_ms=1_000,
    )
    with authority.activate(lineage, device):
        manifest_path = mint_scene_anchor(
            _AnchorCulture(),
            device,
            tmp_path / "root",
            lineage=runtime_lineage,
        )
        loaded = load_scene_anchor(manifest_path)
        reference = TierAAnchorReference(
            anchor_id=loaded.manifest.anchor_id,
            manifest_ref=str(manifest_path),
            manifest_sha256=loaded.manifest_sha256,
            state_sha256=loaded.manifest.state_sha256,
            runtime_lineage=loaded.manifest.lineage,
        )
        intent = archive.reserve_tier_a_capture(
            lineage,
            place,
            device=device,
            observed_at_ms=1_000,
            intent_id="intent_root",
            manifest_ref=str(manifest_path),
        )
        assert isinstance(intent, TierACaptureIntent)
        return archive.complete_tier_a_capture(intent, reference)


def test_s3_binds_runtime_authority_and_durable_goal_verdict_chain(
    tmp_path: Path,
) -> None:
    with (
        FrontierArchive(tmp_path / "frontier.sqlite") as archive,
        Ledger(tmp_path / "ledger.sqlite") as ledger,
    ):
        authority = _ActiveLineages(archive)
        root = _mint_root(archive, authority, tmp_path)
        goal = _goal(root)
        goal_receipt = ledger.append_goal(goal)
        meta = _meta("episode_s3", origin=root.anchor_ref)
        lineage = archive.begin_from_earned_state(meta, root, run_id="run_s3")
        device = _Device(["slot:middle", "slot:near"])
        curriculum = ReverseCurriculum(archive, authority, ledger)

        with authority.activate(lineage, device):
            recorder = curriculum.begin(
                root,
                lineage,
                device,
                goal,
                started_at_ms=1_000,
            )
            recorder.capture(device, t_game_ms=6_000)
            recorder.capture(device, t_game_ms=10_000)
            verdict_receipt = ledger.append_verdict(_verdict(goal, meta.episode_id))
            trajectory = curriculum.complete(recorder, verdict_receipt)

        assert trajectory.goal_receipt == goal_receipt
        assert trajectory.verdict_receipt == verdict_receipt
        ladder = curriculum.build_ladder(trajectory)
        assert tuple(start.distance_to_success_ms for start in ladder.starts) == (
            2_000,
            6_000,
            11_000,
        )
        assert {start.lineage_id for start in ladder.starts} == {lineage.lineage_id}
        assert {start.goal_event_id for start in ladder.starts} == {
            goal_receipt.event_id
        }
        assert {start.verdict_event_id for start in ladder.starts} == {
            verdict_receipt.event_id
        }
        assert len({start.start_id for start in ladder.starts}) == len(ladder.starts)
        assert all(not hasattr(start, "reset_ref") for start in ladder.starts)

        with pytest.raises(ReverseCurriculumError, match="exact device"):
            curriculum.restore_start(ladder.starts[0], _Device([]))

        wrong_lineage = archive.begin_power_on_episode(
            _meta("episode_wrong_reset_root"),
            run_id="run_wrong_reset_root",
        )
        with authority.activate(wrong_lineage, device):
            with pytest.raises(ReverseCurriculumError, match="exact root"):
                curriculum.restore_start(ladder.starts[0], device)

        reset_meta = _meta("episode_curriculum_reset", origin=root.anchor_ref)
        reset_lineage = archive.begin_from_earned_state(
            reset_meta,
            root,
            run_id="run_curriculum_reset",
        )
        device.generation += 1
        with authority.activate(reset_lineage, device):
            with pytest.raises(ReverseCurriculumError, match="expired.*generation"):
                curriculum.restore_start(ladder.starts[0], device)
        device.generation -= 1

        reset_lineage = archive.begin_from_earned_state(
            _meta("episode_curriculum_reset_valid", origin=root.anchor_ref),
            root,
            run_id="run_curriculum_reset_valid",
        )
        with authority.activate(reset_lineage, device) as active_reset:
            assert curriculum.restore_start(ladder.starts[0], device) is active_reset
            assert curriculum.restore_start(ladder.starts[-1], device) is active_reset
        assert device.restores == [
            ("A", "slot:near"),
            ("anchor_manifest", root.manifest_ref),
        ]


def test_s3_rejects_force_mutated_trajectory_and_start_fields(
    tmp_path: Path,
) -> None:
    with (
        FrontierArchive(tmp_path / "frontier.sqlite") as archive,
        Ledger(tmp_path / "ledger.sqlite") as ledger,
    ):
        authority = _ActiveLineages(archive)
        root = _mint_root(archive, authority, tmp_path)
        goal = _goal(root)
        ledger.append_goal(goal)
        meta = _meta("episode_mutation", origin=root.anchor_ref)
        lineage = archive.begin_from_earned_state(
            meta,
            root,
            run_id="run_mutation",
        )
        device = _Device(["slot:middle", "slot:near"])
        curriculum = ReverseCurriculum(archive, authority, ledger)

        with authority.activate(lineage, device):
            recorder = curriculum.begin(
                root,
                lineage,
                device,
                goal,
                started_at_ms=1_000,
            )
            recorder.capture(device, t_game_ms=6_000)
            recorder.capture(device, t_game_ms=10_000)
            verdict_receipt = ledger.append_verdict(_verdict(goal, meta.episode_id))
            trajectory = curriculum.complete(recorder, verdict_receipt)

        trajectory_mutations: dict[str, object] = {
            "root_entry_id": f"{trajectory.root_entry_id}:forged",
            "root_anchor_id": f"{trajectory.root_anchor_id}:forged",
            "lineage_id": f"{trajectory.lineage_id}:forged",
            "episode_meta": None,
            "goal": None,
            "verdict": None,
            "goal_receipt": None,
            "verdict_receipt": None,
            "ledger_head_sequence_at_begin": (
                trajectory.ledger_head_sequence_at_begin + 1
            ),
            "checkpoints": trajectory.checkpoints[1:],
            "success_t_game_ms": trajectory.success_t_game_ms + 1,
        }
        for field_name, forged_value in trajectory_mutations.items():
            _assert_force_mutation_rejected(
                trajectory,
                field_name,
                forged_value,
                lambda: curriculum.build_ladder(trajectory),
            )

        checkpoint = trajectory.checkpoints[-1]
        checkpoint_mutations: dict[str, object] = {
            "reset_kind": "anchor_manifest",
            "reset_ref": f"{checkpoint.reset_ref}:forged",
            "t_game_ms": checkpoint.t_game_ms + 1,
        }
        for field_name, forged_value in checkpoint_mutations.items():
            _assert_force_mutation_rejected(
                checkpoint,
                field_name,
                forged_value,
                lambda: curriculum.build_ladder(trajectory),
            )

        ladder = curriculum.build_ladder(trajectory)
        start = ladder.starts[0]
        start_mutations: dict[str, object] = {
            "start_id": f"{start.start_id}:forged",
            "reset_kind": "anchor_manifest",
            "checkpoint_t_game_ms": start.checkpoint_t_game_ms + 1,
            "distance_to_success_ms": start.distance_to_success_ms + 1,
            "root_entry_id": f"{start.root_entry_id}:forged",
            "root_anchor_id": f"{start.root_anchor_id}:forged",
            "lineage_id": f"{start.lineage_id}:forged",
            "episode_id": f"{start.episode_id}:forged",
            "goal_id": f"{start.goal_id}:forged",
            "goal_event_id": f"{start.goal_event_id}:forged",
            "verdict_event_id": f"{start.verdict_event_id}:forged",
        }
        for field_name, forged_value in start_mutations.items():
            _assert_force_mutation_rejected(
                start,
                field_name,
                forged_value,
                lambda: curriculum.require_owned_start(start),
            )
        assert curriculum.require_owned_start(start) is start

        second_ladder = curriculum.build_ladder(trajectory)
        ladder_mutations = (
            tuple(reversed(ladder.starts)),
            ladder.starts[:-1],
            (second_ladder.starts[0], *ladder.starts[1:]),
            list(ladder.starts),
        )
        for forged_starts in ladder_mutations:
            _assert_force_mutation_rejected(
                ladder,
                "starts",
                forged_starts,
                lambda: curriculum.require_owned_ladder(ladder),
            )
        assert curriculum.require_owned_ladder(ladder) is ladder


def test_s3_rejects_wrong_device_historical_authority_and_mid_save_unbind(
    tmp_path: Path,
) -> None:
    with (
        FrontierArchive(tmp_path / "frontier.sqlite") as archive,
        Ledger(tmp_path / "ledger.sqlite") as ledger,
    ):
        authority = _ActiveLineages(archive)
        root = _mint_root(archive, authority, tmp_path)
        goal = _goal(root)
        ledger.append_goal(goal)
        curriculum = ReverseCurriculum(archive, authority, ledger)

        wrong_meta = _meta("episode_wrong_device", origin=root.anchor_ref)
        wrong_lineage = archive.begin_from_earned_state(
            wrong_meta,
            root,
            run_id="run_wrong_device",
        )
        real_device = _Device(["slot:real"])
        fake_device = _Device(["slot:fake"])
        with authority.activate(wrong_lineage, real_device):
            with pytest.raises(RuntimeError, match="no active lineage"):
                curriculum.begin(
                    root,
                    wrong_lineage,
                    fake_device,
                    goal,
                    started_at_ms=1_000,
                )

            historical = next(
                item
                for item in archive.lineages()
                if item.lineage_id == wrong_lineage.lineage_id
            )
            authority.bind(real_device, historical)
            with pytest.raises(ReverseCurriculumError, match="exact trajectory"):
                curriculum.begin(
                    root,
                    wrong_lineage,
                    real_device,
                    goal,
                    started_at_ms=1_000,
                )
            authority.bind(real_device, wrong_lineage)

        race_meta = _meta("episode_unbound_save", origin=root.anchor_ref)
        race_lineage = archive.begin_from_earned_state(
            race_meta,
            root,
            run_id="run_unbound_save",
        )
        race_device = _Device([])
        race_device.refs.append("slot:must-not-publish")
        race_device.before_return = lambda: authority.unbind(race_device)
        with authority.activate(race_lineage, race_device):
            recorder = curriculum.begin(
                root,
                race_lineage,
                race_device,
                goal,
                started_at_ms=1_000,
            )
            with pytest.raises(RuntimeError, match="no active lineage"):
                recorder.capture(race_device, t_game_ms=10_000)
            assert len(recorder.checkpoints) == 1


def test_s3_completion_rejects_raw_forged_stale_and_wrong_identity_receipts(
    tmp_path: Path,
) -> None:
    with (
        FrontierArchive(tmp_path / "frontier.sqlite") as archive,
        Ledger(tmp_path / "ledger.sqlite") as ledger,
    ):
        authority = _ActiveLineages(archive)
        root = _mint_root(archive, authority, tmp_path)
        goal = _goal(root)
        ledger.append_goal(goal)
        meta = _meta("episode_receipts", origin=root.anchor_ref)
        stale_receipt = ledger.append_verdict(_verdict(goal, meta.episode_id))
        lineage = archive.begin_from_earned_state(meta, root, run_id="run_receipts")
        device = _Device(["slot:near"])
        curriculum = ReverseCurriculum(archive, authority, ledger)

        with authority.activate(lineage, device):
            recorder = curriculum.begin(
                root,
                lineage,
                device,
                goal,
                started_at_ms=1_000,
            )
            recorder.capture(device, t_game_ms=10_000)

            with pytest.raises(TypeError, match="LedgerRecord"):
                curriculum.complete(
                    recorder,
                    _verdict(goal, meta.episode_id),  # type: ignore[arg-type]
                )
            with pytest.raises(ReverseCurriculumError, match="after.*began"):
                curriculum.complete(recorder, stale_receipt)

            wrong_episode = ledger.append_verdict(_verdict(goal, "episode_other"))
            with pytest.raises(ReverseCurriculumError, match="trajectory episode"):
                curriculum.complete(recorder, wrong_episode)

            wrong_goal = ledger.append_verdict(
                _verdict(goal, meta.episode_id, goal_id="goal_other")
            )
            with pytest.raises(ReverseCurriculumError, match="trajectory goal"):
                curriculum.complete(recorder, wrong_goal)

            valid_receipt = ledger.append_verdict(
                _verdict(goal, meta.episode_id, t_ms=12_001)
            )
            forged_receipt = replace(
                valid_receipt,
                event_id="verdict:not-persisted",
            )
            with pytest.raises(LedgerReceiptError, match="not present"):
                curriculum.complete(recorder, forged_receipt)

            trajectory = curriculum.complete(recorder, valid_receipt)
            assert trajectory.verdict_receipt == valid_receipt
