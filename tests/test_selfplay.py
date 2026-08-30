from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from autodidact.actor import (
    GOAL_TOKEN_DIM,
    PAD_ACTION_DIM,
    SELF_IMITATION_ACTION_ARRAY,
    SELF_IMITATION_GOAL_ID_ARRAY,
    SELF_IMITATION_GOAL_ARRAY,
    SELF_IMITATION_LATENT_ARRAY,
    SELF_IMITATION_RETURN_ARRAY,
    self_imitation_goal_identity,
)
from autodidact.contracts import (
    Action,
    EpisodeMeta,
    GoalContext,
    GoalPredicate,
    GoalSpec,
    GoalVerification,
    PlaceNode,
    SkillRecord,
    Verdict,
    VerdictEvidence,
)
from autodidact.culture import MacroCommand, MacroCompiler, SM64_CONTROLLER
from autodidact.culture.pilot import PilotRunResult, PilotRunStatus
from autodidact.culture.scene_anchor import (
    AnchorRuntimeLineage,
    EarnedAnchorOrigin,
    PowerOnAnchorOrigin,
)
from autodidact.memory import EvidenceRef, Ledger, SkillLibrary
from autodidact.selfplay import (
    ContextualControlHint,
    CurriculumStart,
    ForeignArchiveHandleError,
    FrontierArchive,
    FrontierArchiveConflictError,
    FrontierGoalEngine,
    GoalEngineError,
    HintBiasMixer,
    NavigationReference,
    ReverseCurriculum,
    ReverseCurriculumError,
    ReverseCurriculumLadder,
    S1SeedRunner,
    TierAAnchorReference,
    TierACaptureIntent,
    VerifiedSuccessHandoff,
)
from autodidact.worldmodel.replay import ReplayStore


@pytest.fixture(autouse=True)
def _use_synthetic_anchor_receipts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep self-play unit tests focused on archive and curriculum semantics."""

    monkeypatch.setattr(FrontierArchive, "_verify_capture_artifact", lambda *_: None)


def _meta(
    episode_id: str,
    *,
    source: str = "actor",
    origin: str | None = None,
) -> EpisodeMeta:
    return EpisodeMeta(
        episode_id=episode_id,
        source=source,
        config_hash="config-fixture",
        adapter="sm64",
        speed_x=4.0,
        save_slot_origin=origin,
    )


def _place(node_id: str, seed: int) -> PlaceNode:
    rng = np.random.default_rng(seed)
    embedding = rng.normal(size=384).astype(np.float32)
    embedding /= np.linalg.norm(embedding)
    return PlaceNode(
        node_id=node_id,
        embedding=embedding,
        thumb_ref=f"thumb:{node_id}",
        name=f"Place {node_id}",
        visits=1,
    )


def _anchor_reference(
    lineage,
    place: PlaceNode,
    *,
    observed_at_ms: int,
    mark: str = "a",
    parent: TierAAnchorReference | None = None,
) -> TierAAnchorReference:
    origin = (
        PowerOnAnchorOrigin()
        if parent is None
        else EarnedAnchorOrigin(
            anchor_id=parent.anchor_id,
            manifest_sha256=parent.manifest_sha256,
            state_sha256=parent.state_sha256,
        )
    )
    return TierAAnchorReference(
        anchor_id=f"anchor_{mark * 64}",
        manifest_ref=str(
            (
                Path.cwd()
                / ".test-artifacts"
                / f"{lineage.lineage_id}-{mark}"
                / "anchor.json"
            ).resolve()
        ),
        manifest_sha256=mark * 64,
        state_sha256=("b" if mark != "b" else "c") * 64,
        runtime_lineage=AnchorRuntimeLineage(
            run_id=lineage.run_id,
            lineage_id=lineage.lineage_id,
            place_node=place.node_id,
            episode_meta=lineage.episode_meta,
            origin=origin,
            observed_t_game_ms=observed_at_ms,
        ),
    )


class _AnchorCapture:
    def __init__(self, reference: TierAAnchorReference) -> None:
        self.reference = reference
        self.calls = 0

    def capture_earned_anchor(self) -> TierAAnchorReference:
        self.calls += 1
        return self.reference


@contextmanager
def _active_lineage(archive: FrontierArchive, lineage):
    device = object()
    active = archive.activate_lineage(lineage, device=device)
    try:
        yield device
    finally:
        archive.deactivate_lineage(active, device=device)


def _capture_tier_a(
    archive: FrontierArchive,
    lineage,
    device: object,
    place: PlaceNode,
    capture,
    *,
    observed_at_ms: int,
):
    capture_anchor = getattr(capture, "capture_earned_anchor", None)
    if not callable(capture_anchor):
        raise TypeError("capture must provide capture_earned_anchor()")
    reference = capture.reference
    reserved = archive.reserve_tier_a_capture(
        lineage,
        place,
        device=device,
        observed_at_ms=observed_at_ms,
        intent_id=f"intent_{lineage.lineage_id}_{place.node_id}",
        manifest_ref=reference.manifest_ref,
    )
    if not isinstance(reserved, TierACaptureIntent):
        return reserved
    return archive.complete_tier_a_capture(reserved, capture_anchor())


def _goal(
    place_node: str,
    *,
    save_slot: str | None,
    goal_id: str = "g_reach",
    estimate: float = 0.5,
    proposer: str = "director",
) -> GoalSpec:
    return GoalSpec(
        goal_id=goal_id,
        text="Reach the visible objective",
        predicate=GoalPredicate(checker_id="sm64/reach@v1", params={}),
        difficulty_est=estimate,
        proposer=proposer,
        context=GoalContext(place_node=place_node, save_slot=save_slot),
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
    result: str = "achieved",
    flips: int = 0,
    t_ms: int = 12_000,
) -> Verdict:
    return Verdict(
        goal_id=goal.goal_id,
        episode_id=episode_id,
        result=result,
        confidence=0.95,
        source="checker",
        evidence=(VerdictEvidence(t_ms=t_ms, note="visible outcome"),),
        flips=flips,
    )


def _mint_root(archive: FrontierArchive, *, mark: str = "a"):
    lineage = archive.begin_power_on_episode(
        _meta(f"ep_root_{mark}"), run_id=f"run_{mark}"
    )
    place = _place(f"node_{mark}", ord(mark))
    capture = _AnchorCapture(
        _anchor_reference(lineage, place, observed_at_ms=1_000, mark=mark)
    )
    with _active_lineage(archive, lineage) as device:
        root = _capture_tier_a(
            archive,
            lineage,
            device,
            place,
            capture,
            observed_at_ms=1_000,
        )
    return root, capture


def test_frontier_archive_persists_typed_tier_a_and_navigation_returns(
    tmp_path: Path,
) -> None:
    database = tmp_path / "frontier.sqlite"
    archive = FrontierArchive(database)
    root, capture = _mint_root(archive)

    assert root.entry_id.startswith("frontier_")
    assert root.anchor_ref == f"anchor_{'a' * 64}"
    assert root.manifest_ref == capture.reference.manifest_ref
    assert capture.calls == 1
    assert archive.get_by_anchor_id(root.anchor_ref).entry_id == root.entry_id

    # The place key is immutable and idempotent; a duplicate observation does
    # not invoke another state capture capability.
    duplicate_lineage = archive.begin_power_on_episode(
        _meta("ep_duplicate"), run_id="run_duplicate"
    )
    duplicate_place = _place("node_a", ord("a"))
    duplicate_capture = _AnchorCapture(
        _anchor_reference(
            duplicate_lineage,
            duplicate_place,
            observed_at_ms=2_000,
            mark="d",
        )
    )
    with _active_lineage(archive, duplicate_lineage) as duplicate_device:
        duplicate = _capture_tier_a(
            archive,
            duplicate_lineage,
            duplicate_device,
            duplicate_place,
            duplicate_capture,
            observed_at_ms=2_000,
        )
        assert duplicate.entry_id == root.entry_id
        assert duplicate_capture.calls == 0

        mismatch_place = _place("node_lineage_mismatch", 17)
        valid_reference = _anchor_reference(
            duplicate_lineage,
            mismatch_place,
            observed_at_ms=2_500,
            mark="c",
        )
        mismatched_reference = TierAAnchorReference(
            anchor_id=valid_reference.anchor_id,
            manifest_ref=valid_reference.manifest_ref,
            manifest_sha256=valid_reference.manifest_sha256,
            state_sha256=valid_reference.state_sha256,
            runtime_lineage=valid_reference.runtime_lineage.model_copy(
                update={"lineage_id": "lineage_other"}
            ),
        )
        with pytest.raises(ValueError, match="lineage_id"):
            _capture_tier_a(
                archive,
                duplicate_lineage,
                duplicate_device,
                mismatch_place,
                _AnchorCapture(mismatched_reference),
                observed_at_ms=2_500,
            )

    nav_place = _place("node_b", 2)
    nav_goal = _goal(nav_place.node_id, save_slot=None, goal_id="g_return")
    navigation_lineage = archive.begin_from_earned_state(
        _meta("ep_nav", origin=root.anchor_ref),
        root,
        run_id="run_nav",
    )
    with _active_lineage(archive, navigation_lineage) as navigation_device:
        navigation = archive.record_navigation_return(
            navigation_lineage,
            nav_place,
            device=navigation_device,
            tier="B",
            navigation_goal=nav_goal,
            observed_at_ms=3_000,
        )
    assert isinstance(navigation.return_reference, NavigationReference)
    assert navigation.navigation_goal == nav_goal
    assert archive.verify_integrity().entry_count == 2

    with pytest.raises(ValueError, match="Tier-A anchor root"):
        archive.begin_from_earned_state(
            _meta("ep_from_navigation"),
            navigation,
            run_id="run_from_navigation",
        )

    incompatible_capture = _AnchorCapture(
        _anchor_reference(
            duplicate_lineage,
            nav_place,
            observed_at_ms=3_500,
            mark="f",
        )
    )
    conflict_lineage = archive.begin_power_on_episode(
        _meta("ep_conflict"),
        run_id="run_conflict",
    )
    with _active_lineage(archive, conflict_lineage) as conflict_device:
        with pytest.raises(FrontierArchiveConflictError, match="navigation return"):
            _capture_tier_a(
                archive,
                conflict_lineage,
                conflict_device,
                nav_place,
                incompatible_capture,
                observed_at_ms=3_500,
            )
        assert incompatible_capture.calls == 0

        with pytest.raises(
            FrontierArchiveConflictError,
            match="incompatible return",
        ):
            archive.record_navigation_return(
                conflict_lineage,
                root.place_node,
                device=conflict_device,
                tier="B",
                navigation_goal=_goal(
                    root.place_node.node_id,
                    save_slot=None,
                    goal_id="g_incompatible_return",
                ),
                observed_at_ms=3_500,
            )

    with pytest.raises(TypeError, match="capture_earned_anchor"):
        _capture_tier_a(
            archive,
            duplicate_lineage,
            object(),
            _place("node_raw", 9),
            "C:/arbitrary.state",
            observed_at_ms=4_000,
        )

    archive.close()
    reopened = FrontierArchive(database)
    restored = reopened.get(root.entry_id)
    assert restored is not None
    assert restored.anchor_ref == root.anchor_ref
    assert {item.entry_id for item in reopened.entries()} == {
        root.entry_id,
        navigation.entry_id,
    }
    with pytest.raises(ForeignArchiveHandleError):
        reopened.require_owned(root)
    with pytest.raises(ValueError, match="anchor_id"):
        reopened.begin_from_earned_state(
            _meta("ep_wrong_origin", origin=root.entry_id),
            restored,
            run_id="run_wrong_origin",
        )
    child = reopened.begin_from_earned_state(
        _meta("ep_child", origin=restored.anchor_ref),
        restored,
        run_id="run_child",
    )
    assert child.root_entry_id == restored.entry_id
    assert isinstance(restored.return_reference, TierAAnchorReference)
    child_place = _place("node_child", 12)
    child_capture = _AnchorCapture(
        _anchor_reference(
            child,
            child_place,
            observed_at_ms=5_000,
            mark="e",
            parent=restored.return_reference,
        )
    )
    with _active_lineage(reopened, child) as child_device:
        child_entry = _capture_tier_a(
            reopened,
            child,
            child_device,
            child_place,
            child_capture,
            observed_at_ms=5_000,
        )
    assert child_entry.root_entry_id == restored.entry_id
    assert child_entry.anchor_ref == f"anchor_{'e' * 64}"
    verification = reopened.verify_integrity()
    assert verification.lineage_count == 5
    assert verification.entry_count == 3
    reopened.close()


class _Director:
    def __init__(self) -> None:
        self.requests = []
        self.goal: GoalSpec | None = None

    def propose(self, request):
        self.requests.append(request)
        assert self.goal is not None
        return self.goal


def test_goal_engine_supplies_skill_stats_enforces_frontier_band_and_crystallizes(
    tmp_path: Path,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    root, _capture = _mint_root(archive)
    director = _Director()
    director.goal = _goal(root.place_node.node_id, save_slot=root.anchor_ref)

    with (
        SkillLibrary(tmp_path / "skills.sqlite") as skills,
        Ledger(tmp_path / "ledger.sqlite") as ledger,
    ):
        prior = skills.register(
            SkillRecord(
                skill_id="skill_prior",
                name="Prior attempt",
                goal_embedding=np.zeros(256, dtype=np.float32),
                context_sig=root.archive_key,
                n=0,
                n_success=0,
                dur_ms_p50=0,
            )
        )
        skills.record_attempt(
            prior.skill_id,
            success=True,
            duration_ms=500,
            attempt_id="attempt_prior",
        )
        engine = FrontierGoalEngine(archive, director, skills, ledger)
        goal = engine.propose(
            root,
            frontier_context="A newly reached visible area",
            place_context="Mario and the objective are visible",
        )
        request = director.requests[0]
        assert request.frontier.entry_id == root.entry_id
        assert not hasattr(request.frontier, "_owner_token")
        assert tuple(item.skill_id for item in request.skill_statistics) == (
            "skill_prior",
        )
        assert request.skill_statistics[0].success_estimate == pytest.approx(2 / 3)
        assert ledger.records(kind="goal")[0].payload == goal

        achieved_receipt = ledger.append_verdict(_verdict(goal, "ep_success"))
        skill = engine.crystallize_achieved_goal(
            root,
            goal,
            achieved_receipt,
            goal_embedding=np.ones(256, dtype=np.float32),
            duration_ms=2_500,
        )
        assert (skill.n, skill.n_success, skill.dur_ms_p50) == (1, 1, 2_500)
        assert skill.context_sig == root.archive_key

        director.goal = _goal(
            root.place_node.node_id,
            save_slot=root.anchor_ref,
            goal_id="g_too_easy",
            estimate=0.9,
        )
        with pytest.raises(GoalEngineError, match="frontier band"):
            engine.propose(
                root,
                frontier_context="Visible frontier",
                place_context="Visible place",
            )
        with pytest.raises(GoalEngineError, match="only achieved"):
            failed_receipt = ledger.append_verdict(
                _verdict(goal, "ep_failed", result="failed")
            )
            engine.crystallize_achieved_goal(
                root,
                goal,
                failed_receipt,
                goal_embedding=np.ones(256, dtype=np.float32),
                duration_ms=2_500,
            )

    archive.close()


class _Starts:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    def start_from_boot(self, device: object) -> None:
        self.calls.append(("boot", None))

    def start_from_earned(self, device: object, anchor) -> None:
        self.calls.append(("earned", anchor.manifest_ref))


class _Pilot:
    def __init__(
        self,
        status: PilotRunStatus = PilotRunStatus.DECISION_BUDGET,
        *,
        decisions: int = 2,
        simulated_ms: int = 750,
        lineage_scope=None,
    ) -> None:
        self.status = status
        self.decisions = decisions
        self.simulated_ms = simulated_ms
        self.budgets = []
        self.lineages = []
        self.lineage_scope = lineage_scope

    def run(
        self,
        device,
        *,
        max_simulated_ms: int,
        max_decisions: int,
    ):
        if self.lineage_scope is not None:
            self.lineages.append(self.lineage_scope.active)
        self.budgets.append((max_simulated_ms, max_decisions))
        return PilotRunResult(
            status=self.status,
            decisions=self.decisions,
            simulated_ms=self.simulated_ms,
            last_target="visible ledge",
        )


class _LineageScope:
    def __init__(self) -> None:
        self.active = None
        self.events = []

    @contextmanager
    def activate(self, lineage, device):
        assert self.active is None
        self.active = lineage
        self.events.append(("enter", lineage, device))
        try:
            yield
        finally:
            self.events.append(("exit", lineage, device))
            self.active = None


class _Evidence:
    def __init__(self) -> None:
        self.requests = []

    def capture(self, request, device):
        self.requests.append(request)
        return (
            EvidenceRef(
                uri=f"artifact:{request.session_id}",
                sha256=f"sha256:{'d' * 64}",
                note="seed outcome clip",
                t_ms=750,
            ),
        )


class _Ids:
    def __init__(self) -> None:
        self.index = 0

    def __call__(self, prefix: str) -> str:
        self.index += 1
        return f"{prefix}_{self.index}"


def test_s1_boot_and_earned_starts_emit_exact_provenance_and_achieved_only_handoff(
    tmp_path: Path,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    root, _capture = _mint_root(archive)
    starts = _Starts()
    lineage_scope = _LineageScope()
    evidence = _Evidence()
    ledger = Ledger(tmp_path / "seed-ledger.sqlite")
    pilot = _Pilot(
        PilotRunStatus.MODEL_DECLARED_DONE,
        lineage_scope=lineage_scope,
    )
    max_simulated_ms = 1_000
    runner = S1SeedRunner(
        archive,
        starts,
        lineage_scope,
        evidence,
        ledger,
        run_id="run_seed",
        config_hash="config-fixture",
        adapter="sm64",
        speed_x=4.0,
        max_simulated_ms=max_simulated_ms,
        max_decisions=10,
        id_factory=_Ids(),
    )
    boot_goal = _goal("node_boot", save_slot=None, goal_id="g_boot")
    earned_goal = _goal(root.place_node.node_id, save_slot=root.anchor_ref)
    ledger.append_goal(boot_goal)
    ledger.append_goal(earned_goal)
    boot = runner.run(pilot, object(), boot_goal)
    earned = runner.run(pilot, object(), earned_goal, start=root)

    assert (boot.episode_meta.source, boot.episode_meta.save_slot_origin) == (
        "director_seed",
        None,
    )
    assert (earned.episode_meta.source, earned.episode_meta.save_slot_origin) == (
        "director_seed",
        root.anchor_ref,
    )
    assert starts.calls == [
        ("boot", None),
        ("earned", root.manifest_ref),
    ]
    assert pilot.budgets == [(max_simulated_ms, 10), (max_simulated_ms, 10)]
    assert pilot.lineages == [boot.lineage, earned.lineage]
    assert (boot.lineage.run_id, boot.lineage.root_entry_id) == (
        "run_seed",
        None,
    )
    assert (
        boot.lineage.episode_meta,
        earned.lineage.episode_meta,
        earned.lineage.root_entry_id,
    ) == (
        boot.episode_meta,
        earned.episode_meta,
        root.entry_id,
    )
    assert evidence.requests[0].lineage == boot.lineage
    assert evidence.requests[1].lineage == earned.lineage
    assert lineage_scope.active is None
    assert [event[0] for event in lineage_scope.events] == [
        "enter",
        "exit",
        "enter",
        "exit",
    ]
    seed_records = ledger.records(kind="seed_session")
    assert tuple(item.payload.goal_ids for item in seed_records) == (
        (boot_goal.goal_id,),
        (boot_goal.goal_id,),
        (earned_goal.goal_id,),
        (earned_goal.goal_id,),
    )
    assert tuple(
        item.event_id.startswith("seed_session_start:") for item in seed_records
    ) == (
        True,
        False,
        True,
        False,
    )

    replay = ReplayStore(tmp_path / "seed-replay", shard_steps=4)
    shard = replay.write_shard(
        "earned-success",
        {
            SELF_IMITATION_LATENT_ARRAY: np.zeros((3, 8), dtype=np.float32),
            SELF_IMITATION_GOAL_ARRAY: np.zeros((3, GOAL_TOKEN_DIM), dtype=np.float32),
            SELF_IMITATION_ACTION_ARRAY: np.zeros(
                (3, PAD_ACTION_DIM), dtype=np.float32
            ),
            SELF_IMITATION_RETURN_ARRAY: np.ones(3, dtype=np.float32),
            SELF_IMITATION_GOAL_ID_ARRAY: self_imitation_goal_identity(
                earned_goal.goal_id,
                3,
            ),
        },
        earned.episode_meta,
        goal_id=earned_goal.goal_id,
    )
    achieved = _verdict(earned_goal, earned.episode_meta.episode_id)
    achieved_receipt = ledger.append_verdict(achieved)
    handoff = VerifiedSuccessHandoff.admit(
        earned,
        achieved_receipt,
        ledger=ledger,
        archive=archive,
        replay=replay,
    )
    batch = handoff.to_self_imitation_batch(
        shard_id=shard.shard_id,
    )
    assert batch.episode_meta == earned.episode_meta
    assert batch.verdict == achieved

    # The acting model's declared_done status is never success evidence.
    with pytest.raises(ValueError, match="only achieved"):
        undecided_receipt = ledger.append_verdict(
            _verdict(
                earned_goal,
                earned.episode_meta.episode_id,
                result="undecided",
            )
        )
        VerifiedSuccessHandoff.admit(
            earned,
            undecided_receipt,
            ledger=ledger,
            archive=archive,
            replay=replay,
        )
    with pytest.raises(ValueError, match="flip-unstable"):
        flipped_receipt = ledger.append_verdict(
            _verdict(earned_goal, earned.episode_meta.episode_id, flips=1)
        )
        VerifiedSuccessHandoff.admit(
            earned,
            flipped_receipt,
            ledger=ledger,
            archive=archive,
            replay=replay,
        )
    with pytest.raises(ValueError, match="boot seed goal"):
        runner.run(pilot, object(), earned_goal)
    with pytest.raises(ValueError, match="selected anchor_id"):
        runner.run(
            pilot,
            object(),
            _goal(root.place_node.node_id, save_slot=None, goal_id="g_wrong_start"),
            start=root,
        )
    with pytest.raises(ValueError, match="simulated_ms budget"):
        runner.run(
            _Pilot(simulated_ms=max_simulated_ms + 1),
            object(),
            boot_goal,
        )
    ledger.close()
    archive.close()


@dataclass
class _RandomSource:
    values: list[float]

    def random(self) -> float:
        return self.values.pop(0)


def test_s2_hint_is_compiled_bounded_context_only_and_provenance_tagged() -> None:
    anchor_id = f"anchor_{'7' * 64}"
    goal = _goal("node_hint", save_slot=anchor_id)
    command = MacroCommand(
        stick=(0.0, 1.0),
        hold_ms=200,
        press=("A",),
        hold=(),
        target="visible ledge",
        declared_done=False,
    )
    hint = ContextualControlHint.compile(
        goal,
        command,
        MacroCompiler(SM64_CONTROLLER, tick_hz=30),
    )
    actor_action = Action(stick=(-1.0, 0.0), buttons=0, chunk_len=4)
    source = _RandomSource([0.0])
    mixer = HintBiasMixer(0.25, random_source=source)
    episode_meta = mixer.prepare_episode_meta(
        episode_id="ep_hint",
        config_hash="config-fixture",
        adapter="sm64",
        speed_x=4.0,
        save_slot_origin=anchor_id,
    )

    outside = mixer.mix(
        actor_action,
        hint,
        current_place_node="node_elsewhere",
        current_save_slot=anchor_id,
    )
    wrong_anchor = mixer.mix(
        actor_action,
        hint,
        current_place_node="node_hint",
        current_save_slot=None,
    )
    inside = mixer.mix(
        actor_action,
        hint,
        current_place_node="node_hint",
        current_save_slot=anchor_id,
    )
    assert outside.actions == (actor_action,)
    assert outside.used_hint is False
    assert wrong_anchor.actions == (actor_action,)
    assert wrong_anchor.used_hint is False
    assert inside.actions == hint.actions
    assert inside.used_hint is True
    assert episode_meta == _meta(
        "ep_hint",
        source="hint_biased",
        origin=anchor_id,
    )
    assert not hasattr(inside, "episode_meta")

    done = MacroCommand(
        stick=(0.0, 0.0),
        hold_ms=100,
        press=(),
        hold=(),
        target="complete",
        declared_done=True,
    )
    with pytest.raises(ValueError, match="declared-done"):
        ContextualControlHint.compile(
            goal,
            done,
            MacroCompiler(SM64_CONTROLLER, tick_hz=30),
        )


class _CheckpointCapture:
    def __init__(self, refs: list[str]) -> None:
        self.refs = refs
        self.calls = 0
        self.generation = 0

    def save_state(self) -> str:
        self.calls += 1
        return self.refs.pop(0)


class _S3ActiveLineages:
    def __init__(self, archive: FrontierArchive) -> None:
        self.archive = archive
        self.bindings = {}

    @contextmanager
    def activate(self, lineage, device):
        active = self.archive.activate_lineage(lineage, device=device)
        self.bindings[id(device)] = (device, active)
        try:
            yield active
        finally:
            self.bindings.pop(id(device), None)
            self.archive.deactivate_lineage(active, device=device)

    def require_active(self, device):
        binding = self.bindings.get(id(device))
        if binding is None or binding[0] is not device:
            raise RuntimeError("device has no active lineage")
        return binding[1]


def test_s3_ladder_is_monotone_near_first_and_rooted_in_owned_anchor(
    tmp_path: Path,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    root, _capture = _mint_root(archive)
    goal = _goal(root.place_node.node_id, save_slot=root.anchor_ref)
    meta = _meta("ep_trajectory", source="hint_biased", origin=root.anchor_ref)
    lineage = archive.begin_from_earned_state(meta, root, run_id="run_trajectory")
    authority = _S3ActiveLineages(archive)
    ledger = Ledger(tmp_path / "s3-ledger.sqlite")
    goal_receipt = ledger.append_goal(goal)
    curriculum = ReverseCurriculum(archive, authority, ledger)
    captures = _CheckpointCapture(["slot:middle", "slot:near"])
    with authority.activate(lineage, captures):
        recorder = curriculum.begin(
            root,
            lineage,
            captures,
            goal,
            started_at_ms=1_000,
        )
        recorder.capture(captures, t_game_ms=6_000)
        recorder.capture(captures, t_game_ms=10_000)
        verdict_receipt = ledger.append_verdict(
            _verdict(goal, meta.episode_id, t_ms=12_000)
        )
        trajectory = curriculum.complete(
            recorder,
            verdict_receipt,
        )
    ladder = curriculum.build_ladder(trajectory)

    assert tuple(item.distance_to_success_ms for item in ladder.starts) == (
        2_000,
        6_000,
        11_000,
    )
    assert tuple(item.reset_kind for item in ladder.starts) == (
        "checkpoint",
        "checkpoint",
        "anchor_manifest",
    )
    assert len({item.start_id for item in ladder.starts}) == len(ladder.starts)
    assert all(not hasattr(item, "reset_ref") for item in ladder.starts)
    assert {item.root_entry_id for item in ladder.starts} == {root.entry_id}
    assert {item.root_anchor_id for item in ladder.starts} == {root.anchor_ref}
    assert {item.lineage_id for item in ladder.starts} == {lineage.lineage_id}
    assert {item.goal_event_id for item in ladder.starts} == {goal_receipt.event_id}
    assert {item.verdict_event_id for item in ladder.starts} == {
        verdict_receipt.event_id
    }
    assert curriculum.require_owned_ladder(ladder) is ladder
    assert all(
        curriculum.require_owned_start(start) is start for start in ladder.starts
    )
    foreign_curriculum = ReverseCurriculum(archive, authority, ledger)
    with pytest.raises(ReverseCurriculumError, match="not issued"):
        foreign_curriculum.require_owned_start(ladder.starts[0])
    with pytest.raises(ReverseCurriculumError, match="not issued"):
        foreign_curriculum.require_owned_ladder(ladder)
    with pytest.raises(TypeError, match="issued by ReverseCurriculum"):
        CurriculumStart()
    with pytest.raises(TypeError, match="issued by ReverseCurriculum"):
        ReverseCurriculumLadder()

    late_meta = _meta("ep_late", origin=root.anchor_ref)
    late_lineage = archive.begin_from_earned_state(
        late_meta,
        root,
        run_id="run_late",
    )
    late_device = _CheckpointCapture(["slot:too-far"])
    with authority.activate(late_lineage, late_device):
        late = curriculum.begin(
            root,
            late_lineage,
            late_device,
            goal,
            started_at_ms=1_000,
        )
        late.capture(late_device, t_game_ms=5_000)
        late_receipt = ledger.append_verdict(_verdict(goal, "ep_late", t_ms=9_500))
        with pytest.raises(ReverseCurriculumError, match="three seconds"):
            curriculum.complete(
                late,
                late_receipt,
            )
    ledger.close()
    archive.close()


def test_s3_checkpoint_capture_requires_live_lineage_and_exact_device(
    tmp_path: Path,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    root, _capture = _mint_root(archive)
    goal = _goal(root.place_node.node_id, save_slot=root.anchor_ref)
    meta = _meta("ep_device_bound", origin=root.anchor_ref)
    lineage = archive.begin_from_earned_state(meta, root, run_id="run_device_bound")
    authority = _S3ActiveLineages(archive)
    ledger = Ledger(tmp_path / "s3-ledger.sqlite")
    ledger.append_goal(goal)
    curriculum = ReverseCurriculum(archive, authority, ledger)
    device = _CheckpointCapture(["slot:owned", "slot:must-not-save"])
    other_device = _CheckpointCapture(["slot:foreign"])

    with pytest.raises(RuntimeError, match="no active lineage"):
        curriculum.begin(
            root,
            lineage,
            device,
            goal,
            started_at_ms=1_000,
        )

    with authority.activate(lineage, device):
        recorder = curriculum.begin(
            root,
            lineage,
            device,
            goal,
            started_at_ms=1_000,
        )
        with pytest.raises(ReverseCurriculumError, match="already bound"):
            curriculum.begin(
                root,
                lineage,
                device,
                goal,
                started_at_ms=1_000,
            )
        with pytest.raises(ReverseCurriculumError, match="exact device"):
            recorder.capture(other_device, t_game_ms=6_000)
        assert other_device.calls == 0
        assert device.calls == 0
        recorder.capture(device, t_game_ms=6_000)
        verdict_receipt = ledger.append_verdict(
            _verdict(goal, meta.episode_id, t_ms=8_000)
        )

    with pytest.raises(RuntimeError, match="no active lineage"):
        recorder.capture(device, t_game_ms=9_000)
    with pytest.raises(RuntimeError, match="no active lineage"):
        curriculum.complete(recorder, verdict_receipt)
    assert device.calls == 1

    unrelated = archive.begin_power_on_episode(
        _meta("ep_unrelated"),
        run_id="run_unrelated",
    )
    unrelated_device = _CheckpointCapture(["slot:unrelated"])
    with authority.activate(unrelated, unrelated_device):
        with pytest.raises(ReverseCurriculumError, match="exact Tier-A root"):
            curriculum.begin(
                root,
                unrelated,
                unrelated_device,
                goal,
                started_at_ms=1_000,
            )
    ledger.close()
    archive.close()
