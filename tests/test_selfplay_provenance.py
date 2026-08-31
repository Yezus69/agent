from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from autodidact.actor import (
    GOAL_TOKEN_DIM,
    PAD_ACTION_DIM,
    SELF_IMITATION_ACTION_ARRAY,
    SELF_IMITATION_GOAL_ID_ARRAY,
    SELF_IMITATION_GOAL_ARRAY,
    SELF_IMITATION_LATENT_ARRAY,
    SELF_IMITATION_RETURN_ARRAY,
    GoalConditionedActor,
    VerifiedSelfImitationBatch,
    copy_verified_self_imitation_reference,
    self_imitation_goal_identity,
    self_imitation_loss,
    self_imitation_reference_loss,
)
from autodidact.contracts import (
    Action,
    EpisodeMeta,
    GoalContext,
    GoalPredicate,
    GoalSpec,
    GoalVerification,
    PlaceNode,
    Verdict,
    VerdictEvidence,
)
from autodidact.culture.macros import MacroCommand, MacroCompiler, SM64_CONTROLLER
from autodidact.culture.pilot import PilotRunResult, PilotRunStatus
from autodidact.memory import EvidenceRef, Ledger, SkillLibrary
from autodidact.selfplay import (
    ContextualControlHint,
    FrontierArchive,
    FrontierGoalEngine,
    GoalEngineError,
    HintBiasMixer,
    LedgerReceiptError,
    S1SeedRunner,
    VerifiedSuccessHandoff,
)
from autodidact.worldmodel.replay import CorruptShardError, ReplayStore


def _meta(episode_id: str, *, source: str = "actor") -> EpisodeMeta:
    return EpisodeMeta(
        episode_id=episode_id,
        source=source,
        config_hash="config-fixture",
        adapter="sm64",
        speed_x=4.0,
        save_slot_origin=None,
    )


def _goal(place_node: str, *, goal_id: str = "g_target") -> GoalSpec:
    return GoalSpec(
        goal_id=goal_id,
        text="Reach the visible objective",
        predicate=GoalPredicate(checker_id="sm64/reach@v1", params={}),
        difficulty_est=0.5,
        proposer="director",
        context=GoalContext(place_node=place_node, save_slot=None),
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
) -> Verdict:
    return Verdict(
        goal_id=goal.goal_id,
        episode_id=episode_id,
        result=result,
        confidence=0.95,
        source="checker",
        evidence=(VerdictEvidence(t_ms=1_000, note="visible outcome"),),
        flips=flips,
    )


def _place(node_id: str) -> PlaceNode:
    embedding = np.zeros(384, dtype=np.float32)
    embedding[0] = 1.0
    return PlaceNode(
        node_id=node_id,
        embedding=embedding,
        thumb_ref=f"thumb:{node_id}",
        name=f"Place {node_id}",
        visits=1,
    )


def _navigation_frontier(archive: FrontierArchive):
    place = _place("node_frontier")
    lineage = archive.begin_power_on_episode(_meta("ep_frontier"), run_id="run")
    device = object()
    archive.activate_lineage(lineage, device=device)
    try:
        return archive.record_navigation_return(
            lineage,
            place,
            device=device,
            tier="B",
            navigation_goal=_goal(place.node_id, goal_id="g_return"),
            observed_at_ms=1_000,
        )
    finally:
        archive.deactivate_lineage(lineage, device=device)


class _UnusedDirector:
    def propose(self, request):
        raise AssertionError(f"unexpected proposal: {request!r}")


def test_skill_crystallization_requires_an_exact_durable_verdict_receipt(
    tmp_path: Path,
) -> None:
    with (
        FrontierArchive(tmp_path / "frontier.sqlite") as archive,
        Ledger(tmp_path / "ledger.sqlite") as ledger,
        SkillLibrary(tmp_path / "skills.sqlite") as skills,
    ):
        frontier = _navigation_frontier(archive)
        goal = _goal(frontier.place_node.node_id)
        ledger.append_goal(goal)
        engine = FrontierGoalEngine(archive, _UnusedDirector(), skills, ledger)
        verdict = _verdict(goal, "ep_success")

        with pytest.raises(TypeError, match="LedgerRecord"):
            engine.crystallize_achieved_goal(
                frontier,
                goal,
                verdict,  # type: ignore[arg-type]
                goal_embedding=np.ones(256, dtype=np.float32),
                duration_ms=2_500,
            )

        receipt = ledger.append_verdict(verdict)
        fabricated = replace(receipt, event_id="verdict:not-persisted")
        with pytest.raises(LedgerReceiptError, match="not present"):
            engine.crystallize_achieved_goal(
                frontier,
                goal,
                fabricated,
                goal_embedding=np.ones(256, dtype=np.float32),
                duration_ms=2_500,
            )

        wrong_goal = _goal(frontier.place_node.node_id, goal_id="g_other")
        wrong_receipt = ledger.append_verdict(_verdict(wrong_goal, "ep_wrong"))
        with pytest.raises(GoalEngineError, match="does not name"):
            engine.crystallize_achieved_goal(
                frontier,
                goal,
                wrong_receipt,
                goal_embedding=np.ones(256, dtype=np.float32),
                duration_ms=2_500,
            )

        skill = engine.crystallize_achieved_goal(
            frontier,
            goal,
            receipt,
            goal_embedding=np.ones(256, dtype=np.float32),
            duration_ms=2_500,
        )
        assert (skill.n, skill.n_success, skill.dur_ms_p50) == (1, 1, 2_500)


class _Starts:
    def start_from_boot(self, device: object) -> None:
        return None

    def start_from_earned(self, device: object, anchor: object) -> None:
        raise AssertionError(f"unexpected earned start: {anchor!r}")


class _Pilot:
    def run(
        self,
        device: object,
        *,
        max_simulated_ms: int,
        max_decisions: int,
    ) -> PilotRunResult:
        return PilotRunResult(
            status=PilotRunStatus.DECISION_BUDGET,
            decisions=min(1, max_decisions),
            simulated_ms=min(250, max_simulated_ms),
            last_target="visible objective",
        )


class _FailingPilot:
    def run(
        self,
        device: object,
        *,
        max_simulated_ms: int,
        max_decisions: int,
    ) -> PilotRunResult:
        raise RuntimeError("pilot aborted")


class _LineageScope:
    @contextmanager
    def activate(self, lineage: object, device: object):
        yield


class _Evidence:
    def capture(self, request: object, device: object):
        return (
            EvidenceRef(
                uri="artifact:seed-clip",
                sha256=f"sha256:{'a' * 64}",
                note="seed pixels",
                t_ms=250,
            ),
        )


class _Ids:
    def __init__(self) -> None:
        self._next = 0

    def __call__(self, prefix: str) -> str:
        self._next += 1
        return f"{prefix}_{self._next}"


def test_verified_handoff_is_sealed_and_matches_its_durable_record_chain(
    tmp_path: Path,
) -> None:
    with (
        FrontierArchive(tmp_path / "frontier.sqlite") as archive,
        Ledger(tmp_path / "ledger.sqlite") as ledger,
    ):
        goal = _goal("node_boot", goal_id="g_seed")
        goal_receipt = ledger.append_goal(goal)
        runner = S1SeedRunner(
            archive,
            _Starts(),
            _LineageScope(),
            _Evidence(),
            ledger,
            run_id="run_seed",
            config_hash="config-fixture",
            adapter="sm64",
            speed_x=4.0,
            max_simulated_ms=1_000,
            max_decisions=4,
            id_factory=_Ids(),
        )
        seed = runner.run(_Pilot(), object(), goal)
        assert ledger.get(seed.session_receipt.event_id) == seed.session_receipt
        actor = GoalConditionedActor(8, hidden_dim=32, hidden_layers=1)
        latents = torch.randn(3, 8)
        goals = torch.randn(3, GOAL_TOKEN_DIM)
        actions = actor(latents, goals).mode.detach()
        si_returns = np.full(3, 10.0, dtype=np.float32)
        goal_identity = self_imitation_goal_identity(goal.goal_id, 3)
        si_arrays = {
            SELF_IMITATION_LATENT_ARRAY: latents.numpy(),
            SELF_IMITATION_GOAL_ARRAY: goals.numpy(),
            SELF_IMITATION_ACTION_ARRAY: actions.numpy(),
            SELF_IMITATION_RETURN_ARRAY: si_returns,
            SELF_IMITATION_GOAL_ID_ARRAY: goal_identity,
        }
        replay = ReplayStore(tmp_path / "replay", shard_steps=4)
        shard = replay.write_shard(
            "verified-seed",
            si_arrays,
            seed.episode_meta,
            goal_id=goal.goal_id,
        )
        wrong_identity_shard = replay.write_shard(
            "wrong-goal-identity",
            {
                **si_arrays,
                SELF_IMITATION_GOAL_ID_ARRAY: self_imitation_goal_identity(
                    "g_wrong",
                    3,
                ),
            },
            seed.episode_meta,
            goal_id=goal.goal_id,
        )
        tamper_shard = replay.write_shard(
            "tamper-target",
            si_arrays,
            seed.episode_meta,
            goal_id=goal.goal_id,
        )

        verdict = _verdict(goal, seed.episode_meta.episode_id)
        verdict_receipt = ledger.append_verdict(verdict)
        empty_replay = ReplayStore(tmp_path / "empty-replay", shard_steps=4)
        with pytest.raises(ValueError, match="no durable replay shards"):
            VerifiedSuccessHandoff.admit(
                seed,
                verdict_receipt,
                ledger=ledger,
                archive=archive,
                replay=empty_replay,
            )
        wrong_goal_replay = ReplayStore(
            tmp_path / "wrong-goal-replay",
            shard_steps=4,
        )
        wrong_goal_replay.write_shard(
            "wrong-goal",
            si_arrays,
            seed.episode_meta,
            goal_id="g_wrong",
        )
        with pytest.raises(ValueError, match="durable verdict goal_id"):
            VerifiedSuccessHandoff.admit(
                seed,
                verdict_receipt,
                ledger=ledger,
                archive=archive,
                replay=wrong_goal_replay,
            )
        handoff = VerifiedSuccessHandoff.admit(
            seed,
            verdict_receipt,
            ledger=ledger,
            archive=archive,
            replay=replay,
        )
        assert handoff.goal_receipt == goal_receipt
        assert handoff.seed_start_receipt == seed.start_receipt
        assert handoff.seed_session_receipt == seed.session_receipt
        assert handoff.verdict_receipt == verdict_receipt
        assert handoff.verdict == verdict

        batch = handoff.to_self_imitation_batch(
            shard_id=shard.shard_id,
        )
        assert batch.handoff is handoff
        assert batch.episode_meta == seed.episode_meta
        assert batch.replay_slice.replay_root == handoff.replay_root == str(replay.root)
        assert batch.replay_slice.generation_id == shard.generation_id
        assert batch.replay_slice.episode_id == seed.episode_meta.episode_id
        assert len(batch.replay_slice.latent_sha256) == 64
        assert batch.si_returns.tolist() == [10.0, 10.0, 10.0]
        retained = replay.get_info(shard.shard_id)
        assert retained.retention.has_verdict
        assert retained.training.verified
        first_reference = copy_verified_self_imitation_reference(batch, max_steps=2)
        second_reference = copy_verified_self_imitation_reference(batch, max_steps=2)
        assert first_reference.evidence == second_reference.evidence
        assert first_reference.evidence.selected_indices == (0, 2)
        assert first_reference.evidence.replay_slice == batch.replay_slice
        assert len(first_reference.evidence.reference_id) == 64
        assert len(first_reference.evidence.latent_sha256) == 64
        assert len(first_reference.evidence.goal_sha256) == 64
        assert len(first_reference.evidence.action_sha256) == 64
        assert torch.equal(first_reference.latents, second_reference.latents)
        assert torch.equal(first_reference.goals, second_reference.goals)
        assert torch.equal(first_reference.actions, second_reference.actions)
        assert first_reference.latents.data_ptr() != batch.latents.data_ptr()
        reference_loss = self_imitation_reference_loss(
            actor,
            first_reference.latents,
            first_reference.goals,
            first_reference.actions,
        )
        assert torch.isfinite(reference_loss)
        assert reference_loss.item() >= 0.0
        weighted, weight = self_imitation_loss(
            actor,
            batch,
            rl_return=2.5,
            initial_weight=2.0,
        )
        assert weighted.item() >= 0.0
        assert weight.item() == pytest.approx(1.5)
        with pytest.raises(TypeError, match="si_return"):
            handoff.to_self_imitation_batch(
                shard_id=shard.shard_id,
                si_return=1e30,  # type: ignore[call-arg]
            )
        with pytest.raises(ValueError, match="durable verdict goal"):
            handoff.to_self_imitation_batch(
                shard_id=wrong_identity_shard.shard_id,
            )

        action_path = tamper_shard.path / (
            "array-"
            f"{hashlib.sha256(SELF_IMITATION_ACTION_ARRAY.encode()).hexdigest()}"
            ".npy"
        )
        with action_path.open("r+b") as file:
            file.seek(-1, 2)
            original = file.read(1)
            file.seek(-1, 2)
            file.write(bytes((original[0] ^ 1,)))
        with pytest.raises(CorruptShardError, match="digest mismatch"):
            handoff.to_self_imitation_batch(shard_id=tamper_shard.shard_id)

        for field_name in ("latents", "goals", "actions", "si_returns"):
            mutated = handoff.to_self_imitation_batch(shard_id=shard.shard_id)
            target = getattr(mutated, field_name)
            with torch.no_grad():
                if field_name == "actions":
                    target[0, -1] = 1.0 - target[0, -1]
                else:
                    target.reshape(-1)[0].add_(0.25)
            with pytest.raises(ValueError, match="tensor content changed"):
                self_imitation_loss(
                    actor,
                    mutated,
                    rl_return=2.5,
                    initial_weight=2.0,
                )

        original_verdict = handoff.verdict
        object.__setattr__(
            handoff,
            "verdict",
            original_verdict.model_copy(update={"goal_id": "g_forged"}),
        )
        try:
            with pytest.raises(ValueError, match="handoff provenance changed"):
                VerifiedSuccessHandoff.require_issued(handoff)
        finally:
            object.__setattr__(handoff, "verdict", original_verdict)

        original_snapshot = handoff._replay_snapshot
        object.__setattr__(handoff, "_replay_snapshot", ())
        try:
            with pytest.raises(ValueError, match="handoff provenance changed"):
                VerifiedSuccessHandoff.require_issued(handoff)
        finally:
            object.__setattr__(handoff, "_replay_snapshot", original_snapshot)

        mutated = handoff.to_self_imitation_batch(shard_id=shard.shard_id)
        original_slice = mutated.replay_slice
        object.__setattr__(
            mutated,
            "replay_slice",
            replace(original_slice, stop=original_slice.stop - 1),
        )
        with pytest.raises(ValueError, match="batch provenance changed"):
            self_imitation_loss(
                actor,
                mutated,
                rl_return=2.5,
                initial_weight=2.0,
            )

        mutated = handoff.to_self_imitation_batch(shard_id=shard.shard_id)
        object.__setattr__(mutated, "_tensor_hashes", ("0" * 64,) * 4)
        with pytest.raises(ValueError, match="batch provenance changed"):
            self_imitation_loss(
                actor,
                mutated,
                rl_return=2.5,
                initial_weight=2.0,
            )
        with pytest.raises(TypeError, match="verified handoff"):
            VerifiedSelfImitationBatch(
                latents=latents,
                goals=goals,
                actions=torch.zeros(3, PAD_ACTION_DIM),
                handoff=handoff,
                si_return=10.0,
            )
        forged_handoff = object.__new__(VerifiedSuccessHandoff)
        with pytest.raises(TypeError, match="durable receipts"):
            VerifiedSuccessHandoff.require_issued(forged_handoff)
        forged_batch = object.__new__(VerifiedSelfImitationBatch)
        with pytest.raises(TypeError, match="issued from verified replay"):
            self_imitation_loss(
                actor,
                forged_batch,
                rl_return=2.5,
                initial_weight=2.0,
            )

        injected = replay.write_shard(
            "late-injected",
            si_arrays,
            seed.episode_meta,
            goal_id=goal.goal_id,
        )
        with pytest.raises(ValueError, match="verified episode snapshot"):
            handoff.to_self_imitation_batch(
                shard_id=injected.shard_id,
            )
        untouched = replay.get_info(injected.shard_id)
        assert not untouched.retention.has_verdict
        assert not untouched.training.verified

        with pytest.raises(TypeError, match="durable receipts"):
            VerifiedSuccessHandoff()
        with pytest.raises(TypeError, match="LedgerRecord"):
            VerifiedSuccessHandoff.admit(
                seed,
                verdict,  # type: ignore[arg-type]
                ledger=ledger,
                archive=archive,
                replay=replay,
            )

        failed_receipt = ledger.append_verdict(
            _verdict(goal, seed.episode_meta.episode_id, result="failed")
        )
        with pytest.raises(ValueError, match="only achieved"):
            VerifiedSuccessHandoff.admit(
                seed,
                failed_receipt,
                ledger=ledger,
                archive=archive,
                replay=replay,
            )
        flipped_receipt = ledger.append_verdict(
            _verdict(goal, seed.episode_meta.episode_id, flips=1)
        )
        with pytest.raises(ValueError, match="flip-unstable"):
            VerifiedSuccessHandoff.admit(
                seed,
                flipped_receipt,
                ledger=ledger,
                archive=archive,
                replay=replay,
            )

        fake_receipt = replace(verdict_receipt, event_id="verdict:not-persisted")
        with pytest.raises(LedgerReceiptError, match="not present"):
            VerifiedSuccessHandoff.admit(
                seed,
                fake_receipt,
                ledger=ledger,
                archive=archive,
                replay=replay,
            )

        forged_meta = seed.episode_meta.model_copy(
            update={"episode_id": "episode_forged"}
        )
        with pytest.raises(TypeError, match="issued by S1SeedRunner"):
            replace(seed, episode_meta=forged_meta)
        with pytest.raises(TypeError, match="issued by S1SeedRunner"):
            type(seed)()
        forged_seed = object.__new__(type(seed))
        with pytest.raises(TypeError, match="issued by S1SeedRunner"):
            VerifiedSuccessHandoff.admit(
                forged_seed,
                verdict_receipt,
                ledger=ledger,
                archive=archive,
                replay=replay,
            )
        original_meta = seed.episode_meta
        for update in (
            {"episode_id": "episode_forged"},
            {"config_hash": "config-forged"},
            {"adapter": "adapter-forged"},
            {"speed_x": 8.0},
            {"save_slot_origin": "anchor_forged"},
        ):
            object.__setattr__(
                seed,
                "episode_meta",
                original_meta.model_copy(update=update),
            )
            try:
                with pytest.raises(ValueError, match="durable lineage"):
                    VerifiedSuccessHandoff.admit(
                        seed,
                        verdict_receipt,
                        ledger=ledger,
                        archive=archive,
                        replay=replay,
                    )
            finally:
                object.__setattr__(seed, "episode_meta", original_meta)

        aborted_goal = _goal("node_abort", goal_id="g_abort")
        ledger.append_goal(aborted_goal)
        with pytest.raises(RuntimeError, match="pilot aborted"):
            runner.run(_FailingPilot(), object(), aborted_goal)
        aborted_records = tuple(
            record
            for record in ledger.records(kind="seed_session")
            if record.payload.goal_ids == (aborted_goal.goal_id,)
        )
        assert len(aborted_records) == 1
        assert aborted_records[0].event_id.startswith("seed_session_start:")


@dataclass
class _RandomSource:
    values: list[float]

    def random(self) -> float:
        return self.values.pop(0)


def test_s2_provenance_is_declared_before_lineage_and_never_per_decision(
    tmp_path: Path,
) -> None:
    goal = _goal("node_hint")
    hint = ContextualControlHint.compile(
        goal,
        MacroCommand(
            stick=(0.0, 1.0),
            hold_ms=200,
            press=("A",),
            hold=(),
            target="visible ledge",
            declared_done=False,
        ),
        MacroCompiler(SM64_CONTROLLER, tick_hz=30),
    )
    mixer = HintBiasMixer(0.25, random_source=_RandomSource([0.0]))
    meta = mixer.prepare_episode_meta(
        episode_id="ep_hint",
        config_hash="config-fixture",
        adapter="sm64",
        speed_x=4.0,
        save_slot_origin=None,
    )
    assert meta.source == "hint_biased"

    with FrontierArchive(tmp_path / "frontier.sqlite") as archive:
        lineage = archive.begin_power_on_episode(meta, run_id="run_hint")
        assert lineage.episode_meta == meta

    actor_action = Action(stick=(-1.0, 0.0), buttons=0, chunk_len=4)
    outside = mixer.mix(
        actor_action,
        hint,
        current_place_node="node_elsewhere",
        current_save_slot=None,
    )
    inside = mixer.mix(
        actor_action,
        hint,
        current_place_node="node_hint",
        current_save_slot=None,
    )
    assert outside.used_hint is False
    assert inside.used_hint is True
    assert not hasattr(outside, "episode_meta")
    assert not hasattr(outside, "source")

    disabled = HintBiasMixer(0.0, random_source=_RandomSource([]))
    ordinary = disabled.prepare_episode_meta(
        episode_id="ep_actor",
        config_hash="config-fixture",
        adapter="sm64",
        speed_x=4.0,
        save_slot_origin=None,
    )
    assert disabled.s2_enabled is False
    assert ordinary.source == "actor"
