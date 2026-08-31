from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from autodidact.actor import (
    GOAL_TOKEN_DIM,
    PAD_ACTION_DIM,
    SELF_IMITATION_ACTION_ARRAY,
    SELF_IMITATION_GOAL_ARRAY,
    SELF_IMITATION_GOAL_ID_ARRAY,
    SELF_IMITATION_LATENT_ARRAY,
    SELF_IMITATION_RETURN_ARRAY,
    self_imitation_goal_identity,
)
from autodidact.contracts import (
    EpisodeMeta,
    GoalContext,
    GoalPredicate,
    GoalSpec,
    GoalVerification,
    Verdict,
    VerdictEvidence,
)
from autodidact.memory import Ledger
from autodidact.selfplay import (
    ActorSuccessReplayDeferred,
    FrontierArchive,
    LedgerReceiptError,
    VerifiedActorSuccessHandoff,
)
from autodidact.worldmodel.replay import ReplayStore
from autodidact.worldmodel.sequences import CONTINUE_ARRAY, IS_FIRST_ARRAY


def _meta(
    episode_id: str,
    *,
    source: str = "actor",
    config_hash: str = "config-fixture",
) -> EpisodeMeta:
    return EpisodeMeta(
        episode_id=episode_id,
        source=source,
        config_hash=config_hash,
        adapter="sm64",
        speed_x=4.0,
        save_slot_origin=None,
    )


def _goal(goal_id: str = "g_actor_success") -> GoalSpec:
    return GoalSpec(
        goal_id=goal_id,
        text="Reach the visible objective",
        predicate=GoalPredicate(checker_id="sm64/reach@v1", params={}),
        difficulty_est=0.5,
        proposer="director",
        context=GoalContext(place_node="node_boot", save_slot=None),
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


def _si_arrays(
    goal_id: str,
    *,
    steps: int = 3,
    is_first: bool = True,
    terminal: bool = True,
) -> dict[str, np.ndarray]:
    actions = np.zeros((steps, PAD_ACTION_DIM), dtype=np.float32)
    actions[:, 0] = np.linspace(-0.5, 0.5, steps, dtype=np.float32)
    return {
        SELF_IMITATION_LATENT_ARRAY: np.ones((steps, 8), dtype=np.float32),
        SELF_IMITATION_GOAL_ARRAY: np.ones((steps, GOAL_TOKEN_DIM), dtype=np.float32),
        SELF_IMITATION_ACTION_ARRAY: actions,
        SELF_IMITATION_RETURN_ARRAY: np.full(steps, 4.0, dtype=np.float32),
        SELF_IMITATION_GOAL_ID_ARRAY: self_imitation_goal_identity(goal_id, steps),
        IS_FIRST_ARRAY: np.array(
            [is_first, *([False] * (steps - 1))],
            dtype=np.bool_,
        ),
        CONTINUE_ARRAY: np.array(
            [1.0] * (steps - 1) + [0.0 if terminal else 1.0],
            dtype=np.float32,
        ),
    }


@pytest.mark.parametrize("source", ["actor", "hint_biased"])
def test_actor_success_handoff_admits_exact_durable_internal_episode(
    tmp_path: Path,
    source: str,
) -> None:
    meta = _meta(f"ep_{source}", source=source)
    goal = _goal(f"g_{source}")
    with (
        FrontierArchive(tmp_path / "frontier.sqlite") as archive,
        Ledger(tmp_path / "ledger.sqlite") as ledger,
    ):
        lineage = archive.begin_power_on_episode(meta, run_id="run_actor")
        goal_receipt = ledger.append_goal(goal)
        replay = ReplayStore(tmp_path / "replay", shard_steps=4)
        shard = replay.write_shard(
            "actor-success",
            _si_arrays(goal.goal_id),
            meta,
            goal_id=goal.goal_id,
        )
        verdict_receipt = ledger.append_verdict(_verdict(goal, meta.episode_id))

        handoff = VerifiedActorSuccessHandoff.admit(
            meta,
            goal_receipt,
            verdict_receipt,
            ledger=ledger,
            archive=archive,
            replay=replay,
        )
        batch = handoff.to_self_imitation_batch(shard_id=shard.shard_id)

        assert handoff.lineage_id == lineage.lineage_id
        assert handoff.goal_receipt == goal_receipt
        assert handoff.verdict_receipt == verdict_receipt
        assert handoff.replay_root == str(replay.root)
        assert batch.handoff is handoff
        assert batch.episode_meta == meta
        assert batch.verdict == verdict_receipt.payload
        assert batch.replay_slice.generation_id == shard.generation_id
        assert batch.replay_slice.manifest_sha256 == shard.manifest_sha256
        retained = replay.get_info(shard.shard_id)
        assert retained.retention.has_verdict
        assert retained.training.verified


def test_actor_success_handoff_defers_until_durable_terminal_tail(
    tmp_path: Path,
) -> None:
    meta = _meta("ep_growing")
    goal = _goal("g_growing")
    with (
        FrontierArchive(tmp_path / "frontier.sqlite") as archive,
        Ledger(tmp_path / "ledger.sqlite") as ledger,
    ):
        archive.begin_power_on_episode(meta, run_id="run_actor")
        goal_receipt = ledger.append_goal(goal)
        replay = ReplayStore(tmp_path / "replay", shard_steps=4)
        replay.write_shard(
            "actor-success-part-0",
            _si_arrays(goal.goal_id, terminal=False),
            meta,
            goal_id=goal.goal_id,
        )
        verdict_receipt = ledger.append_verdict(_verdict(goal, meta.episode_id))

        with pytest.raises(ActorSuccessReplayDeferred, match="terminal transition"):
            VerifiedActorSuccessHandoff.admit(
                meta,
                goal_receipt,
                verdict_receipt,
                ledger=ledger,
                archive=archive,
                replay=replay,
            )

        tail = replay.write_shard(
            "actor-success-part-1",
            _si_arrays(goal.goal_id, steps=2, is_first=False),
            meta,
            goal_id=goal.goal_id,
        )
        handoff = VerifiedActorSuccessHandoff.admit(
            meta,
            goal_receipt,
            verdict_receipt,
            ledger=ledger,
            archive=archive,
            replay=replay,
        )
        assert handoff.to_self_imitation_batch(
            shard_id=tail.shard_id
        ).si_returns.shape == (2,)


@pytest.mark.parametrize("source", ["director_seed", "eval"])
def test_actor_success_handoff_rejects_non_actor_sources(
    tmp_path: Path,
    source: str,
) -> None:
    meta = _meta("ep_wrong_source", source=source)
    goal = _goal()
    with (
        FrontierArchive(tmp_path / "frontier.sqlite") as archive,
        Ledger(tmp_path / "ledger.sqlite") as ledger,
    ):
        goal_receipt = ledger.append_goal(goal)
        verdict_receipt = ledger.append_verdict(_verdict(goal, meta.episode_id))
        replay = ReplayStore(tmp_path / "replay", shard_steps=4)
        with pytest.raises(ValueError, match="actor or hint_biased"):
            VerifiedActorSuccessHandoff.admit(
                meta,
                goal_receipt,
                verdict_receipt,
                ledger=ledger,
                archive=archive,
                replay=replay,
            )


def test_actor_success_handoff_requires_unique_exact_archive_lineage(
    tmp_path: Path,
) -> None:
    meta = _meta("ep_archive")
    goal = _goal()
    with (
        FrontierArchive(tmp_path / "frontier.sqlite") as archive,
        Ledger(tmp_path / "ledger.sqlite") as ledger,
    ):
        archive.begin_power_on_episode(meta, run_id="run_one")
        archive.begin_power_on_episode(meta, run_id="run_two")
        goal_receipt = ledger.append_goal(goal)
        verdict_receipt = ledger.append_verdict(_verdict(goal, meta.episode_id))
        replay = ReplayStore(tmp_path / "replay", shard_steps=4)
        replay.write_shard(
            "actor-success",
            _si_arrays(goal.goal_id),
            meta,
            goal_id=goal.goal_id,
        )
        with pytest.raises(ValueError, match="exactly one durable archive lineage"):
            VerifiedActorSuccessHandoff.admit(
                meta,
                goal_receipt,
                verdict_receipt,
                ledger=ledger,
                archive=archive,
                replay=replay,
            )

    mismatched = _meta("ep_archive_mismatch")
    with (
        FrontierArchive(tmp_path / "mismatch-frontier.sqlite") as archive,
        Ledger(tmp_path / "mismatch-ledger.sqlite") as ledger,
    ):
        archive.begin_power_on_episode(
            mismatched.model_copy(update={"config_hash": "other-config"}),
            run_id="run_mismatch",
        )
        goal_receipt = ledger.append_goal(goal)
        verdict_receipt = ledger.append_verdict(_verdict(goal, mismatched.episode_id))
        replay = ReplayStore(tmp_path / "mismatch-replay", shard_steps=4)
        replay.write_shard(
            "actor-success",
            _si_arrays(goal.goal_id),
            mismatched,
            goal_id=goal.goal_id,
        )
        with pytest.raises(ValueError, match="does not match.*archive lineage"):
            VerifiedActorSuccessHandoff.admit(
                mismatched,
                goal_receipt,
                verdict_receipt,
                ledger=ledger,
                archive=archive,
                replay=replay,
            )


def test_actor_success_handoff_rejects_receipt_and_verdict_forgery(
    tmp_path: Path,
) -> None:
    meta = _meta("ep_receipts")
    goal = _goal()
    with (
        FrontierArchive(tmp_path / "frontier.sqlite") as archive,
        Ledger(tmp_path / "ledger.sqlite") as ledger,
    ):
        archive.begin_power_on_episode(meta, run_id="run_receipts")
        verdict_receipt = ledger.append_verdict(_verdict(goal, meta.episode_id))
        goal_receipt = ledger.append_goal(goal)
        replay = ReplayStore(tmp_path / "replay", shard_steps=4)
        replay.write_shard(
            "actor-success",
            _si_arrays(goal.goal_id),
            meta,
            goal_id=goal.goal_id,
        )
        with pytest.raises(ValueError, match="out of order"):
            VerifiedActorSuccessHandoff.admit(
                meta,
                goal_receipt,
                verdict_receipt,
                ledger=ledger,
                archive=archive,
                replay=replay,
            )

        forged = replace(goal_receipt, event_id="goal:not-durable")
        with pytest.raises(LedgerReceiptError, match="not present"):
            VerifiedActorSuccessHandoff.admit(
                meta,
                forged,
                verdict_receipt,
                ledger=ledger,
                archive=archive,
                replay=replay,
            )


@pytest.mark.parametrize(
    ("result", "flips", "message"),
    [
        ("failed", 0, "only achieved"),
        ("achieved", 1, "flip-unstable"),
    ],
)
def test_actor_success_handoff_requires_achieved_zero_flip_verdict(
    tmp_path: Path,
    result: str,
    flips: int,
    message: str,
) -> None:
    meta = _meta("ep_verdict")
    goal = _goal()
    with (
        FrontierArchive(tmp_path / "frontier.sqlite") as archive,
        Ledger(tmp_path / "ledger.sqlite") as ledger,
    ):
        archive.begin_power_on_episode(meta, run_id="run_verdict")
        goal_receipt = ledger.append_goal(goal)
        replay = ReplayStore(tmp_path / "replay", shard_steps=4)
        replay.write_shard(
            "actor-success",
            _si_arrays(goal.goal_id),
            meta,
            goal_id=goal.goal_id,
        )
        verdict_receipt = ledger.append_verdict(
            _verdict(goal, meta.episode_id, result=result, flips=flips)
        )
        with pytest.raises(ValueError, match=message):
            VerifiedActorSuccessHandoff.admit(
                meta,
                goal_receipt,
                verdict_receipt,
                ledger=ledger,
                archive=archive,
                replay=replay,
            )


def test_actor_success_handoff_binds_exact_goal_in_verdict_and_replay(
    tmp_path: Path,
) -> None:
    meta = _meta("ep_goal")
    goal = _goal()
    wrong_goal = _goal("g_wrong")
    with (
        FrontierArchive(tmp_path / "frontier.sqlite") as archive,
        Ledger(tmp_path / "ledger.sqlite") as ledger,
    ):
        archive.begin_power_on_episode(meta, run_id="run_goal")
        goal_receipt = ledger.append_goal(goal)
        replay = ReplayStore(tmp_path / "replay", shard_steps=4)
        replay.write_shard(
            "actor-success",
            _si_arrays(goal.goal_id),
            meta,
            goal_id=goal.goal_id,
        )
        wrong_verdict_receipt = ledger.append_verdict(
            _verdict(wrong_goal, meta.episode_id)
        )
        with pytest.raises(ValueError, match="durable actor goal"):
            VerifiedActorSuccessHandoff.admit(
                meta,
                goal_receipt,
                wrong_verdict_receipt,
                ledger=ledger,
                archive=archive,
                replay=replay,
            )

    exact_meta = _meta("ep_replay_goal")
    with (
        FrontierArchive(tmp_path / "replay-frontier.sqlite") as archive,
        Ledger(tmp_path / "replay-ledger.sqlite") as ledger,
    ):
        archive.begin_power_on_episode(exact_meta, run_id="run_replay_goal")
        goal_receipt = ledger.append_goal(goal)
        replay = ReplayStore(tmp_path / "wrong-goal-replay", shard_steps=4)
        replay.write_shard(
            "actor-success",
            _si_arrays(goal.goal_id),
            exact_meta,
            goal_id=wrong_goal.goal_id,
        )
        verdict_receipt = ledger.append_verdict(_verdict(goal, exact_meta.episode_id))
        with pytest.raises(ValueError, match="durable verdict goal_id"):
            VerifiedActorSuccessHandoff.admit(
                exact_meta,
                goal_receipt,
                verdict_receipt,
                ledger=ledger,
                archive=archive,
                replay=replay,
            )


def test_actor_success_handoff_rejects_replay_lineage_ambiguity(
    tmp_path: Path,
) -> None:
    meta = _meta("ep_replay")
    goal = _goal()
    with (
        FrontierArchive(tmp_path / "frontier.sqlite") as archive,
        Ledger(tmp_path / "ledger.sqlite") as ledger,
    ):
        archive.begin_power_on_episode(meta, run_id="run_replay")
        goal_receipt = ledger.append_goal(goal)
        verdict_receipt = ledger.append_verdict(_verdict(goal, meta.episode_id))
        replay = ReplayStore(tmp_path / "replay", shard_steps=4)
        replay.write_shard(
            "exact",
            _si_arrays(goal.goal_id),
            meta,
            goal_id=goal.goal_id,
        )
        replay.write_shard(
            "forged-source",
            _si_arrays(goal.goal_id),
            meta.model_copy(update={"source": "hint_biased"}),
            goal_id=goal.goal_id,
        )
        with pytest.raises(ValueError, match="replay lineage"):
            VerifiedActorSuccessHandoff.admit(
                meta,
                goal_receipt,
                verdict_receipt,
                ledger=ledger,
                archive=archive,
                replay=replay,
            )


def test_actor_success_handoff_freezes_replay_and_rechecks_latest_verdict(
    tmp_path: Path,
) -> None:
    meta = _meta("ep_revalidate")
    goal = _goal()
    with (
        FrontierArchive(tmp_path / "frontier.sqlite") as archive,
        Ledger(tmp_path / "ledger.sqlite") as ledger,
    ):
        archive.begin_power_on_episode(meta, run_id="run_revalidate")
        goal_receipt = ledger.append_goal(goal)
        replay = ReplayStore(tmp_path / "replay", shard_steps=4)
        shard = replay.write_shard(
            "actor-success",
            _si_arrays(goal.goal_id),
            meta,
            goal_id=goal.goal_id,
        )
        verdict_receipt = ledger.append_verdict(_verdict(goal, meta.episode_id))
        handoff = VerifiedActorSuccessHandoff.admit(
            meta,
            goal_receipt,
            verdict_receipt,
            ledger=ledger,
            archive=archive,
            replay=replay,
        )

        replay.write_shard(
            "late-injected",
            _si_arrays(goal.goal_id),
            meta,
            goal_id=goal.goal_id,
        )
        with pytest.raises(ValueError, match="snapshot changed"):
            handoff.to_self_imitation_batch(shard_id=shard.shard_id)

        forged = object.__new__(VerifiedActorSuccessHandoff)
        with pytest.raises(TypeError, match="durable receipts"):
            VerifiedActorSuccessHandoff.require_issued(forged)

    stable_meta = _meta("ep_late_verdict")
    with (
        FrontierArchive(tmp_path / "late-frontier.sqlite") as archive,
        Ledger(tmp_path / "late-ledger.sqlite") as ledger,
    ):
        archive.begin_power_on_episode(stable_meta, run_id="run_late_verdict")
        goal_receipt = ledger.append_goal(goal)
        replay = ReplayStore(tmp_path / "late-replay", shard_steps=4)
        shard = replay.write_shard(
            "actor-success",
            _si_arrays(goal.goal_id),
            stable_meta,
            goal_id=goal.goal_id,
        )
        verdict_receipt = ledger.append_verdict(_verdict(goal, stable_meta.episode_id))
        handoff = VerifiedActorSuccessHandoff.admit(
            stable_meta,
            goal_receipt,
            verdict_receipt,
            ledger=ledger,
            archive=archive,
            replay=replay,
        )
        ledger.append_verdict(
            _verdict(goal, stable_meta.episode_id, result="failed", flips=1)
        )
        with pytest.raises(ValueError, match="latest durable verdict"):
            handoff.to_self_imitation_batch(shard_id=shard.shard_id)
