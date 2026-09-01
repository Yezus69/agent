"""Durable admission of actor-produced successes to self-imitation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING
from weakref import ReferenceType, ref

import numpy as np

from autodidact.contracts import EpisodeMeta, GoalSpec, Verdict
from autodidact.memory import LedgerRecord

from ._ledger_receipts import (
    LedgerReceiptSource,
    open_verified_ledger,
    require_durable_receipt,
    require_receipt_source,
)
from .archive import FrontierArchive, ReachabilityLineage

if TYPE_CHECKING:
    import torch

    from autodidact.actor.imitation import VerifiedSelfImitationBatch
    from autodidact.worldmodel.replay import ReplayStore, ShardInfo


_ACTOR_HANDOFF_AUTHORITY_SEAL = object()
_ACTOR_SI_SOURCES = frozenset({"actor", "hint_biased"})


class ActorSuccessReplayDeferred(ValueError):
    """The actor episode replay is still growing and may be retried safely."""


class _WeakReferenceableActorHandoff:
    __slots__ = ("__weakref__",)


@dataclass(frozen=True, slots=True)
class _LedgerLocation:
    database_path: Path


@dataclass(frozen=True, slots=True)
class _ActorHandoffIssuance:
    episode_meta: EpisodeMeta
    verdict: Verdict
    goal: GoalSpec
    lineage: ReachabilityLineage
    goal_receipt: LedgerRecord
    verdict_receipt: LedgerRecord
    ledger: _LedgerLocation
    archive_path: Path
    replay: "ReplayStore"
    replay_snapshot: tuple[tuple[str, str, str], ...]


@dataclass(frozen=True, slots=True, init=False)
class VerifiedActorSuccessHandoff(_WeakReferenceableActorHandoff):
    """Actor or hint-biased outcome proven by durable internal receipts.

    Unlike S1's :class:`VerifiedSuccessHandoff`, this path has no seed-session
    receipt to establish how the episode was produced.  It therefore requires
    one and only one durable frontier lineage for the episode and rejects any
    replay catalog ambiguity before freezing exact shard generations and
    manifest digests.
    """

    episode_meta: EpisodeMeta
    verdict: Verdict
    lineage_id: str
    goal_receipt: LedgerRecord
    verdict_receipt: LedgerRecord
    _replay: "ReplayStore" = field(repr=False, compare=False)
    _replay_snapshot: tuple[tuple[str, str, str], ...] = field(
        repr=False,
        compare=False,
    )
    _authority_token: object = field(repr=False, compare=False)

    def __new__(
        cls,
        *_args: object,
        _seal: object | None = None,
        **_kwargs: object,
    ) -> "VerifiedActorSuccessHandoff":
        if _seal is not _ACTOR_HANDOFF_AUTHORITY_SEAL:
            raise TypeError(
                "VerifiedActorSuccessHandoff values require durable receipts"
            )
        return object.__new__(cls)

    @classmethod
    def admit(
        cls,
        episode_meta: EpisodeMeta,
        goal_receipt: LedgerRecord,
        verdict_receipt: LedgerRecord,
        *,
        ledger: LedgerReceiptSource,
        archive: FrontierArchive,
        replay: "ReplayStore",
    ) -> "VerifiedActorSuccessHandoff":
        """Admit one internally generated successful actor episode."""

        from autodidact.worldmodel.replay import ReplayStore

        if type(episode_meta) is not EpisodeMeta:
            raise TypeError("episode_meta must be the canonical EpisodeMeta")
        if episode_meta.source not in _ACTOR_SI_SOURCES:
            raise ValueError(
                "actor-success admission requires actor or hint_biased provenance"
            )
        if type(archive) is not FrontierArchive:
            raise TypeError("archive must be the configured FrontierArchive")
        if type(replay) is not ReplayStore:
            raise TypeError("replay must be the configured ReplayStore")

        lineage = _require_unique_archive_lineage(archive, episode_meta)
        source = require_receipt_source(ledger)
        with open_verified_ledger(source) as reader:
            durable_goal_receipt, goal = require_durable_receipt(
                reader,
                goal_receipt,
                kind="goal",
                payload_type=GoalSpec,
            )
            durable_verdict_receipt, verdict = require_durable_receipt(
                reader,
                verdict_receipt,
                kind="verdict",
                payload_type=Verdict,
            )
            if verdict.result != "achieved":
                raise ValueError("only achieved actor episodes enter self-imitation")
            if verdict.flips != 0:
                raise ValueError("flip-unstable verdicts cannot enter self-imitation")
            _require_unambiguous_goal(reader.records(kind="goal"), goal)
            _require_stable_latest_verdict(
                reader.records(kind="verdict"),
                durable_verdict_receipt,
                verdict,
            )

        if durable_goal_receipt.sequence >= durable_verdict_receipt.sequence:
            raise ValueError("goal and achieved verdict receipts are out of order")
        if verdict.episode_id != episode_meta.episode_id:
            raise ValueError("verdict and actor provenance must name one episode")
        if verdict.goal_id != goal.goal_id:
            raise ValueError("verdict does not name the durable actor goal")
        replay_snapshot = _verified_replay_snapshot(
            replay,
            episode_meta=episode_meta,
            goal_id=verdict.goal_id,
        )
        value = cls.__new__(cls, _seal=_ACTOR_HANDOFF_AUTHORITY_SEAL)
        object.__setattr__(value, "episode_meta", episode_meta)
        object.__setattr__(value, "verdict", verdict)
        object.__setattr__(value, "lineage_id", lineage.lineage_id)
        object.__setattr__(value, "goal_receipt", durable_goal_receipt)
        object.__setattr__(value, "verdict_receipt", durable_verdict_receipt)
        object.__setattr__(value, "_replay", replay)
        object.__setattr__(value, "_replay_snapshot", replay_snapshot)
        object.__setattr__(value, "_authority_token", _ACTOR_HANDOFF_AUTHORITY_SEAL)
        _register_actor_handoff_issuance(
            value,
            _ActorHandoffIssuance(
                episode_meta=episode_meta,
                verdict=verdict,
                goal=goal,
                lineage=lineage,
                goal_receipt=durable_goal_receipt,
                verdict_receipt=durable_verdict_receipt,
                ledger=_LedgerLocation(source.database_path.resolve(strict=True)),
                archive_path=archive.database_path.resolve(strict=True),
                replay=replay,
                replay_snapshot=replay_snapshot,
            ),
        )
        return value

    @classmethod
    def require_issued(cls, value: object) -> "VerifiedActorSuccessHandoff":
        """Require an authority minted by :meth:`admit`, not just its class."""

        _require_actor_handoff_issuance(value)
        return value

    @property
    def replay_root(self) -> str:
        issuance = _require_actor_handoff_issuance(self)
        return str(issuance.replay.root)

    def require_replay_shard(
        self,
        shard_id: str,
    ) -> tuple["ReplayStore", "ShardInfo"]:
        """Resolve one exact replay generation from the admitted snapshot."""

        issuance = _require_actor_handoff_issuance(self)
        _revalidate_actor_handoff_durability(issuance)
        snapshot = {
            item_shard: (generation, manifest_sha256)
            for item_shard, generation, manifest_sha256 in issuance.replay_snapshot
        }.get(shard_id)
        if snapshot is None:
            raise ValueError(
                "replay shard is not part of the verified actor episode snapshot"
            )
        expected_generation, expected_manifest_sha256 = snapshot
        info = issuance.replay.get_info(shard_id)
        if info.generation_id != expected_generation:
            raise ValueError("verified replay shard generation has changed")
        if info.manifest_sha256 != expected_manifest_sha256:
            raise ValueError("verified replay shard manifest has changed")
        _require_replay_info(
            info,
            episode_meta=issuance.episode_meta,
            goal_id=issuance.verdict.goal_id,
        )
        return issuance.replay, info

    def to_self_imitation_batch(
        self,
        *,
        shard_id: str,
        start: int = 0,
        stop: int | None = None,
        device: "torch.device | str | None" = None,
    ) -> "VerifiedSelfImitationBatch":
        """Load an episode-bound replay interval into the actor SI contract."""

        from autodidact.actor.imitation import VerifiedSelfImitationBatch

        return VerifiedSelfImitationBatch.from_verified_replay(
            self,
            shard_id=shard_id,
            start=start,
            stop=stop,
            device=device,
        )


def _require_unique_archive_lineage(
    archive: FrontierArchive,
    episode_meta: EpisodeMeta,
) -> ReachabilityLineage:
    archive.verify_integrity()
    matching_episode = tuple(
        lineage
        for lineage in archive.lineages()
        if lineage.episode_meta.episode_id == episode_meta.episode_id
    )
    if len(matching_episode) != 1:
        raise ValueError("actor episode must have exactly one durable archive lineage")
    lineage = matching_episode[0]
    if lineage.episode_meta != episode_meta:
        raise ValueError("actor EpisodeMeta does not match its durable archive lineage")
    return lineage


def _require_unambiguous_goal(
    goal_records: tuple[LedgerRecord, ...],
    goal: GoalSpec,
) -> None:
    matching = tuple(
        record
        for record in goal_records
        if isinstance(record.payload, GoalSpec)
        and record.payload.goal_id == goal.goal_id
    )
    if not matching or any(record.payload != goal for record in matching):
        raise ValueError("durable actor goal identity is absent or ambiguous")


def _require_stable_latest_verdict(
    verdict_records: tuple[LedgerRecord, ...],
    receipt: LedgerRecord,
    verdict: Verdict,
) -> None:
    matching = tuple(
        record
        for record in verdict_records
        if isinstance(record.payload, Verdict)
        and record.payload.episode_id == verdict.episode_id
        and record.payload.goal_id == verdict.goal_id
    )
    # Identity, not recency: the nightly auditor legitimately appends its own
    # re-judgments for the same episode while admission runs, so demanding the
    # receipt be the newest verdict poisoned live admission (seventh soak).
    # Disagreement is still fatal to the admission via the stability clause.
    if receipt not in matching:
        raise ValueError("actor verdict receipt is not durable for this episode")
    if any(
        record.payload.result != "achieved" or record.payload.flips != 0
        for record in matching
        if isinstance(record.payload, Verdict)
    ):
        raise ValueError("actor verdict history is flip-unstable")


def _verified_replay_snapshot(
    replay: "ReplayStore",
    *,
    episode_meta: EpisodeMeta,
    goal_id: str,
) -> tuple[tuple[str, str, str], ...]:
    matching_episode = _stable_actor_replay_catalog(
        replay,
        episode_meta=episode_meta,
        goal_id=goal_id,
    )
    if not matching_episode:
        raise ActorSuccessReplayDeferred(
            "verified actor episode has no durable replay shards yet"
        )
    # Runtime admission derives immutable return-labelled shards from the
    # collector originals.  Once those exist, the full catalog must remain
    # frozen for handoff identity, but only the unlabelled collector shards
    # describe the episode boundary.  Direct callers with an already-labelled
    # replay still have to prove the same terminal boundary.
    collector_shards = _collector_boundary_shards(matching_episode)
    _require_terminal_episode(
        replay,
        collector_shards or matching_episode,
    )
    return _catalog_identity(matching_episode)


def _collector_boundary_shards(
    shards: tuple["ShardInfo", ...],
) -> tuple["ShardInfo", ...]:
    from autodidact.actor.imitation import SELF_IMITATION_RETURN_ARRAY

    return tuple(
        info
        for info in shards
        if SELF_IMITATION_RETURN_ARRAY not in info.array_names
    )


def _stable_actor_replay_catalog(
    replay: "ReplayStore",
    *,
    episode_meta: EpisodeMeta,
    goal_id: str,
) -> tuple["ShardInfo", ...]:
    """Open one immutable catalog view and reject an in-flight growth race."""

    first = tuple(
        info
        for info in replay.list_shards()
        if info.episode_meta.episode_id == episode_meta.episode_id
    )
    for info in first:
        _require_replay_info(info, episode_meta=episode_meta, goal_id=goal_id)
        with replay.open_sample(info):
            pass
    second = tuple(
        info
        for info in replay.list_shards()
        if info.episode_meta.episode_id == episode_meta.episode_id
    )
    if _catalog_identity(first) != _catalog_identity(second):
        raise ActorSuccessReplayDeferred(
            "actor replay catalog changed while establishing its episode boundary"
        )
    return first


def _catalog_identity(
    shards: tuple["ShardInfo", ...],
) -> tuple[tuple[str, str, str], ...]:
    return tuple(
        sorted(
            (info.shard_id, info.generation_id, info.manifest_sha256)
            for info in shards
        )
    )


def _require_terminal_episode(
    replay: "ReplayStore",
    shards: tuple["ShardInfo", ...],
) -> None:
    """Require a single durable reset-to-terminal actor episode."""

    from autodidact.worldmodel.sequences import CONTINUE_ARRAY, IS_FIRST_ARRAY

    resets: list[np.ndarray] = []
    continuations: list[np.ndarray] = []
    for info in shards:
        required = {CONTINUE_ARRAY, IS_FIRST_ARRAY}
        if not required <= set(info.immutable_array_names):
            raise ValueError(
                "actor replay lacks immutable continue/is_first episode boundaries"
            )
        with replay.open_sample(info) as opened:
            reset = np.array(opened[IS_FIRST_ARRAY], copy=True)
            continuation = np.array(opened[CONTINUE_ARRAY], copy=True)
        if reset.shape != (info.step_count,) or continuation.shape != (
            info.step_count,
        ):
            raise ValueError("actor replay episode boundary arrays are malformed")
        if not np.isin(reset, (False, True, 0, 1)).all():
            raise ValueError("actor replay reset flags are invalid")
        if not np.isin(continuation, (0.0, 1.0)).all():
            raise ValueError("actor replay continuation labels are invalid")
        resets.append(reset.astype(np.bool_, copy=False))
        continuations.append(continuation.astype(np.float32, copy=False))

    reset_all = np.concatenate(resets)
    continue_all = np.concatenate(continuations)
    if not bool(reset_all[0]) or int(np.count_nonzero(reset_all)) != 1:
        raise ValueError("actor replay is not one complete reset-bounded episode")
    if bool(np.any(continue_all[:-1] != 1.0)):
        raise ValueError("actor replay contains a terminal before its final row")
    if continue_all[-1] != 0.0:
        raise ActorSuccessReplayDeferred(
            "actor replay has not published its durable terminal transition yet"
        )


def _require_replay_info(
    info: "ShardInfo",
    *,
    episode_meta: EpisodeMeta,
    goal_id: str,
) -> None:
    if info.episode_meta != episode_meta:
        raise ValueError(
            "actor replay lineage does not match the durable archive EpisodeMeta"
        )
    if info.episode_meta.source not in _ACTOR_SI_SOURCES:
        raise ValueError("actor replay has an ineligible provenance source")
    if info.goal_id != goal_id:
        raise ValueError(
            "every actor replay shard must bind the durable verdict goal_id"
        )


_ACTOR_HANDOFF_ISSUANCE_LOCK = RLock()
_ACTOR_HANDOFF_ISSUANCES: dict[
    int,
    tuple[ReferenceType[VerifiedActorSuccessHandoff], _ActorHandoffIssuance],
] = {}


def _register_actor_handoff_issuance(
    value: VerifiedActorSuccessHandoff,
    issuance: _ActorHandoffIssuance,
) -> None:
    identity = id(value)

    def discard(released: ReferenceType[VerifiedActorSuccessHandoff]) -> None:
        with _ACTOR_HANDOFF_ISSUANCE_LOCK:
            current = _ACTOR_HANDOFF_ISSUANCES.get(identity)
            if current is not None and current[0] is released:
                del _ACTOR_HANDOFF_ISSUANCES[identity]

    reference = ref(value, discard)
    with _ACTOR_HANDOFF_ISSUANCE_LOCK:
        _ACTOR_HANDOFF_ISSUANCES[identity] = (reference, issuance)


def _require_actor_handoff_issuance(value: object) -> _ActorHandoffIssuance:
    if type(value) is not VerifiedActorSuccessHandoff:
        raise TypeError("actor-success handoff was not issued from durable receipts")
    with _ACTOR_HANDOFF_ISSUANCE_LOCK:
        registered = _ACTOR_HANDOFF_ISSUANCES.get(id(value))
        if registered is None or registered[0]() is not value:
            raise TypeError(
                "actor-success handoff was not issued from durable receipts"
            )
        issuance = registered[1]
    if (
        value.episode_meta != issuance.episode_meta
        or value.verdict != issuance.verdict
        or value.lineage_id != issuance.lineage.lineage_id
        or value.goal_receipt != issuance.goal_receipt
        or value.verdict_receipt != issuance.verdict_receipt
        or value._replay is not issuance.replay
        or value._replay_snapshot != issuance.replay_snapshot
        or value._authority_token is not _ACTOR_HANDOFF_AUTHORITY_SEAL
    ):
        raise ValueError("actor-success handoff provenance changed after issuance")
    return issuance


def _revalidate_actor_handoff_durability(issuance: _ActorHandoffIssuance) -> None:
    with open_verified_ledger(issuance.ledger) as reader:
        require_durable_receipt(
            reader,
            issuance.goal_receipt,
            kind="goal",
            payload_type=GoalSpec,
            expected_payload=issuance.goal,
        )
        require_durable_receipt(
            reader,
            issuance.verdict_receipt,
            kind="verdict",
            payload_type=Verdict,
            expected_payload=issuance.verdict,
        )
        _require_unambiguous_goal(reader.records(kind="goal"), issuance.goal)
        _require_stable_latest_verdict(
            reader.records(kind="verdict"),
            issuance.verdict_receipt,
            issuance.verdict,
        )
    with FrontierArchive(issuance.archive_path) as archive:
        durable_lineage = _require_unique_archive_lineage(
            archive,
            issuance.episode_meta,
        )
    if durable_lineage != issuance.lineage:
        raise ValueError("actor handoff lineage no longer matches the durable archive")
    replay_infos = _stable_actor_replay_catalog(
        issuance.replay,
        episode_meta=issuance.episode_meta,
        goal_id=issuance.verdict.goal_id,
    )
    replay_snapshot = _catalog_identity(replay_infos)
    if replay_snapshot != issuance.replay_snapshot:
        raise ValueError("actor replay snapshot changed after durable admission")
    _require_terminal_episode(
        issuance.replay,
        _collector_boundary_shards(replay_infos) or replay_infos,
    )


__all__ = ["ActorSuccessReplayDeferred", "VerifiedActorSuccessHandoff"]
