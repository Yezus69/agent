"""Self-imitation from durably verified internally generated successes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from threading import RLock
from typing import TYPE_CHECKING
from weakref import ReferenceType, ref

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from autodidact.contracts import EpisodeMeta, Verdict

from .policy import GOAL_TOKEN_DIM, PAD_ACTION_DIM, STICK_DIM, GoalConditionedActor

if TYPE_CHECKING:
    from autodidact.selfplay.seeding import VerifiedSuccessHandoff
    from autodidact.selfplay.success import VerifiedActorSuccessHandoff


SELF_IMITATION_LATENT_ARRAY = "self_imitation_latent"
SELF_IMITATION_GOAL_ARRAY = "self_imitation_goal"
SELF_IMITATION_ACTION_ARRAY = "self_imitation_action"
SELF_IMITATION_RETURN_ARRAY = "self_imitation_return"
SELF_IMITATION_GOAL_ID_ARRAY = "self_imitation_goal_id_sha256"
_GOAL_ID_DIGEST_BYTES = hashlib.sha256().digest_size


def self_imitation_weight(
    initial_weight: float,
    rl_return: float | Tensor,
    si_return: float | Tensor,
) -> Tensor:
    """Implement ``w0 * clip(1 - RL_return / SI_return, 0, 1)`` exactly."""

    if isinstance(initial_weight, bool) or not isinstance(initial_weight, (int, float)):
        raise TypeError("initial_weight must be a finite nonnegative number")
    scale = float(initial_weight)
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError("initial_weight must be a finite nonnegative number")
    if isinstance(rl_return, Tensor):
        reference = rl_return
    elif isinstance(si_return, Tensor):
        reference = si_return
    else:
        reference = torch.tensor(float(rl_return), dtype=torch.float32)
    current = torch.as_tensor(rl_return, device=reference.device, dtype=reference.dtype)
    target = torch.as_tensor(si_return, device=reference.device, dtype=reference.dtype)
    if not torch.is_floating_point(current) or not torch.is_floating_point(target):
        raise TypeError("return values must be floating point")
    if not bool(torch.isfinite(current).all().item()) or not bool(
        torch.isfinite(target).all().item()
    ):
        raise ValueError("return values must be finite")
    if bool(torch.any(target <= 0.0).item()):
        raise ValueError("si_return must be strictly positive")
    return scale * torch.clamp(1.0 - current / target, min=0.0, max=1.0)


_VERIFIED_BATCH_AUTHORITY_SEAL = object()


class _WeakReferenceableBatch:
    __slots__ = ("__weakref__",)


@dataclass(frozen=True, slots=True)
class SelfImitationReplaySlice:
    """Generation and content identity for one loaded replay interval."""

    replay_root: str
    shard_id: str
    generation_id: str
    manifest_sha256: str
    start: int
    stop: int
    episode_id: str
    goal_id: str
    latent_sha256: str
    goal_sha256: str
    action_sha256: str
    return_sha256: str
    goal_identity_sha256: str


@dataclass(frozen=True, slots=True)
class SelfImitationReferenceEvidence:
    """Exact immutable identity of the fixed actor-collapse probe."""

    reference_id: str
    schema_version: int
    replay_slice: SelfImitationReplaySlice
    selected_indices: tuple[int, ...]
    latent_sha256: str
    goal_sha256: str
    action_sha256: str

    def as_json(self) -> Mapping[str, object]:
        return {
            "action_sha256": self.action_sha256,
            "goal_sha256": self.goal_sha256,
            "latent_sha256": self.latent_sha256,
            "reference_id": self.reference_id,
            "replay_slice": asdict(self.replay_slice),
            "schema_version": self.schema_version,
            "selected_indices": list(self.selected_indices),
        }


@dataclass(frozen=True, slots=True)
class SelfImitationReferenceCohort:
    """Private fixed tensors plus their durable replay provenance."""

    latents: Tensor = field(repr=False, compare=False)
    goals: Tensor = field(repr=False, compare=False)
    actions: Tensor = field(repr=False, compare=False)
    evidence: SelfImitationReferenceEvidence


@dataclass(frozen=True, slots=True)
class _BatchIssuance:
    handoff: "VerifiedSuccessHandoff | VerifiedActorSuccessHandoff"
    replay_slice: SelfImitationReplaySlice
    tensors: tuple[Tensor, Tensor, Tensor, Tensor]
    tensor_hashes: tuple[str, str, str, str]


@dataclass(frozen=True, slots=True, init=False)
class VerifiedSelfImitationBatch(_WeakReferenceableBatch):
    """Transitions issued only from a durable verified-success handoff."""

    latents: Tensor
    goals: Tensor
    actions: Tensor
    si_returns: Tensor
    handoff: "VerifiedSuccessHandoff | VerifiedActorSuccessHandoff"
    replay_slice: SelfImitationReplaySlice
    _issued_replay_slice: SelfImitationReplaySlice = field(
        repr=False,
        compare=False,
    )
    _tensor_hashes: tuple[str, str, str, str] = field(
        repr=False,
        compare=False,
    )
    _authority_token: object = field(repr=False, compare=False)

    def __new__(
        cls,
        *_args: object,
        _seal: object | None = None,
        **_kwargs: object,
    ) -> "VerifiedSelfImitationBatch":
        if _seal is not _VERIFIED_BATCH_AUTHORITY_SEAL:
            raise TypeError(
                "VerifiedSelfImitationBatch values require a verified handoff"
            )
        return object.__new__(cls)

    @classmethod
    def from_verified_replay(
        cls,
        handoff: "VerifiedSuccessHandoff | VerifiedActorSuccessHandoff",
        *,
        shard_id: str,
        start: int = 0,
        stop: int | None = None,
        device: torch.device | str | None = None,
    ) -> "VerifiedSelfImitationBatch":
        """Load an episode-matched immutable replay slice into actor tensors."""

        from autodidact.worldmodel.replay import ProtectionReason

        verified_handoff = _require_verified_handoff(handoff)
        replay, info = verified_handoff.require_replay_shard(shard_id)
        selected_start, selected_stop = _validate_slice_bounds(
            start,
            stop,
            step_count=info.step_count,
        )
        required_arrays = frozenset(
            {
                SELF_IMITATION_LATENT_ARRAY,
                SELF_IMITATION_GOAL_ARRAY,
                SELF_IMITATION_ACTION_ARRAY,
                SELF_IMITATION_RETURN_ARRAY,
                SELF_IMITATION_GOAL_ID_ARRAY,
            }
        )
        if not required_arrays.issubset(info.immutable_array_names):
            missing = sorted(required_arrays - set(info.immutable_array_names))
            raise ValueError(f"verified replay needs immutable SI arrays: {missing!r}")

        with replay.open_sample(info) as opened:
            arrays = opened.arrays
            latents_array = _copy_float_matrix(
                arrays,
                SELF_IMITATION_LATENT_ARRAY,
                step_count=opened.info.step_count,
                start=selected_start,
                stop=selected_stop,
                width=None,
            )
            goals_array = _copy_float_matrix(
                arrays,
                SELF_IMITATION_GOAL_ARRAY,
                step_count=opened.info.step_count,
                start=selected_start,
                stop=selected_stop,
                width=GOAL_TOKEN_DIM,
            )
            actions_array = _copy_float_matrix(
                arrays,
                SELF_IMITATION_ACTION_ARRAY,
                step_count=opened.info.step_count,
                start=selected_start,
                stop=selected_stop,
                width=PAD_ACTION_DIM,
            )
            returns_array = _copy_return_array(
                arrays,
                step_count=opened.info.step_count,
                start=selected_start,
                stop=selected_stop,
            )
            goal_identity_array = _copy_goal_identity_array(
                arrays,
                step_count=opened.info.step_count,
                start=selected_start,
                stop=selected_stop,
            )
        _require_goal_identity(goal_identity_array, verified_handoff.verdict.goal_id)

        latents = torch.from_numpy(latents_array)
        goals = torch.from_numpy(goals_array)
        actions = torch.from_numpy(actions_array)
        si_returns = torch.from_numpy(returns_array)
        if device is not None:
            latents = latents.to(device=device)
            goals = goals.to(device=device)
            actions = actions.to(device=device)
            si_returns = si_returns.to(device=device)
        replay_slice = SelfImitationReplaySlice(
            replay_root=str(replay.root),
            shard_id=info.shard_id,
            generation_id=info.generation_id,
            manifest_sha256=info.manifest_sha256,
            start=selected_start,
            stop=selected_stop,
            episode_id=info.episode_meta.episode_id,
            goal_id=verified_handoff.verdict.goal_id,
            latent_sha256=_array_sha256(latents_array),
            goal_sha256=_array_sha256(goals_array),
            action_sha256=_array_sha256(actions_array),
            return_sha256=_array_sha256(returns_array),
            goal_identity_sha256=_array_sha256(goal_identity_array),
        )
        value = cls.__new__(cls, _seal=_VERIFIED_BATCH_AUTHORITY_SEAL)
        object.__setattr__(value, "latents", latents)
        object.__setattr__(value, "goals", goals)
        object.__setattr__(value, "actions", actions)
        object.__setattr__(value, "si_returns", si_returns)
        object.__setattr__(value, "handoff", verified_handoff)
        object.__setattr__(value, "replay_slice", replay_slice)
        object.__setattr__(value, "_issued_replay_slice", replay_slice)
        tensors = (latents, goals, actions, si_returns)
        tensor_hashes = tuple(_tensor_sha256(item) for item in tensors)
        object.__setattr__(
            value,
            "_tensor_hashes",
            tensor_hashes,
        )
        value._validate()
        # The durable verdict makes this replay retention/training transition
        # authoritative. Both updates are monotone; a retry is idempotent.
        protected = replay.protect(info, ProtectionReason.VERDICT)
        replay.update_training_signals(protected, verified=True)
        object.__setattr__(value, "_authority_token", _VERIFIED_BATCH_AUTHORITY_SEAL)
        _register_batch_issuance(
            value,
            _BatchIssuance(
                handoff=verified_handoff,
                replay_slice=replay_slice,
                tensors=tensors,
                tensor_hashes=tensor_hashes,
            ),
        )
        return value

    @classmethod
    def require_issued(
        cls,
        value: object,
    ) -> "VerifiedSelfImitationBatch":
        _require_batch_issuance(value)
        return value

    @property
    def episode_meta(self) -> EpisodeMeta:
        issuance = _require_batch_issuance(self)
        return issuance.handoff.episode_meta

    @property
    def verdict(self) -> Verdict:
        issuance = _require_batch_issuance(self)
        return issuance.handoff.verdict

    def _validate(self) -> None:
        _validate_tensors(
            self.latents,
            self.goals,
            self.actions,
            self.si_returns,
        )


def _validate_tensors(
    latents: Tensor,
    goals: Tensor,
    actions: Tensor,
    si_returns: Tensor,
) -> None:
    _validate_action_tensors(latents, goals, actions)
    if not isinstance(si_returns, Tensor) or si_returns.ndim != 1:
        raise ValueError("si_returns must have shape [N]")
    if si_returns.shape[0] != latents.shape[0]:
        raise ValueError("self-imitation tensors need one equal, non-empty batch")
    if not torch.is_floating_point(si_returns):
        raise TypeError("self-imitation tensors must be floating point")
    if si_returns.dtype != torch.float32:
        raise TypeError("self-imitation tensors must be float32")
    if si_returns.device != latents.device:
        raise ValueError("self-imitation tensors must share one device")
    if not bool(torch.isfinite(si_returns).all().item()):
        raise ValueError("self-imitation tensors must contain only finite values")
    if bool(torch.any(si_returns <= 0.0).item()):
        raise ValueError("si_returns must be strictly positive")


def _validate_action_tensors(
    latents: Tensor,
    goals: Tensor,
    actions: Tensor,
) -> None:
    if not isinstance(latents, Tensor) or latents.ndim != 2:
        raise ValueError("latents must have shape [N, latent_dim]")
    if (
        not isinstance(goals, Tensor)
        or goals.ndim != 2
        or goals.shape[-1] != GOAL_TOKEN_DIM
    ):
        raise ValueError(f"goals must have shape [N, {GOAL_TOKEN_DIM}]")
    if (
        not isinstance(actions, Tensor)
        or actions.ndim != 2
        or actions.shape[-1] != PAD_ACTION_DIM
    ):
        raise ValueError(f"actions must have shape [N, {PAD_ACTION_DIM}]")
    if not (latents.shape[0] == goals.shape[0] == actions.shape[0] > 0):
        raise ValueError("self-imitation tensors need one equal, non-empty batch")
    if not all(torch.is_floating_point(item) for item in (latents, goals, actions)):
        raise TypeError("self-imitation tensors must be floating point")
    if any(item.dtype != torch.float32 for item in (latents, goals, actions)):
        raise TypeError("self-imitation tensors must be float32")
    if any(item.device != latents.device for item in (goals, actions)):
        raise ValueError("self-imitation tensors must share one device")
    if not all(
        bool(torch.isfinite(item).all().item()) for item in (latents, goals, actions)
    ):
        raise ValueError("self-imitation tensors must contain only finite values")
    if bool(torch.any(actions[..., :STICK_DIM].abs() > 1.0).item()):
        raise ValueError("self-imitation stick targets must be in [-1, 1]")
    buttons = actions[..., STICK_DIM:]
    if not bool(((buttons == 0.0) | (buttons == 1.0)).all().item()):
        raise ValueError("self-imitation button targets must be binary")


_BATCH_ISSUANCE_LOCK = RLock()
_BATCH_ISSUANCES: dict[
    int,
    tuple[ReferenceType[VerifiedSelfImitationBatch], _BatchIssuance],
] = {}


def _register_batch_issuance(
    value: VerifiedSelfImitationBatch,
    issuance: _BatchIssuance,
) -> None:
    identity = id(value)

    def discard(released: ReferenceType[VerifiedSelfImitationBatch]) -> None:
        with _BATCH_ISSUANCE_LOCK:
            current = _BATCH_ISSUANCES.get(identity)
            if current is not None and current[0] is released:
                del _BATCH_ISSUANCES[identity]

    reference = ref(value, discard)
    with _BATCH_ISSUANCE_LOCK:
        _BATCH_ISSUANCES[identity] = (reference, issuance)


def _require_batch_issuance(value: object) -> _BatchIssuance:
    if type(value) is not VerifiedSelfImitationBatch:
        raise TypeError("batch was not issued from verified replay")
    with _BATCH_ISSUANCE_LOCK:
        registered = _BATCH_ISSUANCES.get(id(value))
        if registered is None or registered[0]() is not value:
            raise TypeError("batch was not issued from verified replay")
        issuance = registered[1]
    if (
        value.handoff is not issuance.handoff
        or value.replay_slice is not issuance.replay_slice
        or value._issued_replay_slice is not issuance.replay_slice
        or value._tensor_hashes != issuance.tensor_hashes
        or value._authority_token is not _VERIFIED_BATCH_AUTHORITY_SEAL
        or any(
            actual is not issued
            for actual, issued in zip(
                (value.latents, value.goals, value.actions, value.si_returns),
                issuance.tensors,
                strict=True,
            )
        )
    ):
        raise ValueError("batch provenance changed after replay issuance")
    _require_verified_handoff(issuance.handoff)
    if (
        issuance.replay_slice.episode_id != issuance.handoff.episode_meta.episode_id
        or issuance.replay_slice.goal_id != issuance.handoff.verdict.goal_id
    ):
        raise ValueError("batch replay claim no longer matches its handoff")
    _validate_tensors(*issuance.tensors)
    current_hashes = tuple(_tensor_sha256(item) for item in issuance.tensors)
    if current_hashes != issuance.tensor_hashes:
        raise ValueError("batch tensor content changed after replay issuance")
    return issuance


def _require_verified_handoff(
    value: object,
) -> "VerifiedSuccessHandoff | VerifiedActorSuccessHandoff":
    """Dispatch only to the two sealed durable handoff authorities."""

    from autodidact.selfplay.seeding import VerifiedSuccessHandoff
    from autodidact.selfplay.success import VerifiedActorSuccessHandoff

    if type(value) is VerifiedSuccessHandoff:
        return VerifiedSuccessHandoff.require_issued(value)
    if type(value) is VerifiedActorSuccessHandoff:
        return VerifiedActorSuccessHandoff.require_issued(value)
    raise TypeError("handoff was not issued from durable receipts")


def _copy_issued_training_tensors(
    value: VerifiedSelfImitationBatch,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    issuance = _require_batch_issuance(value)
    copies = tuple(item.detach().clone() for item in issuance.tensors)
    if tuple(_tensor_sha256(item) for item in copies) != issuance.tensor_hashes:
        raise ValueError("batch tensor content changed during learner admission")
    return copies


def copy_verified_self_imitation_reference(
    batch: VerifiedSelfImitationBatch,
    *,
    max_steps: int = 256,
) -> SelfImitationReferenceCohort:
    """Privately copy a bounded, deterministic monitor cohort from verified replay.

    The returned tensors carry no training authority.  They exist so a caller
    can compare one actor against the *same* success states over time instead
    of treating losses from unrelated episodes as a longitudinal trend.
    """

    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps <= 0:
        raise ValueError("max_steps must be a positive integer")
    latents, goals, actions, _returns = _copy_issued_training_tensors(batch)
    step_count = latents.shape[0]
    selected_indices = tuple(range(step_count))
    if step_count > max_steps:
        if max_steps == 1:
            indexes = torch.zeros(1, dtype=torch.long, device=latents.device)
        else:
            indexes = (
                torch.arange(max_steps, dtype=torch.long, device=latents.device)
                * (step_count - 1)
                // (max_steps - 1)
            )
        selected_indices = tuple(int(index) for index in indexes.cpu().tolist())
        latents = latents.index_select(0, indexes)
        goals = goals.index_select(0, indexes)
        actions = actions.index_select(0, indexes)
    evidence_payload = {
        "action_sha256": _tensor_sha256(actions),
        "goal_sha256": _tensor_sha256(goals),
        "latent_sha256": _tensor_sha256(latents),
        "replay_slice": asdict(batch.replay_slice),
        "schema_version": 1,
        "selected_indices": list(selected_indices),
    }
    reference_id = hashlib.sha256(
        json.dumps(
            evidence_payload,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    evidence = SelfImitationReferenceEvidence(
        reference_id=reference_id,
        schema_version=1,
        replay_slice=batch.replay_slice,
        selected_indices=selected_indices,
        latent_sha256=str(evidence_payload["latent_sha256"]),
        goal_sha256=str(evidence_payload["goal_sha256"]),
        action_sha256=str(evidence_payload["action_sha256"]),
    )
    return SelfImitationReferenceCohort(latents, goals, actions, evidence)


def self_imitation_reference_loss(
    actor: GoalConditionedActor,
    latents: Tensor,
    goals: Tensor,
    actions: Tensor,
) -> Tensor:
    """Return unweighted action regression for a fixed diagnostic cohort."""

    if not isinstance(actor, GoalConditionedActor):
        raise TypeError("actor must be a GoalConditionedActor")
    _validate_action_tensors(latents, goals, actions)
    if latents.shape[-1] != actor.latent_dim:
        raise ValueError("self-imitation latent width does not match the actor")
    if goals.shape[-1] != actor.goal_dim:
        raise ValueError("self-imitation goal width does not match the actor")
    distribution = actor(latents, goals)
    stick_target = actions[..., :STICK_DIM].clamp(-1.0, 1.0)
    button_target = actions[..., STICK_DIM:]
    return F.mse_loss(
        torch.tanh(distribution.stick_mean),
        stick_target,
    ) + F.binary_cross_entropy_with_logits(
        distribution.button_logits,
        button_target,
    )


def self_imitation_loss(
    actor: GoalConditionedActor,
    batch: VerifiedSelfImitationBatch,
    *,
    rl_return: float | Tensor,
    initial_weight: float,
) -> tuple[Tensor, Tensor]:
    """Regress the pad policy toward a verified internal success."""

    if not isinstance(actor, GoalConditionedActor):
        raise TypeError("actor must be a GoalConditionedActor")
    latents, goals, actions, si_returns = _copy_issued_training_tensors(batch)
    if latents.shape[-1] != actor.latent_dim:
        raise ValueError("self-imitation latent width does not match the actor")
    if goals.shape[-1] != actor.goal_dim:
        raise ValueError("self-imitation goal width does not match the actor")

    regression = self_imitation_reference_loss(actor, latents, goals, actions)
    weight = self_imitation_weight(
        initial_weight,
        rl_return,
        si_returns,
    ).mean()
    return weight * regression, weight


def _validate_slice_bounds(
    start: object,
    stop: object,
    *,
    step_count: int,
) -> tuple[int, int]:
    if isinstance(start, bool) or not isinstance(start, int):
        raise TypeError("replay slice start must be an integer")
    if stop is None:
        selected_stop = step_count
    elif isinstance(stop, bool) or not isinstance(stop, int):
        raise TypeError("replay slice stop must be an integer or None")
    else:
        selected_stop = stop
    if not 0 <= start < selected_stop <= step_count:
        raise ValueError("replay slice must be non-empty and within the shard")
    return start, selected_stop


def _require_replay_array(
    arrays: Mapping[str, np.ndarray],
    name: str,
    *,
    step_count: int,
) -> np.ndarray:
    if name not in arrays:
        raise ValueError(f"verified replay shard is missing {name!r}")
    raw = arrays[name]
    if not isinstance(raw, np.ndarray) or raw.ndim < 1 or raw.shape[0] != step_count:
        raise ValueError(f"replay array {name!r} must start with the shard step_count")
    return raw


def _copy_float_matrix(
    arrays: Mapping[str, np.ndarray],
    name: str,
    *,
    step_count: int,
    start: int,
    stop: int,
    width: int | None,
) -> np.ndarray:
    raw = _require_replay_array(arrays, name, step_count=step_count)
    if raw.dtype != np.dtype(np.float32):
        raise TypeError(f"replay array {name!r} must be float32")
    if raw.ndim != 2 or raw.shape[1] <= 0:
        raise ValueError(f"replay array {name!r} must have shape [step_count, width]")
    if width is not None and raw.shape[1] != width:
        raise ValueError(f"replay array {name!r} must have width {width}")
    return np.array(raw[start:stop], dtype=np.float32, order="C", copy=True)


def _copy_return_array(
    arrays: Mapping[str, np.ndarray],
    *,
    step_count: int,
    start: int,
    stop: int,
) -> np.ndarray:
    raw = _require_replay_array(
        arrays,
        SELF_IMITATION_RETURN_ARRAY,
        step_count=step_count,
    )
    if raw.dtype != np.dtype(np.float32) or raw.ndim != 1:
        raise TypeError(
            "self-imitation return replay array must be float32[step_count]"
        )
    selected = np.array(raw[start:stop], dtype=np.float32, order="C", copy=True)
    if not np.isfinite(selected).all() or np.any(selected <= 0.0):
        raise ValueError("self-imitation replay returns must be finite and positive")
    return selected


def _copy_goal_identity_array(
    arrays: Mapping[str, np.ndarray],
    *,
    step_count: int,
    start: int,
    stop: int,
) -> np.ndarray:
    raw = _require_replay_array(
        arrays,
        SELF_IMITATION_GOAL_ID_ARRAY,
        step_count=step_count,
    )
    if raw.dtype != np.dtype(np.uint8) or raw.shape != (
        step_count,
        _GOAL_ID_DIGEST_BYTES,
    ):
        raise TypeError("self-imitation goal identity must be uint8[step_count, 32]")
    return np.array(raw[start:stop], dtype=np.uint8, order="C", copy=True)


def self_imitation_goal_identity(goal_id: str, step_count: int) -> np.ndarray:
    """Encode one durable goal identity on every replay step."""

    if (
        not isinstance(goal_id, str)
        or not goal_id
        or goal_id.strip() != goal_id
        or "\x00" in goal_id
    ):
        raise ValueError("goal_id must be a nonblank unpadded string")
    if (
        isinstance(step_count, bool)
        or not isinstance(step_count, int)
        or step_count <= 0
    ):
        raise ValueError("step_count must be a positive integer")
    digest = np.frombuffer(
        hashlib.sha256(goal_id.encode("utf-8")).digest(),
        dtype=np.uint8,
    )
    return np.broadcast_to(digest, (step_count, digest.size)).copy()


def _require_goal_identity(values: np.ndarray, goal_id: str) -> None:
    expected = self_imitation_goal_identity(goal_id, values.shape[0])
    if not np.array_equal(values, expected):
        raise ValueError(
            "self-imitation goal identity does not match the durable verdict goal"
        )


def _array_sha256(array: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(b"\0")
    digest.update(",".join(str(size) for size in array.shape).encode("ascii"))
    digest.update(b"\0")
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _tensor_sha256(tensor: Tensor) -> str:
    array = tensor.detach().to(device="cpu").contiguous().numpy()
    return _array_sha256(array)


__all__ = [
    "SELF_IMITATION_ACTION_ARRAY",
    "SELF_IMITATION_GOAL_ID_ARRAY",
    "SELF_IMITATION_GOAL_ARRAY",
    "SELF_IMITATION_LATENT_ARRAY",
    "SELF_IMITATION_RETURN_ARRAY",
    "SelfImitationReferenceCohort",
    "SelfImitationReferenceEvidence",
    "SelfImitationReplaySlice",
    "VerifiedSelfImitationBatch",
    "copy_verified_self_imitation_reference",
    "self_imitation_goal_identity",
    "self_imitation_loss",
    "self_imitation_reference_loss",
    "self_imitation_weight",
]
