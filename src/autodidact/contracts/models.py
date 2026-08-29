"""Strict, closed data contracts shared by AUTODIDACT processes."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    model_validator,
)

from .arrays import (
    AudioI16,
    FLOAT32_MAX,
    FrameHiU8,
    FrameU8,
    GoalEmbeddingF32,
    PlaceEmbeddingF32,
)

NonBlankStr = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
OpaqueStr = Annotated[
    str,
    StringConstraints(min_length=1, pattern=r"^\S(?:.*\S)?$"),
]
NonNegativeInt = Annotated[int, Field(strict=True, ge=0)]
PositiveInt = Annotated[int, Field(strict=True, ge=1)]
Probability = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
NonNegativeFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
PositiveFloat = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
FiniteFloat = Annotated[
    float,
    Field(
        strict=True,
        ge=-FLOAT32_MAX,
        le=FLOAT32_MAX,
        allow_inf_nan=False,
    ),
]
PredicateNote = Annotated[
    str,
    StringConstraints(min_length=1, max_length=512, pattern=r"\S"),
]
StickAxis = Annotated[
    float,
    Field(ge=-FLOAT32_MAX, le=FLOAT32_MAX, allow_inf_nan=False),
]
UInt16 = Annotated[int, Field(strict=True, ge=0, le=0xFFFF)]


def _tuple_from_list(value: object) -> object:
    return tuple(value) if isinstance(value, list) else value


Stick = Annotated[
    tuple[StickAxis, StickAxis],
    BeforeValidator(_tuple_from_list),
]

GoalProposer = Literal["director", "auditor", "frontier"]
VerdictResult = Literal["achieved", "failed", "undecided"]
VerdictSource = Literal["checker", "vlm", "auditor"]
EpisodeSource = Literal["actor", "director_seed", "hint_biased", "eval"]
AlarmAction = Literal["pause_channel", "halt_training", "notify"]


class ContractModel(BaseModel):
    """Base policy for every wire/storage model in this package."""

    model_config = ConfigDict(
        allow_inf_nan=False,
        extra="forbid",
        frozen=True,
        strict=True,
        validate_default=True,
    )


class ArrayContractModel(ContractModel):
    """Contract model permitted to carry explicitly validated NumPy arrays."""

    model_config = ConfigDict(arbitrary_types_allowed=True)


class Observation(ArrayContractModel):
    """The complete and only learner-visible environment observation."""

    frame_u8: FrameU8
    frame_hi_u8: FrameHiU8 | None = None
    audio_i16: AudioI16 | None = None
    t_game_ms: NonNegativeInt


class Action(ContractModel):
    """Universal gamepad action ABI."""

    stick: Stick
    buttons: UInt16
    chunk_len: PositiveInt


class GoalPredicate(ContractModel):
    """Reference to a versioned checker plus JSON-safe checker parameters."""

    checker_id: OpaqueStr
    params: dict[str, JsonValue]


class GoalContext(ContractModel):
    """Where a goal applies and, when available, how to resume there."""

    place_node: OpaqueStr
    save_slot: OpaqueStr | None


class GoalVerification(ContractModel):
    """Evidence window and VLM audit sampling policy for a goal."""

    clip_pre_s: NonNegativeFloat
    clip_post_s: NonNegativeFloat
    vlm_spotcheck_p: Probability


class GoalSpec(ContractModel):
    """A legible objective paired with a machine-checkable predicate."""

    goal_id: OpaqueStr
    text: NonBlankStr
    predicate: GoalPredicate
    difficulty_est: Probability
    proposer: GoalProposer
    context: GoalContext
    verify: GoalVerification


class PredicateEvidence(ContractModel):
    """One checker-local frame supporting a compiled predicate result."""

    frame_index: NonNegativeInt
    note: PredicateNote


class PredicateReturn(ContractModel):
    """Serialized result emitted by a compiled pixel predicate.

    ``step_returns`` has one value per checker input frame. The checker runtime
    owns the input sequence and additionally verifies that the lengths match.
    Frame-local evidence keeps sandboxed checkers independent of episode time;
    the judge maps indices back to observation timestamps when it builds a
    persisted :class:`Verdict`.
    """

    step_returns: Annotated[
        tuple[FiniteFloat, ...],
        Field(min_length=1),
        BeforeValidator(_tuple_from_list),
    ]
    result: VerdictResult
    confidence: Probability
    evidence: Annotated[
        tuple[PredicateEvidence, ...],
        Field(min_length=1, max_length=256),
        BeforeValidator(_tuple_from_list),
    ]

    @model_validator(mode="after")
    def evidence_references_returned_frames(self) -> "PredicateReturn":
        frame_count = len(self.step_returns)
        if any(item.frame_index >= frame_count for item in self.evidence):
            raise ValueError("predicate evidence frame_index is out of range")
        return self


class VerdictEvidence(ContractModel):
    """One timestamped observation supporting a verdict."""

    t_ms: NonNegativeInt
    note: NonBlankStr


class Verdict(ContractModel):
    """Auditable result for one goal attempt."""

    goal_id: OpaqueStr
    episode_id: OpaqueStr
    result: VerdictResult
    confidence: Probability
    source: VerdictSource
    evidence: Annotated[
        tuple[VerdictEvidence, ...],
        Field(min_length=1),
        BeforeValidator(_tuple_from_list),
    ]
    flips: NonNegativeInt


class SkillRecord(ArrayContractModel):
    """Success statistics and goal representation for a learned skill."""

    model_config = ConfigDict(
        json_schema_extra={"x-runtime-invariants": ["n_success <= n"]}
    )

    skill_id: OpaqueStr
    name: NonBlankStr
    goal_embedding: GoalEmbeddingF32
    context_sig: OpaqueStr
    n: NonNegativeInt
    n_success: NonNegativeInt
    dur_ms_p50: NonNegativeInt

    @model_validator(mode="after")
    def successes_do_not_exceed_attempts(self) -> "SkillRecord":
        if self.n_success > self.n:
            raise ValueError("n_success cannot exceed n")
        return self


class PlaceNode(ArrayContractModel):
    """A named visual place in the agent's topological memory."""

    node_id: OpaqueStr
    embedding: PlaceEmbeddingF32
    thumb_ref: OpaqueStr
    name: NonBlankStr
    visits: NonNegativeInt


class Edge(ContractModel):
    """Empirical traversal statistics between two place nodes."""

    model_config = ConfigDict(
        json_schema_extra={"x-runtime-invariants": ["n_success <= n"]}
    )

    src: OpaqueStr
    dst: OpaqueStr
    n: NonNegativeInt
    n_success: NonNegativeInt
    dur_ms_p50: NonNegativeInt

    @model_validator(mode="after")
    def edge_statistics_are_consistent(self) -> "Edge":
        if self.n_success > self.n:
            raise ValueError("n_success cannot exceed n")
        return self


class EpisodeMeta(ContractModel):
    """Mandatory replay provenance; unrecognized sources fail closed."""

    episode_id: OpaqueStr
    source: EpisodeSource
    config_hash: OpaqueStr
    adapter: OpaqueStr
    speed_x: PositiveFloat
    save_slot_origin: OpaqueStr | None


class Alarm(ContractModel):
    """Persistent record of an invariant tripwire and its response."""

    alarm_id: OpaqueStr
    tripwire: OpaqueStr
    severity: OpaqueStr
    detail: NonBlankStr
    action_taken: AlarmAction


PUBLIC_MODELS: tuple[type[ContractModel], ...] = (
    Observation,
    Action,
    GoalSpec,
    PredicateReturn,
    Verdict,
    SkillRecord,
    PlaceNode,
    Edge,
    EpisodeMeta,
    Alarm,
)

__all__ = [
    "Action",
    "Alarm",
    "AlarmAction",
    "ContractModel",
    "Edge",
    "EpisodeMeta",
    "EpisodeSource",
    "GoalContext",
    "GoalPredicate",
    "GoalProposer",
    "GoalSpec",
    "GoalVerification",
    "Observation",
    "PUBLIC_MODELS",
    "PlaceNode",
    "PredicateEvidence",
    "PredicateReturn",
    "SkillRecord",
    "Verdict",
    "VerdictEvidence",
    "VerdictResult",
    "VerdictSource",
]
