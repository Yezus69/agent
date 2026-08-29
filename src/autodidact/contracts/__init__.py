"""Public AUTODIDACT data contracts.

This package is deliberately dependency-inverted: it imports no application
module. Consumers should import these models rather than define parallel wire
formats in their own work packages.
"""

from .models import (
    PUBLIC_MODELS,
    Action,
    Alarm,
    AlarmAction,
    ContractModel,
    Edge,
    EpisodeMeta,
    EpisodeSource,
    GoalContext,
    GoalPredicate,
    GoalProposer,
    GoalSpec,
    GoalVerification,
    Observation,
    PlaceNode,
    PredicateEvidence,
    PredicateReturn,
    SkillRecord,
    Verdict,
    VerdictEvidence,
    VerdictResult,
    VerdictSource,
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
