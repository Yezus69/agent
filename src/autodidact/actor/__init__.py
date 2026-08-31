"""Goal-conditioned imagination actor and batched P-ACT service."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "ACTION_CHUNK_LEN": "policy",
    "BUTTON_BITS": "policy",
    "EGOCENTRIC_PARAMS_DIM": "policy",
    "GOAL_TOKEN_DIM": "policy",
    "GoalConditionedActor": "policy",
    "GoalToken": "policy",
    "PAD_ACTION_DIM": "policy",
    "PadActionDistribution": "policy",
    "PolicySample": "policy",
    "SKILL_EMBEDDING_DIM": "policy",
    "STICK_DIM": "policy",
    "STYLE_DIM": "policy",
    "TEXT_EMBEDDING_DIM": "policy",
    "action_vectors_to_contracts": "policy",
    "contracts_to_action_vectors": "policy",
    "DEFAULT_VALUE_BINS": "critic",
    "DEFAULT_VALUE_HIGH": "critic",
    "DEFAULT_VALUE_LOW": "critic",
    "TwoHotCritic": "critic",
    "lambda_returns": "critic",
    "symexp": "critic",
    "symlog": "critic",
    "twohot_decode": "critic",
    "twohot_encode": "critic",
    "SELF_IMITATION_ACTION_ARRAY": "imitation",
    "SELF_IMITATION_GOAL_ID_ARRAY": "imitation",
    "SELF_IMITATION_GOAL_ARRAY": "imitation",
    "SELF_IMITATION_LATENT_ARRAY": "imitation",
    "SELF_IMITATION_RETURN_ARRAY": "imitation",
    "SelfImitationReferenceCohort": "imitation",
    "SelfImitationReferenceEvidence": "imitation",
    "SelfImitationReplaySlice": "imitation",
    "VerifiedSelfImitationBatch": "imitation",
    "copy_verified_self_imitation_reference": "imitation",
    "self_imitation_goal_identity": "imitation",
    "self_imitation_loss": "imitation",
    "self_imitation_reference_loss": "imitation",
    "self_imitation_weight": "imitation",
    "DEFAULT_IMAGINATION_HORIZON": "imagination",
    "ImaginedCreditBinder": "imagination",
    "ImaginedRollout": "imagination",
    "ImaginedStep": "imagination",
    "ImaginationDynamics": "imagination",
    "ImaginationLosses": "imagination",
    "ImaginationTrainMetrics": "imagination",
    "ImaginationTrainer": "imagination",
    "WorldModelImaginationDynamics": "imagination",
    "DEFAULT_BATCH_SIZE": "service",
    "LatentBatch": "service",
    "LatentStateStepper": "service",
    "MAX_BATCH_WINDOW_MS": "service",
    "MIN_BATCH_WINDOW_MS": "service",
    "PActBatchHandler": "service",
    "PActPipeline": "service",
    "PActRequest": "service",
    "PActResponse": "service",
    "PActService": "service",
    "PActTrace": "service",
    "WorldModelActStepper": "service",
    "latency_percentile_ms": "service",
    "select_cuda_device_by_name": "service",
    "ACTOR_ARCHITECTURE": "config",
    "ActorConfig": "config",
    "build_actor": "config",
    "build_critic": "config",
    "build_imagination_trainer": "config",
    "load_actor_config": "config",
}


def __getattr__(name: str) -> Any:
    try:
        module_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    value = getattr(import_module(f".{module_name}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))


__all__ = sorted(_EXPORTS)
