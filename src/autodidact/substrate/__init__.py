"""Perception seats with a lazy boundary between act and semantic paths."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "ACT_EMBEDDING_DIM": "act",
    "AUDIO_EMBEDDING_DIM": "act",
    "ActEncoder": "act",
    "ActPathEncoder": "act",
    "AudioEncoder": "act",
    "ActModelSpec": "config",
    "AudioModelSpec": "config",
    "build_act_encoder": "config",
    "build_audio_encoder": "config",
    "load_act_model_spec": "config",
    "load_audio_model_spec": "config",
    "FrameStack": "stack",
    "FrameStackEmptyError": "stack",
    "RetrogradeObservationError": "stack",
    "ReplayFeatureStamper": "stamping",
    "ReplayStampError": "stamping",
    "AsyncSemanticStamper": "semantic",
    "SemanticEncoder": "semantic",
    "SemanticModelSpec": "semantic",
    "load_semantic_model_specs": "semantic",
}


def __getattr__(name: str) -> Any:
    """Load only the selected seat; importing the act path never loads DINO."""

    try:
        module_name = _EXPORTS[name]
    except KeyError as error:
        raise AttributeError(name) from error
    value = getattr(import_module(f".{module_name}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))


__all__ = sorted(_EXPORTS)
