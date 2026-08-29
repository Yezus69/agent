"""Pydantic-compatible NumPy array types used by the public contracts."""

from __future__ import annotations

from functools import partial
from typing import Annotated, Any, TypeAlias

import numpy as np
from pydantic import BeforeValidator, PlainSerializer, WithJsonSchema

ArrayShape = tuple[int | None, ...]
FLOAT32_MAX = float(np.finfo(np.float32).max)


def _shape_description(shape: ArrayShape) -> str:
    return "[" + ", ".join("N" if size is None else str(size) for size in shape) + "]"


def _matches_shape(actual: tuple[int, ...], expected: ArrayShape) -> bool:
    return len(actual) == len(expected) and all(
        wanted is None or got == wanted for got, wanted in zip(actual, expected)
    )


def _array_from_json(value: object, dtype: np.dtype[Any]) -> np.ndarray:
    """Convert an untyped JSON array without silently truncating values."""

    if _contains_boolean(value):
        raise ValueError("array values must be numbers, not booleans")

    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("value must be a rectangular numeric array") from exc

    if array.dtype.kind in {"b", "c", "O", "S", "U", "V"}:
        raise ValueError("array values must be real numbers, not booleans or objects")

    if array.size == 0:
        return array.astype(dtype, copy=False)

    if np.issubdtype(dtype, np.integer):
        if not np.issubdtype(array.dtype, np.integer):
            raise ValueError("array values must be integers")
        limits = np.iinfo(dtype)
        if array.size and (array.min() < limits.min or array.max() > limits.max):
            raise ValueError(
                f"array values must fit {dtype.name} [{limits.min}, {limits.max}]"
            )
    elif not np.issubdtype(array.dtype, np.number):
        raise ValueError("array values must be numeric")

    converted = array.astype(dtype, copy=False)
    if np.issubdtype(dtype, np.floating) and not np.isfinite(converted).all():
        raise ValueError("floating-point array values must be finite")
    return converted


def _contains_boolean(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, (list, tuple)):
        return any(_contains_boolean(item) for item in value)
    return False


def _validate_array(
    value: object,
    *,
    dtype: np.dtype[Any],
    shape: ArrayShape,
) -> np.ndarray:
    if isinstance(value, np.ndarray):
        array = value
        if array.dtype != dtype:
            raise ValueError(
                f"array dtype must be {dtype.name}, got {array.dtype.name}"
            )
        if np.issubdtype(dtype, np.floating) and not np.isfinite(array).all():
            raise ValueError("floating-point array values must be finite")
    elif isinstance(value, (list, tuple)):
        array = _array_from_json(value, dtype)
    else:
        raise ValueError("value must be a NumPy array or JSON array")

    if not _matches_shape(array.shape, shape):
        raise ValueError(
            f"array shape must be {_shape_description(shape)}, got {array.shape}"
        )
    return array


def _serialize_array(value: np.ndarray) -> list[Any]:
    return value.tolist()


def _array_json_schema(dtype: np.dtype[Any], shape: ArrayShape) -> dict[str, Any]:
    if np.issubdtype(dtype, np.integer):
        limits = np.iinfo(dtype)
        schema: dict[str, Any] = {
            "type": "integer",
            "minimum": int(limits.min),
            "maximum": int(limits.max),
        }
    else:
        limits = np.finfo(dtype)
        schema = {
            "type": "number",
            "minimum": -float(limits.max),
            "maximum": float(limits.max),
        }

    for size in reversed(shape):
        schema = {"type": "array", "items": schema}
        if size is not None:
            schema["minItems"] = size
            schema["maxItems"] = size

    schema["x-numpy-dtype"] = dtype.name
    schema["x-numpy-shape"] = list(shape)
    return schema


def _array_type(dtype_name: str, shape: ArrayShape) -> Any:
    dtype = np.dtype(dtype_name)
    schema = _array_json_schema(dtype, shape)
    return Annotated[
        np.ndarray,
        BeforeValidator(partial(_validate_array, dtype=dtype, shape=shape)),
        PlainSerializer(_serialize_array, return_type=list, when_used="json"),
        WithJsonSchema(schema, mode="validation"),
        WithJsonSchema(schema, mode="serialization"),
    ]


FrameU8: TypeAlias = _array_type("uint8", (90, 160, 3))
FrameHiU8: TypeAlias = _array_type("uint8", (360, 640, 3))
AudioI16: TypeAlias = _array_type("int16", (None,))
GoalEmbeddingF32: TypeAlias = _array_type("float32", (256,))
PlaceEmbeddingF32: TypeAlias = _array_type("float32", (384,))

__all__ = [
    "AudioI16",
    "FrameHiU8",
    "FrameU8",
    "FLOAT32_MAX",
    "GoalEmbeddingF32",
    "PlaceEmbeddingF32",
]
