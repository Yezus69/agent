"""Typed OpenAI-compatible transport for culture-model requests.

Only HTTP request/response bytes cross this module's external boundary.  The
default implementation uses the Python standard library; tests and embedding
processes can inject an equivalent callable without opening a socket.
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from io import BytesIO
import json
import math
from pathlib import Path
import threading
import time
from types import MappingProxyType
from typing import Generic, Protocol, TypeVar
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import warnings

import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ValidationError
from pydantic.errors import PydanticUserError

from .config import CultureModelSpec, load_culture_model_spec

DEFAULT_MAX_OUTPUT_TOKENS = 1_024
_MAX_REQUEST_BYTES = 16 * 1024 * 1024
_MAX_RESPONSE_BYTES = 16 * 1024 * 1024
_MAX_SERVER_ERROR_CHARS = 1_000
_MAX_RETRY_RESPONSE_CHARS = 4_096
_JSON_MEDIA_TYPE = "application/json"
_PNG_MEDIA_TYPE = "image/png"

ResponseModelT = TypeVar("ResponseModelT", bound=BaseModel)
ImageInput = np.ndarray | Path


class CultureTransportError(RuntimeError):
    """Base class for all culture transport failures."""


class CultureInputError(CultureTransportError, ValueError):
    """A caller supplied an invalid prompt, image, or response type."""


class CultureUnavailableError(CultureTransportError):
    """The configured local model server could not serve the request."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class CultureProtocolError(CultureTransportError):
    """The server response did not follow the chat-completions protocol."""


class CultureOutputError(CultureTransportError):
    """Every allowed model response failed Pydantic validation."""

    def __init__(
        self,
        *,
        attempts: int,
        validation_errors: tuple[str, ...],
        metrics: tuple["CompletionMetrics", ...],
    ) -> None:
        super().__init__(
            f"culture model returned invalid structured output after "
            f"{attempts} attempt(s)"
        )
        self.attempts = attempts
        self.validation_errors = validation_errors
        self.metrics = metrics


@dataclass(frozen=True, slots=True)
class HttpRequest:
    """A complete outbound HTTP request for the injectable boundary."""

    url: str
    headers: Mapping[str, str]
    body: bytes
    timeout_seconds: float


@dataclass(frozen=True, slots=True)
class HttpResponse:
    """The minimum response surface consumed by :class:`CultureClient`."""

    status_code: int
    body: bytes
    headers: Mapping[str, str] = field(default_factory=dict)


class HttpSender(Protocol):
    """Injectable synchronous HTTP boundary."""

    def __call__(self, request: HttpRequest) -> HttpResponse: ...


@dataclass(frozen=True, slots=True)
class CompletionMetrics:
    """Locally measured latency plus untouched server usage/timing metrics."""

    elapsed_seconds: float
    server: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class ModelCompletion(Generic[ResponseModelT]):
    """Validated model output with metrics for every malformed-output retry."""

    value: ResponseModelT
    metrics: tuple[CompletionMetrics, ...]

    @property
    def attempts(self) -> int:
        return len(self.metrics)


def _read_bounded(stream: object) -> bytes:
    reader = getattr(stream, "read", None)
    if not callable(reader):
        raise CultureProtocolError("HTTP response does not expose a byte reader")
    payload = reader(_MAX_RESPONSE_BYTES + 1)
    if not isinstance(payload, bytes):
        raise CultureProtocolError("HTTP response body must be bytes")
    if len(payload) > _MAX_RESPONSE_BYTES:
        raise CultureProtocolError("HTTP response exceeded the 16 MiB limit")
    return payload


def _stdlib_http_sender(request: HttpRequest) -> HttpResponse:
    outbound = Request(
        request.url,
        data=request.body,
        headers=dict(request.headers),
        method="POST",
    )
    try:
        with urlopen(outbound, timeout=request.timeout_seconds) as response:
            status_code = response.getcode()
            body = _read_bounded(response)
            headers = dict(response.headers.items())
    except HTTPError as error:
        try:
            body = _read_bounded(error)
        except (TimeoutError, OSError) as read_error:
            raise CultureUnavailableError(
                f"culture server error response could not be read: {read_error}"
            ) from read_error
        return HttpResponse(
            status_code=error.code,
            body=body,
            headers=dict(error.headers.items()) if error.headers else {},
        )
    except (URLError, TimeoutError, OSError) as error:
        raise CultureUnavailableError(
            f"culture server request failed: {error}"
        ) from error
    if isinstance(status_code, bool) or not isinstance(status_code, int):
        raise CultureProtocolError("HTTP response status must be an integer")
    return HttpResponse(status_code=status_code, body=body, headers=headers)


def _clock_read(clock: Callable[[], float]) -> float:
    try:
        value = clock()
    except Exception as error:
        raise CultureProtocolError(
            f"culture transport clock failed: {error}"
        ) from error
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CultureProtocolError("culture transport clock must return a number")
    reading = float(value)
    if not math.isfinite(reading):
        raise CultureProtocolError("culture transport clock must return a finite value")
    return reading


def _frozen_json(value: object) -> object:
    if isinstance(value, dict):
        return MappingProxyType(
            {str(key): _frozen_json(item) for key, item in value.items()}
        )
    if isinstance(value, list):
        return tuple(_frozen_json(item) for item in value)
    return value


def _response_metrics(
    payload: Mapping[str, object], elapsed: float
) -> CompletionMetrics:
    metrics = {
        key: _frozen_json(payload[key])
        for key in ("usage", "timings")
        if key in payload
    }
    return CompletionMetrics(
        elapsed_seconds=elapsed,
        server=MappingProxyType(metrics),
    )


def _bounded_text(value: str, *, max_chars: int) -> str:
    if len(value) <= max_chars:
        return value
    marker = "\n...[truncated by culture transport]...\n"
    remaining = max_chars - len(marker)
    prefix_length = remaining // 2
    suffix_length = remaining - prefix_length
    return f"{value[:prefix_length]}{marker}{value[-suffix_length:]}"


def _server_error_detail(body: bytes) -> str | None:
    """Return a bounded diagnostic from a local server's error envelope."""

    try:
        payload = json.loads(body)
    except (UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, Mapping):
        return None
    detail: object = payload.get("detail")
    error = payload.get("error")
    if isinstance(error, Mapping):
        message = error.get("message")
        if isinstance(message, str):
            detail = message
    elif isinstance(error, str):
        detail = error
    if not isinstance(detail, str) or not detail.strip():
        return None
    return _bounded_text(detail.strip(), max_chars=_MAX_SERVER_ERROR_CHARS)


def _request_body(payload: Mapping[str, object]) -> bytes:
    try:
        body = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise CultureInputError(
            f"request cannot be encoded as JSON: {error}"
        ) from error
    if len(body) > _MAX_REQUEST_BYTES:
        raise CultureInputError(
            f"culture request exceeded the {_MAX_REQUEST_BYTES:,}-byte encoded limit"
        )
    return body


def _png_bytes(image: ImageInput) -> bytes:
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise CultureInputError(
                "NumPy images must have dtype uint8 and shape [height, width, 3]"
            )
        if image.shape[0] <= 0 or image.shape[1] <= 0:
            raise CultureInputError("NumPy images must have non-empty dimensions")
        rgb = Image.fromarray(np.ascontiguousarray(image), mode="RGB")
    elif isinstance(image, Path):
        try:
            if not image.is_file():
                raise CultureInputError(f"image path is not a file: {image}")
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(image) as opened:
                    opened.load()
                    rgb = opened.convert("RGB")
        except CultureInputError:
            raise
        except (
            OSError,
            ValueError,
            UnidentifiedImageError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ) as error:
            raise CultureInputError(f"cannot read image {image}: {error}") from error
    else:
        raise CultureInputError(
            "images must contain only uint8 RGB NumPy arrays or pathlib.Path values"
        )

    encoded = BytesIO()
    try:
        rgb.save(encoded, format="PNG", optimize=False)
    except OSError as error:
        raise CultureInputError(f"cannot encode image as PNG: {error}") from error
    finally:
        rgb.close()
    return encoded.getvalue()


def _image_data_url(image: ImageInput) -> str:
    payload = base64.b64encode(_png_bytes(image)).decode("ascii")
    return f"data:{_PNG_MEDIA_TYPE};base64,{payload}"


def _image_tuple(images: Sequence[ImageInput]) -> tuple[ImageInput, ...]:
    if isinstance(images, (str, bytes, bytearray, Path, np.ndarray)):
        raise CultureInputError("images must be a sequence of image inputs")
    try:
        return tuple(images)
    except TypeError as error:
        raise CultureInputError("images must be a sequence of image inputs") from error


def _positive_token_limit(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CultureInputError("max_tokens must be a positive integer")
    return value


def _positive_time_budget(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise CultureInputError("time_budget_seconds must be finite and positive")
    return float(value)


def _content_from_response(payload: object) -> tuple[str, Mapping[str, object]]:
    if not isinstance(payload, Mapping):
        raise CultureProtocolError("chat-completions response must be a JSON object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise CultureProtocolError(
            "chat-completions response must contain at least one choice"
        )
    first = choices[0]
    if not isinstance(first, Mapping):
        raise CultureProtocolError("chat-completions choice must be an object")
    message = first.get("message")
    if not isinstance(message, Mapping):
        raise CultureProtocolError("chat-completions choice must contain a message")
    content = message.get("content")
    if not isinstance(content, str):
        raise CultureProtocolError("chat-completions message content must be text")
    return content, payload


class CultureClient:
    """Synchronous, schema-validated client for the configured local VLM."""

    def __init__(
        self,
        spec: CultureModelSpec | None = None,
        *,
        http: HttpSender = _stdlib_http_sender,
        clock: Callable[[], float] = time.monotonic,
        max_in_flight_requests: int | None = None,
    ) -> None:
        selected = load_culture_model_spec() if spec is None else spec
        if not isinstance(selected, CultureModelSpec):
            raise CultureInputError("spec must be a CultureModelSpec")
        if not callable(http):
            raise CultureInputError("http must be callable")
        if not callable(clock):
            raise CultureInputError("clock must be callable")
        if max_in_flight_requests is not None and (
            isinstance(max_in_flight_requests, bool)
            or not isinstance(max_in_flight_requests, int)
            or max_in_flight_requests <= 0
        ):
            raise CultureInputError(
                "max_in_flight_requests must be None or a positive integer"
            )
        self._spec = selected
        self._http = http
        self._clock = clock
        self._max_in_flight_requests = max_in_flight_requests
        self._request_slots = (
            None
            if max_in_flight_requests is None
            else threading.BoundedSemaphore(max_in_flight_requests)
        )

    @property
    def spec(self) -> CultureModelSpec:
        return self._spec

    @property
    def max_in_flight_requests(self) -> int | None:
        """Return the local HTTP capacity bound, if one is enforced."""

        return self._max_in_flight_requests

    def complete_model(
        self,
        images: Sequence[ImageInput],
        prompt: str,
        response_model: type[ResponseModelT],
        *,
        max_tokens: int | None = None,
    ) -> ResponseModelT:
        """Return one validated Pydantic model, retrying only malformed output."""

        return self.complete_model_with_metrics(
            images,
            prompt,
            response_model,
            max_tokens=max_tokens,
        ).value

    def complete_model_with_budget(
        self,
        images: Sequence[ImageInput],
        prompt: str,
        response_model: type[ResponseModelT],
        *,
        time_budget_seconds: float,
        max_tokens: int | None = None,
    ) -> ResponseModelT:
        """Return one model while bounding all HTTP retries by one time budget."""

        return self.complete_model_with_metrics(
            images,
            prompt,
            response_model,
            max_tokens=max_tokens,
            time_budget_seconds=time_budget_seconds,
        ).value

    def complete_model_with_metrics(
        self,
        images: Sequence[ImageInput],
        prompt: str,
        response_model: type[ResponseModelT],
        *,
        max_tokens: int | None = None,
        time_budget_seconds: float | None = None,
    ) -> ModelCompletion[ResponseModelT]:
        """Return validated output and immutable per-attempt response metrics."""

        if not isinstance(prompt, str) or not prompt.strip():
            raise CultureInputError("prompt must be a non-blank string")
        if not isinstance(response_model, type) or not issubclass(
            response_model, BaseModel
        ):
            raise CultureInputError("response_model must be a Pydantic model class")
        token_limit = (
            DEFAULT_MAX_OUTPUT_TOKENS
            if max_tokens is None
            else _positive_token_limit(max_tokens)
        )
        time_budget = (
            None
            if time_budget_seconds is None
            else _positive_time_budget(time_budget_seconds)
        )
        budget_started = _clock_read(self._clock) if time_budget is not None else None
        image_values = _image_tuple(images)
        image_parts = [
            {"type": "image_url", "image_url": {"url": _image_data_url(image)}}
            for image in image_values
        ]
        try:
            schema = response_model.model_json_schema()
        except (PydanticUserError, TypeError, ValueError) as error:
            raise CultureInputError(
                f"response_model does not expose a JSON schema: {error}"
            ) from error

        system_prompt = (
            "Return only one JSON object matching this JSON Schema. Do not use "
            "Markdown fences or explanatory text. Emit only instance fields; "
            "schema keywords such as additionalProperties, properties, required, "
            "and type are constraints, never output keys.\n"
            f"{json.dumps(schema, sort_keys=True, separators=(',', ':'))}"
        )
        base_messages: list[dict[str, object]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt}, *image_parts],
            },
        ]
        messages = base_messages
        metrics: list[CompletionMetrics] = []
        validation_errors: list[str] = []

        for attempt in range(1, self._spec.max_attempts + 1):
            request_payload = {
                "model": self._spec.model_file,
                "messages": messages,
                "max_tokens": token_limit,
                # Fixture verification and controller proposals must be
                # reproducible across identical cold-run pixels.
                "temperature": 0,
                # Thinking-capable llama.cpp templates otherwise spend the bounded
                # budget in ``reasoning_content`` and leave ``content`` empty.
                "reasoning_effort": "none",
                "response_format": {"type": "json_object"},
            }
            body = _request_body(request_payload)
            request_slot_acquired = False
            try:
                if self._request_slots is not None:
                    if time_budget is None or budget_started is None:
                        if not self._request_slots.acquire(
                            timeout=self._spec.request_timeout_seconds
                        ):
                            raise CultureUnavailableError(
                                "culture model call timed out waiting for "
                                "request capacity"
                            )
                        request_slot_acquired = True
                    else:
                        before_capacity = _clock_read(self._clock)
                        if before_capacity < budget_started:
                            raise CultureProtocolError(
                                "culture transport clock moved backwards"
                            )
                        capacity_budget = time_budget - (
                            before_capacity - budget_started
                        )
                        if capacity_budget <= 0.0 or not self._request_slots.acquire(
                            timeout=capacity_budget
                        ):
                            raise CultureUnavailableError(
                                "culture model call exhausted its time budget "
                                "waiting for request capacity"
                            )
                        request_slot_acquired = True

                request_timeout = self._spec.request_timeout_seconds
                if time_budget is not None and budget_started is not None:
                    before_request = _clock_read(self._clock)
                    if before_request < budget_started:
                        raise CultureProtocolError(
                            "culture transport clock moved backwards"
                        )
                    remaining = time_budget - (before_request - budget_started)
                    if remaining <= 0.0:
                        raise CultureUnavailableError(
                            "culture model call exhausted its time budget"
                        )
                    request_timeout = min(request_timeout, remaining)
                request = HttpRequest(
                    url=self._spec.chat_completions_url,
                    headers=MappingProxyType(
                        {
                            "Content-Type": _JSON_MEDIA_TYPE,
                            "Accept": _JSON_MEDIA_TYPE,
                        }
                    ),
                    body=body,
                    timeout_seconds=request_timeout,
                )
                started = _clock_read(self._clock)
                try:
                    response = self._http(request)
                except CultureTransportError:
                    raise
                except Exception as error:
                    raise CultureUnavailableError(
                        f"culture server request failed: {error}"
                    ) from error
                finished = _clock_read(self._clock)
            finally:
                if request_slot_acquired:
                    assert self._request_slots is not None
                    self._request_slots.release()
            if finished < started:
                raise CultureProtocolError("culture transport clock moved backwards")
            if (
                time_budget is not None
                and budget_started is not None
                and finished - budget_started > time_budget
            ):
                raise CultureUnavailableError(
                    "culture model call exceeded its time budget"
                )
            if not isinstance(response, HttpResponse):
                raise CultureProtocolError("HTTP sender must return HttpResponse")
            if isinstance(response.status_code, bool) or not isinstance(
                response.status_code, int
            ):
                raise CultureProtocolError("HTTP response status must be an integer")
            if not isinstance(response.body, bytes):
                raise CultureProtocolError("HTTP response body must be bytes")
            if len(response.body) > _MAX_RESPONSE_BYTES:
                raise CultureProtocolError("HTTP response exceeded the 16 MiB limit")
            if not 200 <= response.status_code < 300:
                detail = _server_error_detail(response.body)
                suffix = "" if detail is None else f": {detail}"
                raise CultureUnavailableError(
                    f"culture server returned HTTP {response.status_code}{suffix}",
                    status_code=response.status_code,
                )
            try:
                decoded = json.loads(response.body)
            except (UnicodeError, json.JSONDecodeError) as error:
                raise CultureProtocolError(
                    f"chat-completions response is not valid JSON: {error}"
                ) from error
            content, envelope = _content_from_response(decoded)
            metrics.append(_response_metrics(envelope, finished - started))
            try:
                value = response_model.model_validate_json(content)
            except (ValidationError, ValueError) as error:
                detail = str(error)
                validation_errors.append(detail)
                if attempt == self._spec.max_attempts:
                    raise CultureOutputError(
                        attempts=attempt,
                        validation_errors=tuple(validation_errors),
                        metrics=tuple(metrics),
                    ) from error
                # Keep one bounded correction turn. Retaining every malformed
                # response makes multimodal retries grow until llama.cpp rejects
                # them for exceeding its context window.
                messages = [
                    *base_messages,
                    {
                        "role": "assistant",
                        "content": _bounded_text(
                            content,
                            max_chars=_MAX_RETRY_RESPONSE_CHARS,
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            "The previous response did not match the required "
                            "schema. Return only a corrected JSON object. "
                            f"Validation error: {detail[:1_000]}"
                        ),
                    },
                ]
                continue
            if time_budget is not None and budget_started is not None:
                completed = _clock_read(self._clock)
                if completed < budget_started:
                    raise CultureProtocolError(
                        "culture transport clock moved backwards"
                    )
                if completed - budget_started > time_budget:
                    raise CultureUnavailableError(
                        "culture model call exceeded its time budget"
                    )
            return ModelCompletion(value=value, metrics=tuple(metrics))

        raise AssertionError("validated max_attempts made the retry loop unreachable")


__all__ = [
    "DEFAULT_MAX_OUTPUT_TOKENS",
    "CompletionMetrics",
    "CultureClient",
    "CultureInputError",
    "CultureOutputError",
    "CultureProtocolError",
    "CultureTransportError",
    "CultureUnavailableError",
    "HttpRequest",
    "HttpResponse",
    "HttpSender",
    "ImageInput",
    "ModelCompletion",
]
