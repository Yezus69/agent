"""Config and transport coverage for the WP-04 culture boundary."""

from __future__ import annotations

import base64
from collections.abc import Mapping
from collections import deque
import copy
from dataclasses import FrozenInstanceError
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
from typing import Annotated, Any
from uuid import uuid4

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError
import pytest
import yaml

from autodidact.contracts import EpisodeMeta, GoalSpec
from autodidact.culture.config import (
    CULTURE_BACKEND,
    CultureConfigurationError,
    load_culture_model_spec,
)
from autodidact.culture.hud_fixture import (
    CAPTURE_CONFIG_NAME,
    CapturedFrame,
    HudAnchor,
    _publish_fixture,
)
from autodidact.culture.macros import SM64_CONTROLLER, macro_command_model
from autodidact.culture.prompts import PromptName, render_prompt
from autodidact.culture.sm64 import build_sm64_menu_pilot, sm64_hud_evidence
from autodidact.culture.transport import (
    CultureClient,
    CultureInputError,
    CultureOutputError,
    CultureProtocolError,
    CultureUnavailableError,
    HttpRequest,
    HttpResponse,
)
from autodidact.device.sm64 import Sm64Fleet
from ci_guards.acceptance import threshold


REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_CONFIG = REPO_ROOT / "configs" / "models.yaml"
RUN_CULTURE_ACCEPTANCE = os.environ.get("AUTODIDACT_CULTURE_ACCEPTANCE") == "1"
RUN_NATIVE_ACCEPTANCE = os.environ.get("AUTODIDACT_NATIVE_ACCEPTANCE") == "1"
HUD_FIXTURE_ENV = "AUTODIDACT_CULTURE_HUD_FIXTURE"
ARTIFACT_DIR_ENV = "AUTODIDACT_CULTURE_ARTIFACT_DIR"
CANONICAL_SM64_FRAME_SHAPES = frozenset({(90, 160, 3), (360, 640, 3)})


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    answer: str


class HudReadout(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    readings: dict[str, int | None]
    evidence: list[str]
    uncertain: list[str]


class VisibleScene(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    in_bob_omb_battlefield: bool
    visible_evidence: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
    ]


class FakeHttp:
    def __init__(self, responses: list[HttpResponse | Exception]) -> None:
        self._responses = deque(responses)
        self.requests: list[HttpRequest] = []

    def __call__(self, request: HttpRequest) -> HttpResponse:
        self.requests.append(request)
        response = self._responses.popleft()
        if isinstance(response, Exception):
            raise response
        return response


class FakeClock:
    def __init__(self, readings: list[float]) -> None:
        self._readings = iter(readings)

    def __call__(self) -> float:
        return next(self._readings)


def _chat_response(
    content: str,
    *,
    prompt_tokens: int = 7,
    predicted_ms: float = 12.5,
) -> HttpResponse:
    payload = {
        "id": "chatcmpl-local",
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 3,
            "total_tokens": prompt_tokens + 3,
        },
        "timings": {"predicted_ms": predicted_ms},
    }
    return HttpResponse(status_code=200, body=json.dumps(payload).encode("utf-8"))


def _config_payload() -> dict[str, Any]:
    loaded = yaml.safe_load(MODEL_CONFIG.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return copy.deepcopy(loaded)


def _write_config(tmp_path: Path, payload: object) -> Path:
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_culture_model_seat_is_exactly_pinned_and_frozen() -> None:
    spec = load_culture_model_spec(MODEL_CONFIG)

    assert spec.backend == CULTURE_BACKEND == "llama_cpp_openai_v1"
    assert spec.model_id == "ggml-org/gemma-4-26b-a4b-it-GGUF"
    assert spec.revision == "bb4531cda34d1ea09d9814959ed4d5833cf2a4c8"
    assert spec.model_file == "gemma-4-26B-A4B-it-Q4_0.gguf"
    assert spec.projector_file == "mmproj-gemma-4-26B-A4B-it-Q8_0.gguf"
    assert spec.local_files_only is True
    assert spec.chat_completions_url == ("http://127.0.0.1:8090/v1/chat/completions")
    assert spec.max_attempts == 3
    with pytest.raises(FrozenInstanceError):
        setattr(spec, "model_file", "replacement.gguf")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("backend", "generic_openai", "backend"),
        ("revision", "main", "pinned 40-character"),
        ("model_file", "models/model.gguf", "GGUF basename"),
        ("projector_file", "projector.gguf", "must start with 'mmproj-'"),
        ("local_files_only", False, "must be true"),
        ("base_url", "https://example.com:8090", "loopback HTTP origin"),
        ("base_url", "http://127.0.0.1:8090/v1", "no path"),
        ("base_url", "http://127.0.0.1:0", "loopback HTTP origin"),
        ("request_timeout_seconds", True, "finite number"),
        ("request_timeout_seconds", 0, "greater than zero"),
        ("max_attempts", 4, "cannot exceed 3"),
        ("max_attempts", 0, "positive integer"),
    ],
)
def test_culture_model_config_rejects_unsafe_or_ambiguous_values(
    tmp_path: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    payload = _config_payload()
    payload["culture"]["vlm"][field] = value

    with pytest.raises(CultureConfigurationError, match=message):
        load_culture_model_spec(_write_config(tmp_path, payload))


def test_culture_model_config_is_closed_and_requires_its_seat(tmp_path: Path) -> None:
    payload = _config_payload()
    payload["culture"]["vlm"]["api_key"] = "must-not-be-here"
    with pytest.raises(CultureConfigurationError, match="unknown key"):
        load_culture_model_spec(_write_config(tmp_path, payload))

    del payload["culture"]["vlm"]
    with pytest.raises(CultureConfigurationError, match="culture.vlm"):
        load_culture_model_spec(_write_config(tmp_path, payload))


def test_transport_encodes_only_pixels_and_preserves_server_metrics(
    tmp_path: Path,
) -> None:
    array_image = np.full((3, 4, 3), (10, 20, 30), dtype=np.uint8)
    path_image = tmp_path / "gray.png"
    Image.new("L", (2, 2), color=40).save(path_image)
    http = FakeHttp([_chat_response('{"answer":"door visible"}')])
    client = CultureClient(
        load_culture_model_spec(MODEL_CONFIG),
        http=http,
        clock=FakeClock([10.0, 10.25]),
    )

    completed = client.complete_model_with_metrics(
        [array_image, path_image],
        "Describe the next visible menu action.",
        Answer,
        max_tokens=64,
    )

    assert completed.value == Answer(answer="door visible")
    assert completed.attempts == 1
    assert completed.metrics[0].elapsed_seconds == pytest.approx(0.25)
    assert completed.metrics[0].server["usage"] == {
        "prompt_tokens": 7,
        "completion_tokens": 3,
        "total_tokens": 10,
    }
    assert completed.metrics[0].server["timings"] == {"predicted_ms": 12.5}
    with pytest.raises(TypeError):
        completed.metrics[0].server["new"] = 1  # type: ignore[index]

    request = http.requests[0]
    assert request.url == "http://127.0.0.1:8090/v1/chat/completions"
    assert request.timeout_seconds == 120.0
    body = json.loads(request.body)
    assert body["model"] == "gemma-4-26B-A4B-it-Q4_0.gguf"
    assert body["max_tokens"] == 64
    assert body["temperature"] == 0
    assert body["reasoning_effort"] == "none"
    assert body["response_format"] == {"type": "json_object"}
    assert "schema keywords such as additionalProperties" in body["messages"][0][
        "content"
    ]
    content = body["messages"][1]["content"]
    assert content[0] == {
        "type": "text",
        "text": "Describe the next visible menu action.",
    }
    assert len(content) == 3
    for image_part in content[1:]:
        data_url = image_part["image_url"]["url"]
        prefix, encoded = data_url.split(",", maxsplit=1)
        assert prefix == "data:image/png;base64"
        with Image.open(BytesIO(base64.b64decode(encoded))) as decoded:
            assert decoded.mode == "RGB"


def test_malformed_model_output_is_corrected_within_three_total_attempts() -> None:
    http = FakeHttp(
        [
            _chat_response("not JSON", prompt_tokens=5),
            _chat_response('{"answer":3}', prompt_tokens=6),
            _chat_response('{"answer":"go left"}', prompt_tokens=7),
        ]
    )
    client = CultureClient(
        load_culture_model_spec(MODEL_CONFIG),
        http=http,
        clock=FakeClock([0.0, 0.1, 1.0, 1.2, 2.0, 2.3]),
    )

    completed = client.complete_model_with_metrics([], "Choose.", Answer)

    assert completed.value.answer == "go left"
    assert completed.attempts == 3
    assert [
        metric.server["usage"]["prompt_tokens"] for metric in completed.metrics
    ] == [
        5,
        6,
        7,
    ]
    messages_per_request = [
        len(json.loads(request.body)["messages"]) for request in http.requests
    ]
    assert messages_per_request == [2, 4, 4]
    final_messages = json.loads(http.requests[-1].body)["messages"]
    assert [message["role"] for message in final_messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert final_messages[2]["content"] == '{"answer":3}'
    assert all(
        json.loads(request.body)["reasoning_effort"] == "none"
        and json.loads(request.body)["response_format"] == {"type": "json_object"}
        for request in http.requests
    )


def test_transport_bounds_retry_echo_without_discarding_both_ends() -> None:
    malformed = "prefix-" + "x" * 8_000 + "-suffix"
    http = FakeHttp(
        [_chat_response(malformed), _chat_response('{"answer":"corrected"}')]
    )
    client = CultureClient(load_culture_model_spec(MODEL_CONFIG), http=http)

    assert client.complete_model([], "Choose.", Answer).answer == "corrected"

    retry_messages = json.loads(http.requests[1].body)["messages"]
    echoed = retry_messages[2]["content"]
    assert len(echoed) == 4_096
    assert echoed.startswith("prefix-")
    assert echoed.endswith("-suffix")
    assert "truncated by culture transport" in echoed


def test_transport_rejects_oversized_encoded_request_before_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    http = FakeHttp([])
    client = CultureClient(load_culture_model_spec(MODEL_CONFIG), http=http)
    monkeypatch.setattr("autodidact.culture.transport._MAX_REQUEST_BYTES", 1)

    with pytest.raises(CultureInputError, match="encoded limit"):
        client.complete_model([], "Choose.", Answer)

    assert http.requests == []


def test_layout_invalid_button_is_corrected_inside_the_transport_retry_window() -> None:
    invalid = {
        "stick": [0, 1],
        "hold_ms": 500,
        "press": ["DANCE"],
        "hold": [],
        "target": "door",
        "declared_done": False,
    }
    corrected = {**invalid, "press": ["A"]}
    http = FakeHttp(
        [
            _chat_response(json.dumps(invalid)),
            _chat_response(json.dumps(corrected)),
        ]
    )
    client = CultureClient(
        load_culture_model_spec(MODEL_CONFIG),
        http=http,
        clock=FakeClock([0.0, 0.1, 1.0, 1.1]),
    )

    response_model = macro_command_model(SM64_CONTROLLER, tick_hz=30)
    completed = client.complete_model_with_metrics([], "Choose.", response_model)

    assert completed.value.press == ("A",)
    assert completed.attempts == 2
    assert len(http.requests) == 2


def test_malformed_model_output_stops_at_configured_attempt_limit() -> None:
    http = FakeHttp([_chat_response("{}") for _ in range(4)])
    client = CultureClient(
        load_culture_model_spec(MODEL_CONFIG),
        http=http,
        clock=FakeClock([float(value) for value in range(6)]),
    )

    with pytest.raises(CultureOutputError) as caught:
        client.complete_model([], "Choose.", Answer)

    assert caught.value.attempts == 3
    assert len(caught.value.validation_errors) == 3
    assert len(caught.value.metrics) == 3
    assert len(http.requests) == 3


@pytest.mark.parametrize(
    ("failure", "status_code"),
    [
        (OSError("connection refused"), None),
        (HttpResponse(status_code=503, body=b"unavailable"), 503),
    ],
)
def test_network_and_server_failures_become_typed_unavailable_errors(
    failure: Exception | HttpResponse,
    status_code: int | None,
) -> None:
    http = FakeHttp([failure])
    client = CultureClient(
        load_culture_model_spec(MODEL_CONFIG),
        http=http,
        clock=FakeClock([1.0, 2.0]),
    )

    with pytest.raises(CultureUnavailableError) as caught:
        client.complete_model([], "Choose.", Answer)

    assert caught.value.status_code == status_code
    assert len(http.requests) == 1


@pytest.mark.parametrize(
    ("body", "detail"),
    [
        (
            {
                "error": {
                    "code": 400,
                    "message": "request (9000 tokens) exceeds context size (8192)",
                    "type": "exceed_context_size_error",
                }
            },
            "request (9000 tokens) exceeds context size (8192)",
        ),
        ({"detail": "Bad Request"}, "Bad Request"),
    ],
)
def test_server_error_envelope_is_preserved_as_bounded_diagnostic(
    body: dict[str, object],
    detail: str,
) -> None:
    http = FakeHttp(
        [HttpResponse(status_code=400, body=json.dumps(body).encode("utf-8"))]
    )
    client = CultureClient(load_culture_model_spec(MODEL_CONFIG), http=http)

    with pytest.raises(CultureUnavailableError, match="HTTP 400") as caught:
        client.complete_model([], "Choose.", Answer)

    assert detail in str(caught.value)
    assert caught.value.status_code == 400


def test_server_error_diagnostic_cannot_grow_with_response_detail() -> None:
    http = FakeHttp(
        [
            HttpResponse(
                status_code=400,
                body=json.dumps({"detail": "x" * 2_000}).encode("utf-8"),
            )
        ]
    )
    client = CultureClient(load_culture_model_spec(MODEL_CONFIG), http=http)

    with pytest.raises(CultureUnavailableError) as caught:
        client.complete_model([], "Choose.", Answer)

    message = str(caught.value)
    assert len(message) < 1_100
    assert "truncated by culture transport" in message


def test_protocol_failures_are_not_mislabeled_as_model_output() -> None:
    http = FakeHttp([HttpResponse(status_code=200, body=b"not-json")])
    client = CultureClient(
        load_culture_model_spec(MODEL_CONFIG),
        http=http,
        clock=FakeClock([1.0, 2.0]),
    )

    with pytest.raises(CultureProtocolError, match="not valid JSON"):
        client.complete_model([], "Choose.", Answer)
    assert len(http.requests) == 1


@pytest.mark.parametrize(
    "images",
    [
        [np.zeros((3, 4, 3), dtype=np.float32)],
        [np.zeros((3, 4), dtype=np.uint8)],
        ["frame.png"],
    ],
)
def test_transport_rejects_non_rgb_array_and_non_path_image_inputs(
    images: list[object],
) -> None:
    client = CultureClient(
        load_culture_model_spec(MODEL_CONFIG),
        http=FakeHttp([]),
    )

    with pytest.raises(CultureInputError):
        client.complete_model(images, "Choose.", Answer)  # type: ignore[arg-type]


def test_transport_rejects_invalid_caller_inputs_before_http() -> None:
    http = FakeHttp([])
    client = CultureClient(load_culture_model_spec(MODEL_CONFIG), http=http)

    with pytest.raises(CultureInputError, match="prompt"):
        client.complete_model([], "  ", Answer)
    with pytest.raises(CultureInputError, match="Pydantic"):
        client.complete_model([], "Choose.", dict)  # type: ignore[arg-type]
    with pytest.raises(CultureInputError, match="max_tokens"):
        client.complete_model([], "Choose.", Answer, max_tokens=True)  # type: ignore[arg-type]
    assert http.requests == []


def _hud_fixture_cases() -> list[tuple[Path, dict[str, int]]]:
    configured = os.environ.get(HUD_FIXTURE_ENV)
    if not configured:
        pytest.fail(
            f"{HUD_FIXTURE_ENV} must point to the self-generated HUD fixture manifest"
        )
    manifest = Path(configured).expanduser().resolve()
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        pytest.fail(f"cannot read HUD fixture manifest {manifest}: {error}")
    if not isinstance(payload, dict) or set(payload) != {"source", "cases"}:
        pytest.fail("HUD fixture manifest must contain only source and cases")
    if payload.get("source") != "self_generated_runtime":
        pytest.fail("HUD fixtures must declare source='self_generated_runtime'")
    raw_cases = payload.get("cases")
    expected_count = int(threshold("culture", "hud_reading_fixture_frames"))
    if not isinstance(raw_cases, list) or len(raw_cases) != expected_count:
        pytest.fail(f"HUD fixture manifest must contain exactly {expected_count} cases")

    root = manifest.parent
    cases: list[tuple[Path, dict[str, int]]] = []
    seen_paths: set[Path] = set()
    seen_pixels: set[str] = set()
    seen_frame_references: set[tuple[str, int]] = set()
    star_counts: set[int] = set()
    coin_counts: set[int] = set()
    for index, raw_case in enumerate(raw_cases):
        if not isinstance(raw_case, dict) or set(raw_case) != {
            "image",
            "image_sha256",
            "expected",
            "episode_meta",
            "frame_index",
            "t_game_ms",
        }:
            pytest.fail(f"HUD fixture case {index} has an invalid shape")
        relative = raw_case["image"]
        claimed_image_hash = raw_case["image_sha256"]
        expected = raw_case["expected"]
        if not isinstance(relative, str) or not relative.strip():
            pytest.fail(f"HUD fixture case {index} needs a relative image path")
        image = (root / relative).resolve()
        if not image.is_relative_to(root) or not image.is_file():
            pytest.fail(f"HUD fixture case {index} escapes or lacks its image file")
        if not isinstance(expected, dict) or set(expected) != {
            "star_count",
            "coin_count",
        }:
            pytest.fail(
                f"HUD fixture case {index} must label star_count and coin_count"
            )
        if image in seen_paths:
            pytest.fail(f"HUD fixture case {index} reuses image path {relative!r}")
        seen_paths.add(image)
        if (
            not isinstance(claimed_image_hash, str)
            or len(claimed_image_hash) != 64
            or any(
                character not in "0123456789abcdef" for character in claimed_image_hash
            )
        ):
            pytest.fail(f"HUD fixture case {index} needs a lowercase image_sha256")
        try:
            actual_image_hash = hashlib.sha256(image.read_bytes()).hexdigest()
        except OSError as error:
            pytest.fail(f"HUD fixture case {index} image cannot be hashed: {error}")
        if actual_image_hash != claimed_image_hash:
            pytest.fail(f"HUD fixture case {index} image_sha256 does not match")

        try:
            episode_meta = EpisodeMeta.model_validate(raw_case["episode_meta"])
        except ValidationError as error:
            pytest.fail(f"HUD fixture case {index} has invalid EpisodeMeta: {error}")
        if "sm64" not in episode_meta.adapter.lower():
            pytest.fail(f"HUD fixture case {index} must reference an SM64 adapter")
        if len(episode_meta.config_hash) != 64 or any(
            character not in "0123456789abcdef"
            for character in episode_meta.config_hash
        ):
            pytest.fail(f"HUD fixture case {index} needs a SHA-256 config_hash")
        frame_index = raw_case["frame_index"]
        t_game_ms = raw_case["t_game_ms"]
        if (
            isinstance(frame_index, bool)
            or not isinstance(frame_index, int)
            or frame_index < 0
        ):
            pytest.fail(f"HUD fixture case {index} has an invalid frame_index")
        if (
            isinstance(t_game_ms, bool)
            or not isinstance(t_game_ms, int)
            or t_game_ms < 0
        ):
            pytest.fail(f"HUD fixture case {index} has an invalid t_game_ms")
        frame_reference = (episode_meta.episode_id, frame_index)
        if frame_reference in seen_frame_references:
            pytest.fail(f"HUD fixture case {index} reuses an episode frame reference")
        seen_frame_references.add(frame_reference)

        try:
            with Image.open(image) as opened:
                with opened.convert("RGB") as converted:
                    rgb = np.array(converted, dtype=np.uint8, copy=True)
        except (OSError, ValueError) as error:
            pytest.fail(f"HUD fixture case {index} image cannot be decoded: {error}")
        if rgb.shape not in CANONICAL_SM64_FRAME_SHAPES:
            pytest.fail(
                f"HUD fixture case {index} must use a canonical SM64 frame shape"
            )
        if int(np.ptp(rgb)) <= 1:
            pytest.fail(f"HUD fixture case {index} is visually degenerate")
        pixel_digest = hashlib.sha256(
            f"{rgb.shape}".encode("ascii") + rgb.tobytes()
        ).hexdigest()
        if pixel_digest in seen_pixels:
            pytest.fail(f"HUD fixture case {index} duplicates another frame's pixels")
        seen_pixels.add(pixel_digest)
        readings: dict[str, int] = {}
        for field, value in expected.items():
            if (
                not isinstance(field, str)
                or not field.strip()
                or isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                pytest.fail(f"HUD fixture case {index} has an invalid reading")
            readings[field] = value
        if readings["star_count"] > 120 or readings["coin_count"] > 999:
            pytest.fail(f"HUD fixture case {index} has an out-of-range HUD reading")
        star_counts.add(readings["star_count"])
        coin_counts.add(readings["coin_count"])
        cases.append((image, readings))
    if len(star_counts) < 2 or len(coin_counts) < 2:
        pytest.fail("HUD fixtures must vary both star_count and coin_count labels")
    return cases


def _write_valid_hud_fixture(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    case_count = int(threshold("culture", "hud_reading_fixture_frames"))
    config_hash = hashlib.sha256(b"culture-fixture-test-config").hexdigest()
    rows, columns = np.indices((90, 160), dtype=np.uint16)
    cases: list[dict[str, object]] = []
    for index in range(case_count):
        image = tmp_path / f"hud-{index:02d}.png"
        pixels = np.stack(
            (
                (columns + index) % 256,
                (rows * 2 + index) % 256,
                (rows + columns + index) % 256,
            ),
            axis=-1,
        ).astype(np.uint8)
        Image.fromarray(pixels).save(image)
        cases.append(
            {
                "image": image.name,
                "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                "expected": {
                    "star_count": index % 2,
                    "coin_count": index,
                },
                "episode_meta": {
                    "episode_id": "culture-fixture-test",
                    "source": "director_seed",
                    "config_hash": config_hash,
                    "adapter": "sm64-native",
                    "speed_x": 1.0,
                    "save_slot_origin": None,
                },
                "frame_index": index,
                "t_game_ms": index * 34,
            }
        )
    payload: dict[str, object] = {
        "source": "self_generated_runtime",
        "cases": cases,
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    return manifest, payload


def test_hud_fixture_manifest_requires_distinct_labeled_runtime_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, payload = _write_valid_hud_fixture(tmp_path)
    monkeypatch.setenv(HUD_FIXTURE_ENV, str(manifest))

    loaded = _hud_fixture_cases()
    cases = payload["cases"]
    assert isinstance(cases, list)
    assert len(loaded) == len(cases)
    assert loaded[0][1] == {"star_count": 0, "coin_count": 0}

    second_case = cases[1]
    assert isinstance(second_case, dict)
    second_case["image"] = "duplicate.png"
    with Image.open(tmp_path / "hud-00.png") as duplicate_source:
        duplicate_source.save(tmp_path / "duplicate.png")
    second_case["image_sha256"] = hashlib.sha256(
        (tmp_path / "duplicate.png").read_bytes()
    ).hexdigest()
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(pytest.fail.Exception, match="duplicates another frame"):
        _hud_fixture_cases()


def test_hud_fixture_manifest_requires_exact_star_and_coin_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, payload = _write_valid_hud_fixture(tmp_path)
    monkeypatch.setenv(HUD_FIXTURE_ENV, str(manifest))
    cases = payload["cases"]
    assert isinstance(cases, list)
    first_case = cases[0]
    assert isinstance(first_case, dict)
    first_case["expected"] = {"stars": 0, "coins": 0}
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(pytest.fail.Exception, match="star_count and coin_count"):
        _hud_fixture_cases()


def test_hud_fixture_manifest_binds_canonical_pixels_to_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, payload = _write_valid_hud_fixture(tmp_path)
    monkeypatch.setenv(HUD_FIXTURE_ENV, str(manifest))
    cases = payload["cases"]
    assert isinstance(cases, list)
    first_case = cases[0]
    assert isinstance(first_case, dict)
    image = tmp_path / str(first_case["image"])
    Image.fromarray(np.zeros((2, 3, 3), dtype=np.uint8)).save(image)
    first_case["image_sha256"] = hashlib.sha256(image.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(pytest.fail.Exception, match="canonical SM64 frame shape"):
        _hud_fixture_cases()

    Image.fromarray(np.zeros((90, 160, 3), dtype=np.uint8)).save(image)
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(pytest.fail.Exception, match="image_sha256 does not match"):
        _hud_fixture_cases()


def test_hud_fixture_publisher_emits_the_live_manifest_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    rows, columns = np.indices((360, 640), dtype=np.uint16)
    anchors = (
        HudAnchor("fresh_bob", 0, 0, "slot-zero", 7),
        HudAnchor("one_yellow_coin", 0, 1, "slot-coin", 7),
        HudAnchor("one_star_bob", 1, 0, "slot-star", 6),
    )
    captures: list[CapturedFrame] = []
    index = 0
    for anchor in anchors:
        for branch_index in range(anchor.case_count):
            pixels = np.stack(
                (
                    (columns + index * 7) % 256,
                    (rows * 2 + index * 11) % 256,
                    (rows + columns + index * 13) % 256,
                ),
                axis=-1,
            ).astype(np.uint8)
            captures.append(
                CapturedFrame(
                    anchor=anchor,
                    pixels=pixels,
                    t_game_ms=10_000 + index * 1_000,
                    branch_index=branch_index,
                )
            )
            index += 1

    manifest = _publish_fixture(
        staging,
        captures,
        run_id="publisher-test",
        speed_x=1.0,
        config_bytes=b'{"pixels_only":true}\n',
    )
    monkeypatch.setenv(HUD_FIXTURE_ENV, str(manifest))

    loaded = _hud_fixture_cases()

    assert len(loaded) == 20
    assert {tuple(sorted(expected.items())) for _image, expected in loaded} == {
        (("coin_count", 0), ("star_count", 0)),
        (("coin_count", 1), ("star_count", 0)),
        (("coin_count", 0), ("star_count", 1)),
    }
    assert (staging / CAPTURE_CONFIG_NAME).read_bytes() == b'{"pixels_only":true}\n'


@pytest.mark.parametrize("shape", [(90, 160, 3), (360, 640, 3)])
def test_sm64_hud_evidence_uses_owned_crops_from_the_canonical_frame(
    shape: tuple[int, int, int],
) -> None:
    pixels = np.arange(np.prod(shape), dtype=np.uint32).reshape(shape).astype(np.uint8)

    full, coin, star = sm64_hud_evidence(
        pixels, ["star_count", "coin_count"]
    )

    height, width, _channels = shape
    assert full.shape == shape
    assert coin.shape == (height // 4, width // 4, 3)
    assert star.shape == (height // 4, width // 4, 3)
    assert not np.shares_memory(full, pixels)
    assert not np.shares_memory(coin, full)
    assert not np.shares_memory(star, full)
    assert all(not image.flags.writeable for image in (full, coin, star))
    np.testing.assert_array_equal(coin, pixels[: height // 4, width // 2 : 3 * width // 4])
    np.testing.assert_array_equal(star, pixels[: height // 4, 3 * width // 4 :])


def _hud_prompt(
    fields: list[str],
    *,
    frame_label: str,
    include_crops: bool = True,
) -> str:
    crop_order = [
        field for field in ("coin_count", "star_count") if field in fields
    ]
    frame_context = frame_label
    if include_crops:
        frame_context = (
            f"{frame_label}. The first image is the complete framebuffer. Its "
            "following images are pixel-only close-ups cropped from that exact "
            "frame, in this order: "
            f"{json.dumps(crop_order, separators=(',', ':'))}"
        )
    return render_prompt(
        PromptName.HUD_READING,
        requested_fields=json.dumps(fields, separators=(",", ":")),
        frame_context=frame_context,
    )


def _positive_timing(timings: Mapping[str, object], name: str) -> float:
    value = timings.get(name)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        pytest.fail(f"culture server timings need positive finite {name!r}")
    return float(value)


@pytest.mark.parametrize("value", [0.0, -1.0, math.inf, math.nan, True, "40"])
def test_positive_timing_rejects_vacuous_server_metrics(value: object) -> None:
    with pytest.raises(pytest.fail.Exception, match="positive finite"):
        _positive_timing({"metric": value}, "metric")


def test_visible_scene_requires_nonblank_evidence() -> None:
    with pytest.raises(ValidationError):
        VisibleScene(in_bob_omb_battlefield=True, visible_evidence="   ")


def _acceptance_artifact_root() -> Path:
    configured = os.environ.get(ARTIFACT_DIR_ENV)
    if not configured:
        pytest.fail(f"{ARTIFACT_DIR_ENV} must name a durable artifact directory")
    root = Path(configured).expanduser().resolve()
    if not root.is_dir():
        pytest.fail(f"{ARTIFACT_DIR_ENV} is not an existing directory: {root}")
    return root


def _write_acceptance_evidence(path: Path, payload: Mapping[str, object]) -> None:
    try:
        path.write_text(
            json.dumps(payload, allow_nan=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    except (OSError, TypeError, ValueError) as error:
        pytest.fail(f"cannot persist culture acceptance evidence: {error}")


@pytest.mark.skipif(
    not RUN_CULTURE_ACCEPTANCE,
    reason="set AUTODIDACT_CULTURE_ACCEPTANCE=1 for live VLM capability tests",
)
def test_live_culture_decode_and_image_prefill_acceptance() -> None:
    image, expected = _hud_fixture_cases()[0]
    prompt = _hud_prompt(
        sorted(expected),
        frame_label="one complete labeled SM64 framebuffer",
        include_crops=False,
    )
    client = CultureClient()

    # Warm model allocation and the image projector before measuring the pin.
    client.complete_model([image], prompt, HudReadout, max_tokens=128)
    completion = client.complete_model_with_metrics(
        [image], prompt, HudReadout, max_tokens=128
    )
    timings = completion.metrics[-1].server.get("timings")
    if not isinstance(timings, Mapping):
        pytest.fail("culture server did not return llama.cpp timings")
    predicted_rate = timings.get("predicted_per_second")
    if isinstance(predicted_rate, bool) or not isinstance(predicted_rate, (int, float)):
        predicted_n = _positive_timing(timings, "predicted_n")
        predicted_ms = _positive_timing(timings, "predicted_ms")
        decode_tokens_per_second = predicted_n * 1_000.0 / predicted_ms
    else:
        decode_tokens_per_second = _positive_timing(timings, "predicted_per_second")
    image_prefill_seconds = _positive_timing(timings, "prompt_ms") / 1_000.0

    minimum_decode = threshold("culture", "min_decode_tokens_per_second")
    maximum_prefill = threshold("culture", "image_prefill_max_seconds")
    print(
        "culture capability: "
        f"decode={decode_tokens_per_second:.1f} tok/s, "
        f"image prefill={image_prefill_seconds:.3f} s"
    )
    assert decode_tokens_per_second >= minimum_decode
    assert image_prefill_seconds <= maximum_prefill


@pytest.mark.skipif(
    not RUN_CULTURE_ACCEPTANCE,
    reason="set AUTODIDACT_CULTURE_ACCEPTANCE=1 for live VLM capability tests",
)
def test_live_culture_hud_reading_acceptance() -> None:
    cases = _hud_fixture_cases()
    client = CultureClient()
    correct_frames = 0
    for index, (image, expected) in enumerate(cases):
        try:
            with Image.open(image) as opened:
                frame = np.array(opened.convert("RGB"), dtype=np.uint8, copy=True)
        except (OSError, ValueError) as error:
            pytest.fail(f"HUD fixture case {index} image cannot be decoded: {error}")
        response = client.complete_model(
            sm64_hud_evidence(frame, sorted(expected)),
            _hud_prompt(sorted(expected), frame_label=f"labeled frame {index}"),
            HudReadout,
            max_tokens=192,
        )
        if all(
            response.readings.get(field) == value for field, value in expected.items()
        ):
            correct_frames += 1

    accuracy = correct_frames / len(cases)
    minimum_accuracy = threshold("culture", "hud_reading_min_accuracy")
    print(f"HUD reading accuracy: {correct_frames}/{len(cases)} = {accuracy:.3f}")
    assert accuracy >= minimum_accuracy


@pytest.mark.skipif(
    not RUN_CULTURE_ACCEPTANCE,
    reason="set AUTODIDACT_CULTURE_ACCEPTANCE=1 for live VLM capability tests",
)
def test_live_culture_goal_spec_validity_acceptance() -> None:
    image, _expected = _hud_fixture_cases()[0]
    prompt = render_prompt(
        PromptName.GOAL_PROPOSER,
        frontier_context="One current pixel observation from the active frontier.",
        skill_statistics="No established skill exceeds the frontier band.",
        place_context="Use a visible place_node named acceptance_place; no save slot.",
        goal_spec_schema=json.dumps(
            GoalSpec.model_json_schema(), sort_keys=True, separators=(",", ":")
        ),
    )
    proposals = int(threshold("culture", "goal_spec_proposals"))
    client = CultureClient()
    valid = 0
    for _ in range(proposals):
        try:
            client.complete_model([image], prompt, GoalSpec, max_tokens=512)
        except CultureOutputError:
            continue
        valid += 1

    valid_rate = valid / proposals
    minimum_rate = threshold("culture", "goal_spec_min_valid_rate")
    print(f"GoalSpec validity: {valid}/{proposals} = {valid_rate:.3f}")
    assert valid_rate >= minimum_rate


@pytest.mark.skipif(
    not (RUN_CULTURE_ACCEPTANCE and RUN_NATIVE_ACCEPTANCE),
    reason=(
        "set AUTODIDACT_CULTURE_ACCEPTANCE=1 and "
        "AUTODIDACT_NATIVE_ACCEPTANCE=1 for live Menu Pilot acceptance"
    ),
)
def test_live_sm64_menu_pilot_acceptance(tmp_path: Path) -> None:
    max_seconds = int(threshold("culture", "menu_pilot_max_sim_seconds"))
    client = CultureClient()
    pilot = build_sm64_menu_pilot(client)
    artifact_root = _acceptance_artifact_root()
    with Sm64Fleet(tmp_path / "culture-menu", instances=1, speed_x=1.0) as fleet:
        device = fleet.devices[0]
        result = pilot.run(
            device,
            max_simulated_ms=max_seconds * 1_000,
            max_decisions=max_seconds * 2,
        )
        final = device.read()
        frame = final.frame_hi_u8 if final.frame_hi_u8 is not None else final.frame_u8
        artifact_run = artifact_root / f"menu-pilot-{uuid4().hex}"
        try:
            artifact_run.mkdir()
        except OSError as error:
            pytest.fail(f"cannot create Menu Pilot artifact directory: {error}")
        final_frame_path = artifact_run / "final-frame.png"
        try:
            with Image.fromarray(np.asarray(frame, dtype=np.uint8)) as rendered:
                rendered.save(final_frame_path, format="PNG", optimize=False)
        except OSError as error:
            pytest.fail(f"cannot persist Menu Pilot final framebuffer: {error}")

        verifier_prompt = (
            "Act as a blinded capability verifier using only this current SM64 "
            "framebuffer. Report whether Mario is visibly in a playable Bob-omb "
            "Battlefield scene. The title screen, file select, castle grounds, "
            "lobby, painting room, title card, and loading transitions are false. "
            "You are not given the acting model's stop decision."
        )
        verification_records: list[dict[str, object]] = []
        verification_errors: list[dict[str, object]] = []
        evidence: dict[str, object] = {
            "artifact_schema_version": 1,
            "culture_model": {
                "model_id": client.spec.model_id,
                "revision": client.spec.revision,
                "model_file": client.spec.model_file,
                "projector_file": client.spec.projector_file,
            },
            "final_frame": {
                "file": final_frame_path.name,
                "png_sha256": hashlib.sha256(final_frame_path.read_bytes()).hexdigest(),
                "pixel_sha256": hashlib.sha256(frame.tobytes()).hexdigest(),
                "shape": list(frame.shape),
                "t_game_ms": final.t_game_ms,
            },
            "pilot": {
                "stop_reason": result.status.value,
                "simulated_ms": result.simulated_ms,
                "decisions": result.decisions,
                "last_target": result.last_target,
            },
            "verifier": {
                "prompt": verifier_prompt,
                "response_model": "VisibleScene",
                "samples": verification_records,
                "errors": verification_errors,
            },
        }
        evidence_path = artifact_run / "verification.json"
        _write_acceptance_evidence(evidence_path, evidence)

        verifications: list[VisibleScene] = []
        for sample in range(1, 4):
            try:
                verification = client.complete_model(
                    [frame],
                    verifier_prompt,
                    VisibleScene,
                    max_tokens=128,
                )
            except Exception as error:
                verification_errors.append(
                    {
                        "sample": sample,
                        "error_type": type(error).__name__,
                        "message": str(error),
                    }
                )
                _write_acceptance_evidence(evidence_path, evidence)
                raise
            verifications.append(verification)
            verification_records.append(
                {
                    "sample": sample,
                    "response": verification.model_dump(mode="json"),
                }
            )
            _write_acceptance_evidence(evidence_path, evidence)

    assert result.simulated_ms <= max_seconds * 1_000
    assert final_frame_path.is_file()
    assert evidence_path.is_file()
    assert all(item.in_bob_omb_battlefield for item in verifications), [
        item.visible_evidence for item in verifications
    ]
