"""Focused acceptance tests for compiled checker publication and validation."""

from __future__ import annotations

import hashlib
import math
import subprocess
from dataclasses import FrozenInstanceError, dataclass, replace
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from autodidact.contracts import EpisodeMeta
from autodidact.culture.checkers import (
    CheckerArtifact,
    CheckerArtifactError,
    CheckerAuthor,
    CheckerCatalog,
    CheckerCatalogError,
    CheckerExecutionError,
    CheckerIdentity,
    CheckerIdentityError,
    CheckerRejectedError,
    CheckerSandbox,
    CheckerSourceError,
    CheckerTimeoutError,
    CheckerValidationCase,
    CheckerValidationError,
    CheckerValidator,
    ValidatedChecker,
    validate_checker_source,
)
from autodidact.culture.checkers import sandbox as sandbox_module
from ci_guards.acceptance import threshold


PIXEL_GATE_SOURCE = """\
def check(frame_seq, params):
    cutoff = int(params["cutoff"])
    step_returns = [
        1.0 if int(frame[0, 0, 0]) >= cutoff else 0.0
        for frame in frame_seq
    ]
    result = "achieved" if step_returns[-1] > 0.0 else "failed"
    return {
        "step_returns": step_returns,
        "result": result,
        "confidence": 1.0,
        "evidence": [
            {"frame_index": len(frame_seq) - 1, "note": "pixel gate"}
        ],
    }
"""

ALTERNATE_PIXEL_GATE_SOURCE = PIXEL_GATE_SOURCE.replace(">= cutoff", "> cutoff")

CV2_CHECKER_SOURCE = """\
import cv2

def check(frame_seq, params):
    gray = cv2.cvtColor(frame_seq[0], cv2.COLOR_RGB2GRAY)
    achieved = int(gray[0, 0]) >= int(params["minimum_gray"])
    step_returns = [1.0 if achieved else 0.0 for _ in frame_seq]
    return {
        "step_returns": step_returns,
        "result": "achieved" if achieved else "failed",
        "confidence": 1.0,
        "evidence": [{"frame_index": 0, "note": "grayscale pixel"}],
    }
"""

MALFORMED_CONTRACT_SOURCE = """\
def check(frame_seq, params):
    return {"step_returns": [0.0]}
"""

WRONG_LENGTH_SOURCE = """\
def check(frame_seq, params):
    return {
        "step_returns": [0.0],
        "result": "failed",
        "confidence": 1.0,
        "evidence": [{"frame_index": 0, "note": "one return only"}],
    }
"""

TIMEOUT_SOURCE = """\
def check(frame_seq, params):
    while True:
        pass
"""

STATEFUL_FUNCTION_SOURCE = """\
import numpy as np

def check(frame_seq, params):
    function = np.mean
    function.review_state = 1
    return {
        "step_returns": [0.0 for _ in frame_seq],
        "result": "failed",
        "confidence": 1.0,
        "evidence": [{"frame_index": 0, "note": "stateful"}],
    }
"""

OVERSIZED_OUTPUT_SOURCE = """\
def check(frame_seq, params):
    return {
        "step_returns": [0.0 for _ in frame_seq],
        "result": "failed",
        "confidence": 1.0,
        "evidence": [{"frame_index": 0, "note": "x" * (5 * 1024 * 1024)}],
    }
"""


@dataclass(frozen=True, slots=True)
class _ConfiguredPipeline:
    artifact: CheckerArtifact
    sandbox: CheckerSandbox
    validator: CheckerValidator
    cases: tuple[CheckerValidationCase, ...]
    validated: ValidatedChecker


def _configured_limits() -> tuple[int, float]:
    minimum = threshold("judges", "checker_validation_min_clips")
    maximum = threshold("judges", "max_spotcheck_disagreement")
    if not isinstance(minimum, int):
        raise AssertionError("checker_validation_min_clips must be an integer")
    return minimum, float(maximum)


def _episode_meta(index: int) -> EpisodeMeta:
    return EpisodeMeta(
        episode_id=f"checker_validation_episode_{index:05d}",
        source="eval",
        config_hash="config:checker-pipeline-test",
        adapter="sm64",
        speed_x=1.0,
        save_slot_origin=None,
    )


def _validation_cases(
    count: int,
    *,
    disagreement_indices: frozenset[int] = frozenset(),
) -> tuple[CheckerValidationCase, ...]:
    if count < 2:
        raise ValueError("validation fixtures need both decisive labels")
    cases: list[CheckerValidationCase] = []
    for index in range(count):
        achieved = index % 2 == 0
        frames = np.zeros((1, 2, 2, 3), dtype=np.uint8)
        frames[0, 0, 0, 0] = 255 if achieved else 0
        frames[0, 1, 1, 2] = index % 256
        expected = "achieved" if achieved else "failed"
        if index in disagreement_indices:
            expected = "failed" if achieved else "achieved"
        cases.append(
            CheckerValidationCase(
                clip_id=f"clip_{index:05d}",
                episode_meta=_episode_meta(index),
                frame_seq=frames,
                params={"cutoff": 128},
                expected_result=expected,
            )
        )
    return tuple(cases)


def _source_using(expression: str, *, import_line: str = "") -> str:
    prefix = f"{import_line}\n\n" if import_line else ""
    return f"""\
{prefix}def check(frame_seq, params):
    value = {expression}
    return {{
        "step_returns": [0.0 for _ in frame_seq],
        "result": "failed",
        "confidence": 1.0,
        "evidence": [{{"frame_index": 0, "note": str(value)}}],
    }}
"""


@pytest.fixture(scope="module")
def configured_pipeline(
    tmp_path_factory: pytest.TempPathFactory,
) -> _ConfiguredPipeline:
    minimum, maximum = _configured_limits()
    author = CheckerAuthor(tmp_path_factory.mktemp("configured-checkers"))
    artifact = author.publish("sm64/pixel_gate@v1", PIXEL_GATE_SOURCE)
    sandbox = CheckerSandbox(timeout_s=15.0)
    validator = CheckerValidator(
        sandbox,
        minimum_clips=minimum,
        maximum_disagreement=maximum,
    )
    cases = _validation_cases(minimum)
    validated = validator.validate(artifact, cases)
    return _ConfiguredPipeline(artifact, sandbox, validator, cases, validated)


def test_checker_identity_is_canonical_and_path_safe() -> None:
    identity = CheckerIdentity.parse("sm64/star_count_delta@v3")
    assert identity.checker_id == "sm64/star_count_delta@v3"
    assert identity.relative_path == Path("sm64") / "star_count_delta_v3.py"

    invalid_ids = (
        "sm64/star_count_delta",
        "sm64/star_count_delta@v0",
        "sm64/star_count_delta@v03",
        "SM64/star_count_delta@v3",
        "sm64/star-count-delta@v3",
        "../sm64/star_count_delta@v3",
        "sm64/../escape@v1",
        "sm64\\escape@v1",
        "/sm64/star_count_delta@v3",
        "sm64/star_count_delta@v3.py",
    )
    for checker_id in invalid_ids:
        with pytest.raises(CheckerIdentityError):
            CheckerIdentity.parse(checker_id)


def test_identity_constructor_cannot_bypass_canonical_validation() -> None:
    with pytest.raises(CheckerIdentityError):
        CheckerIdentity(game="..", name="escape", version=1)


def test_artifact_path_must_include_the_identity_game_directory(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "other_game" / "pixel_gate_v1.py"
    source_path.parent.mkdir()
    source_path.write_text(PIXEL_GATE_SOURCE, encoding="utf-8", newline="\n")
    digest = hashlib.sha256(source_path.read_bytes()).hexdigest()

    with pytest.raises(CheckerArtifactError, match="path"):
        CheckerArtifact("sm64/pixel_gate@v1", source_path, digest)


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(
            _source_using('open("forbidden.bin", "wb")'),
            id="builtin-open",
        ),
        pytest.param(
            _source_using('np.load("forbidden.npy")', import_line="import numpy as np"),
            id="numpy-load",
        ),
        pytest.param(
            _source_using(
                'np.lib.format.open_memmap("forbidden.npy", mode="w+")',
                import_line="import numpy as np",
            ),
            id="numpy-open-memmap",
        ),
        pytest.param(
            _source_using('cv2.imread("forbidden.png")', import_line="import cv2"),
            id="opencv-imread",
        ),
        pytest.param(
            _source_using("np.random.default_rng()", import_line="import numpy as np"),
            id="numpy-random",
        ),
        pytest.param(
            _source_using("cv2.randn(frame_seq[0], 0, 1)", import_line="import cv2"),
            id="opencv-random",
        ),
        pytest.param(
            _source_using("cv2.randShuffle(frame_seq[0])", import_line="import cv2"),
            id="opencv-random-shuffle",
        ),
        pytest.param(
            _source_using('cv2.imreadmulti("forbidden.png")', import_line="import cv2"),
            id="opencv-multi-image-read",
        ),
        pytest.param(
            _source_using('cv2.dnn.readNet("forbidden.bin")', import_line="import cv2"),
            id="opencv-model-loader",
        ),
        pytest.param(
            _source_using("frame_seq.__class__"),
            id="dunder-attribute",
        ),
    ],
)
def test_source_policy_rejects_io_randomness_and_dunders(source: str) -> None:
    with pytest.raises(CheckerSourceError):
        validate_checker_source(source)


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(f"import os\n\n{PIXEL_GATE_SOURCE}", id="top-level-import"),
        pytest.param(
            """\
def check(frame_seq, params):
    import pathlib
    return {
        "step_returns": [0.0 for _ in frame_seq],
        "result": "failed",
        "confidence": 1.0,
        "evidence": [{"frame_index": 0, "note": "nested import"}],
    }
""",
            id="nested-import",
        ),
        pytest.param(
            f"from numpy import mean\n\n{PIXEL_GATE_SOURCE}",
            id="from-import",
        ),
    ],
)
def test_source_policy_rejects_non_whitelisted_imports_at_any_depth(
    source: str,
) -> None:
    with pytest.raises(CheckerSourceError):
        validate_checker_source(source)


def test_source_policy_rejects_cross_case_attribute_state() -> None:
    with pytest.raises(CheckerSourceError, match="assign or delete attributes"):
        validate_checker_source(STATEFUL_FUNCTION_SOURCE)


def test_publication_is_canonical_idempotent_and_immutable(tmp_path: Path) -> None:
    author = CheckerAuthor(tmp_path / "checkers")
    artifact = author.publish("sm64/pixel_gate@v1", PIXEL_GATE_SOURCE.rstrip("\n"))

    assert artifact.path == author.root / "sm64" / "pixel_gate_v1.py"
    assert artifact.path.read_text(encoding="utf-8") == PIXEL_GATE_SOURCE
    artifact.verify()
    assert author.publish("sm64/pixel_gate@v1", PIXEL_GATE_SOURCE) == artifact

    with pytest.raises(CheckerArtifactError, match="different source"):
        author.publish("sm64/pixel_gate@v1", ALTERNATE_PIXEL_GATE_SOURCE)
    assert artifact.path.read_text(encoding="utf-8") == PIXEL_GATE_SOURCE

    with pytest.raises(FrozenInstanceError):
        artifact.source_digest = "0" * 64

    artifact.path.write_text(
        ALTERNATE_PIXEL_GATE_SOURCE, encoding="utf-8", newline="\n"
    )
    with pytest.raises(CheckerArtifactError, match="changed after publication"):
        artifact.verify()


def test_sandbox_executes_checker_and_enforces_predicate_return(
    tmp_path: Path,
) -> None:
    artifact = CheckerAuthor(tmp_path).publish("sm64/pixel_gate@v1", PIXEL_GATE_SOURCE)
    frames = np.zeros((3, 2, 2, 3), dtype=np.uint8)
    frames[1:, 0, 0, 0] = 255

    result = CheckerSandbox(timeout_s=5.0).run(artifact, frames, {"cutoff": 128})

    assert result.step_returns == (0.0, 1.0, 1.0)
    assert result.result == "achieved"
    assert result.evidence[0].frame_index == 2
    with pytest.raises(ValidationError, match="Instance is frozen"):
        result.confidence = 0.0


def test_sandbox_executes_allowed_cv2_image_processing(tmp_path: Path) -> None:
    artifact = CheckerAuthor(tmp_path).publish(
        "sm64/cv2_gray_gate@v1", CV2_CHECKER_SOURCE
    )
    frames = np.zeros((2, 2, 2, 3), dtype=np.uint8)
    frames[..., 0] = 255

    result = CheckerSandbox(timeout_s=5.0).run(artifact, frames, {"minimum_gray": 1})

    assert result.result == "achieved"
    assert result.step_returns == (1.0, 1.0)
    batched = CheckerSandbox(timeout_s=5.0).run_many(
        artifact,
        ((frames, {"minimum_gray": 1}), (frames.copy(), {"minimum_gray": 1})),
    )
    assert batched == (result, result)


def test_sandbox_times_out_nonterminating_checker(tmp_path: Path) -> None:
    artifact = CheckerAuthor(tmp_path).publish("sm64/nonterminating@v1", TIMEOUT_SOURCE)
    frames = np.zeros((1, 1, 1, 3), dtype=np.uint8)

    with pytest.raises(CheckerTimeoutError, match="exceeded"):
        CheckerSandbox(timeout_s=0.05).run(artifact, frames, {})


def test_sandbox_rejects_malformed_predicate_return(tmp_path: Path) -> None:
    artifact = CheckerAuthor(tmp_path).publish(
        "sm64/malformed@v1", MALFORMED_CONTRACT_SOURCE
    )
    frames = np.zeros((1, 1, 1, 3), dtype=np.uint8)

    with pytest.raises(CheckerExecutionError, match="violates PredicateReturn"):
        CheckerSandbox(timeout_s=5.0).run(artifact, frames, {})


def test_sandbox_rejects_malformed_worker_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact = CheckerAuthor(tmp_path).publish(
        "sm64/malformed_json@v1", PIXEL_GATE_SOURCE
    )
    frames = np.zeros((1, 1, 1, 3), dtype=np.uint8)

    def malformed_run(command: object, **_: object) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(command, 0, stdout=b"{", stderr=b"")

    monkeypatch.setattr(sandbox_module.subprocess, "run", malformed_run)
    with pytest.raises(CheckerExecutionError, match="malformed JSON"):
        CheckerSandbox(timeout_s=5.0).run(artifact, frames, {"cutoff": 128})


def test_sandbox_rejects_return_length_mismatch(tmp_path: Path) -> None:
    artifact = CheckerAuthor(tmp_path).publish(
        "sm64/wrong_length@v1", WRONG_LENGTH_SOURCE
    )
    frames = np.zeros((2, 1, 1, 3), dtype=np.uint8)

    with pytest.raises(CheckerExecutionError, match="1 steps for 2 input frames"):
        CheckerSandbox(timeout_s=5.0).run(artifact, frames, {})


def test_worker_preflights_output_before_writing_to_parent(tmp_path: Path) -> None:
    artifact = CheckerAuthor(tmp_path).publish(
        "sm64/oversized_output@v1", OVERSIZED_OUTPUT_SOURCE
    )
    frames = np.zeros((1, 1, 1, 3), dtype=np.uint8)

    with pytest.raises(CheckerExecutionError, match="output exceeded 4 MiB"):
        CheckerSandbox(timeout_s=5.0).run(artifact, frames, {})


def test_validation_uses_configured_minimum_of_at_least_fifty_clips(
    configured_pipeline: _ConfiguredPipeline,
) -> None:
    minimum, maximum = _configured_limits()
    assert minimum >= 50
    assert configured_pipeline.validator.minimum_clips == minimum
    assert configured_pipeline.validator.maximum_disagreement == maximum
    assert len(configured_pipeline.cases) == minimum
    assert configured_pipeline.validated.report.clip_count == minimum
    assert configured_pipeline.validated.report.agreement_count == minimum
    assert configured_pipeline.validated.report.disagreement_rate == 0.0

    with pytest.raises(CheckerValidationError, match="at least"):
        configured_pipeline.validator.validate(
            configured_pipeline.artifact,
            configured_pipeline.cases[:-1],
        )


def test_validation_cases_require_contract_checked_internal_provenance() -> None:
    frames = np.zeros((1, 1, 1, 3), dtype=np.uint8)
    with pytest.raises(TypeError, match="validated EpisodeMeta"):
        CheckerValidationCase(
            clip_id="clip_unvalidated_meta",
            episode_meta=_episode_meta(0).model_dump(),  # type: ignore[arg-type]
            frame_seq=frames,
            params={"cutoff": 128},
            expected_result="failed",
        )

    external_payload = _episode_meta(0).model_dump()
    external_payload["source"] = "youtube"
    with pytest.raises(ValidationError):
        EpisodeMeta.model_validate(external_payload)


def test_validation_case_snapshots_frames_and_json_parameters() -> None:
    frames = np.zeros((1, 1, 1, 3), dtype=np.uint8)
    params = {"cutoff": 128, "nested": {"channels": [0, 2]}}
    case = CheckerValidationCase(
        clip_id="clip_snapshot",
        episode_meta=_episode_meta(0),
        frame_seq=frames,
        params=params,
        expected_result="failed",
    )

    frames[...] = 255
    params["cutoff"] = 0
    nested = params["nested"]
    assert isinstance(nested, dict)
    channels = nested["channels"]
    assert isinstance(channels, list)
    channels.append(1)

    assert int(case.frame_seq.max()) == 0
    assert case.frame_seq.flags.c_contiguous
    assert not case.frame_seq.flags.writeable
    with pytest.raises(ValueError):
        case.frame_seq.flags.writeable = True
    assert case.params_payload() == {
        "cutoff": 128,
        "nested": {"channels": [0, 2]},
    }
    with pytest.raises(TypeError):
        case.params["cutoff"] = 0  # type: ignore[index]


def test_validation_rejects_disagreement_above_configured_maximum(
    tmp_path: Path,
) -> None:
    minimum, maximum = _configured_limits()
    disagreement_count = math.floor(minimum * maximum) + 1
    assert disagreement_count / minimum > maximum
    artifact = CheckerAuthor(tmp_path).publish(
        "sm64/rejected_gate@v1", PIXEL_GATE_SOURCE
    )
    validator = CheckerValidator(
        CheckerSandbox(timeout_s=15.0),
        minimum_clips=minimum,
        maximum_disagreement=maximum,
    )
    cases = _validation_cases(
        minimum,
        disagreement_indices=frozenset(range(disagreement_count)),
    )

    with pytest.raises(CheckerRejectedError) as captured:
        validator.validate(artifact, cases)

    report = captured.value.report
    assert report.disagreement_rate > maximum
    assert report.agreement_count == minimum - disagreement_count
    assert report.disagreements == tuple(
        f"clip_{index:05d}" for index in range(disagreement_count)
    )


def test_validation_digest_binds_source_clips_labels_params_and_provenance(
    tmp_path: Path,
) -> None:
    author = CheckerAuthor(tmp_path)
    artifact = author.publish("sm64/digest_gate@v1", PIXEL_GATE_SOURCE)
    validator = CheckerValidator(
        CheckerSandbox(timeout_s=10.0),
        minimum_clips=2,
        maximum_disagreement=1.0,
    )
    cases = _validation_cases(2)
    baseline = validator.validate(artifact, cases).report.validation_digest
    repeated = validator.validate(artifact, cases).report.validation_digest
    assert repeated == baseline

    changed_frames = cases[0].frame_seq.copy()
    changed_frames[0, 1, 0, 1] = 1
    frame_cases = (replace(cases[0], frame_seq=changed_frames), cases[1])
    assert (
        validator.validate(artifact, frame_cases).report.validation_digest != baseline
    )

    param_cases = (
        replace(cases[0], params={"cutoff": 128, "audit_revision": 2}),
        cases[1],
    )
    assert (
        validator.validate(artifact, param_cases).report.validation_digest != baseline
    )

    label_cases = (
        replace(cases[0], expected_result="failed"),
        replace(cases[1], expected_result="achieved"),
    )
    assert (
        validator.validate(artifact, label_cases).report.validation_digest != baseline
    )

    changed_meta = cases[0].episode_meta.model_copy(
        update={"config_hash": "config:different"}
    )
    provenance_cases = (
        replace(cases[0], episode_meta=changed_meta),
        cases[1],
    )
    assert (
        validator.validate(artifact, provenance_cases).report.validation_digest
        != baseline
    )

    artifact_v2 = author.publish("sm64/digest_gate@v2", PIXEL_GATE_SOURCE)
    assert validator.validate(artifact_v2, cases).report.validation_digest != baseline

    other_policy = CheckerValidator(
        CheckerSandbox(timeout_s=10.0),
        minimum_clips=2,
        maximum_disagreement=0.5,
    )
    other_report = other_policy.validate(artifact, cases).report
    assert other_report.validation_digest != baseline
    assert other_report.minimum_clips == 2
    assert other_report.policy_version == "checker-validation-v2"


def test_catalog_enforces_validator_authority_and_idempotent_registration(
    configured_pipeline: _ConfiguredPipeline,
) -> None:
    catalog = CheckerCatalog(configured_pipeline.validator)
    registered = catalog.register(configured_pipeline.validated)
    assert registered is configured_pipeline.validated
    assert catalog.register(configured_pipeline.validated) is registered
    assert catalog.get(registered.artifact.checker_id) is registered

    equivalent = configured_pipeline.validator.validate(
        configured_pipeline.artifact,
        configured_pipeline.cases,
    )
    assert equivalent is not registered
    assert catalog.register(equivalent) is registered

    snapshot = catalog.snapshot()
    assert tuple(snapshot) == (registered.artifact.checker_id,)
    with pytest.raises(TypeError):
        snapshot["sm64/forged@v1"] = registered  # type: ignore[index]

    minimum, maximum = _configured_limits()
    foreign_validator = CheckerValidator(
        configured_pipeline.sandbox,
        minimum_clips=minimum,
        maximum_disagreement=maximum,
    )
    foreign = foreign_validator.validate(
        configured_pipeline.artifact,
        configured_pipeline.cases,
    )
    with pytest.raises(CheckerCatalogError, match="not issued"):
        catalog.register(foreign)

    forged = replace(configured_pipeline.validated)
    assert forged == configured_pipeline.validated
    assert forged is not configured_pipeline.validated
    with pytest.raises(CheckerCatalogError, match="not issued"):
        catalog.register(forged)


def test_catalog_rejects_in_place_retargeting_of_an_issued_checker(
    tmp_path: Path,
) -> None:
    author = CheckerAuthor(tmp_path / "checkers")
    artifact = author.publish("sm64/original_gate@v1", PIXEL_GATE_SOURCE)
    validator = CheckerValidator(
        CheckerSandbox(timeout_s=10.0),
        minimum_clips=2,
        maximum_disagreement=0.0,
    )
    validated = validator.validate(artifact, _validation_cases(2))
    catalog = CheckerCatalog(validator)
    catalog.register(validated)
    replacement = author.publish("sm64/replacement_gate@v1", PIXEL_GATE_SOURCE)

    object.__setattr__(validated, "artifact", replacement)

    with pytest.raises(CheckerCatalogError, match="changed after validation"):
        catalog.register(validated)
    with pytest.raises(CheckerCatalogError, match="changed after validation"):
        catalog.get(artifact.checker_id)
