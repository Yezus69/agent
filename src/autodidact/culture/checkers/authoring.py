"""Immutable publication boundary for Checker Author source artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Protocol, TypeVar

import numpy as np
from pydantic import BaseModel, ConfigDict, StringConstraints

from .identity import CheckerIdentity
from ..prompts import PromptName, render_prompt
from .sandbox import (
    CheckerArtifact,
    CheckerArtifactError,
    CheckerError,
    checker_api_summary,
    validate_checker_source,
)

ResponseModel = TypeVar("ResponseModel", bound=BaseModel)
ImageInput = np.ndarray | Path
NonBlankText = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]


class StructuredCheckerClient(Protocol):
    """Narrow structured-output surface required from the culture client."""

    def complete_model(
        self,
        images: Sequence[ImageInput],
        prompt: str,
        response_model: type[ResponseModel],
        *,
        max_tokens: int | None = None,
    ) -> ResponseModel: ...


class CheckerDraft(BaseModel):
    """Schema-constrained source draft returned by the Checker Author VLM."""

    model_config = ConfigDict(
        allow_inf_nan=False,
        extra="forbid",
        frozen=True,
        strict=True,
    )

    checker_id: NonBlankText
    source: NonBlankText


class CheckerAuthorError(CheckerError):
    """The Checker Author role cannot produce the requested artifact."""


def _checker_contract(checker_id: str) -> str:
    from autodidact.contracts import PredicateReturn

    return (
        f"Return checker_id exactly {checker_id!r} and complete Python source in "
        "the source field. The source may import only `numpy` and/or `cv2`; "
        f"the exact available module members are [{checker_api_summary()}]. "
        "It may have a module docstring and helper functions, and must define "
        "exactly `check(frame_seq, params)`. frame_seq is read-only uint8 with "
        "shape [T,H,W,3], and params contains only the GoalSpec predicate "
        "parameters. No I/O, randomness, dynamic imports, global state, hidden "
        "game state, or debug data. Return a plain mapping matching this "
        "PredicateReturn JSON Schema, with one step_returns value per frame: "
        + json.dumps(
            PredicateReturn.model_json_schema(),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    )


class CheckerAuthor:
    """Generate and publish source under a canonical versioned checker path.

    Existing versions are immutable. Re-publishing byte-identical source is
    idempotent; changing behavior requires a new ``@vN`` identity. Supplying a
    client enables the VLM role; direct ``publish`` remains the explicit
    boundary used for reviewed or test-generated source.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        client: StructuredCheckerClient | None = None,
        max_tokens: int = 4096,
    ) -> None:
        if client is not None and not callable(getattr(client, "complete_model", None)):
            raise TypeError("client must provide complete_model")
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens < 1
        ):
            raise ValueError("max_tokens must be a positive integer")
        self._root = Path(root).resolve(strict=False)
        self._root.mkdir(parents=True, exist_ok=True)
        self._client = client
        self._max_tokens = max_tokens

    @property
    def root(self) -> Path:
        return self._root

    def author(
        self,
        checker_id: str,
        *,
        images: Sequence[ImageInput],
        checker_request: str,
        labeled_examples: str,
    ) -> CheckerArtifact:
        """Ask the configured VLM for one draft, then validate and publish it."""

        identity = CheckerIdentity.parse(checker_id)
        if self._client is None:
            raise CheckerAuthorError("Checker Author has no configured culture client")
        for value, name in (
            (checker_request, "checker_request"),
            (labeled_examples, "labeled_examples"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-blank text")
        if isinstance(images, (str, bytes)) or not isinstance(images, Sequence):
            raise TypeError("images must be a sequence of RGB arrays or paths")
        prompt = render_prompt(
            PromptName.CHECKER_AUTHOR,
            checker_request=checker_request,
            checker_contract=_checker_contract(identity.checker_id),
            labeled_examples=labeled_examples,
        )
        draft = self._client.complete_model(
            images,
            prompt,
            CheckerDraft,
            max_tokens=self._max_tokens,
        )
        if not isinstance(draft, CheckerDraft):
            raise CheckerAuthorError("culture client returned the wrong draft type")
        if draft.checker_id != identity.checker_id:
            raise CheckerAuthorError(
                "Checker Author changed the requested versioned checker_id"
            )
        return self.publish(identity.checker_id, draft.source)

    def publish(self, checker_id: str, source: str) -> CheckerArtifact:
        identity = CheckerIdentity.parse(checker_id)
        digest = validate_checker_source(source)
        data = source.encode("utf-8")
        if not data.endswith(b"\n"):
            data += b"\n"
            digest = validate_checker_source(data.decode("utf-8"))
        target = (self._root / identity.relative_path).resolve(strict=False)
        if not target.is_relative_to(self._root):
            raise CheckerArtifactError("checker artifact path escapes its root")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            return self._existing(identity, target, digest)

        temporary: Path | None = None
        try:
            descriptor, name = tempfile.mkstemp(
                prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
            )
            temporary = Path(name)
            with os.fdopen(descriptor, "wb") as output:
                output.write(data)
                output.flush()
                os.fsync(output.fileno())
            try:
                os.link(temporary, target)
            except FileExistsError:
                return self._existing(identity, target, digest)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return CheckerArtifact(identity.checker_id, target, digest)

    @staticmethod
    def _existing(
        identity: CheckerIdentity, target: Path, expected_digest: str
    ) -> CheckerArtifact:
        try:
            existing = target.read_bytes()
        except OSError as error:
            raise CheckerArtifactError(
                f"cannot read existing checker artifact {target}: {error}"
            ) from error
        actual_digest = hashlib.sha256(existing).hexdigest()
        if actual_digest != expected_digest:
            raise CheckerArtifactError(
                f"checker version {identity.checker_id} already exists with "
                "different source; publish a new version"
            )
        return CheckerArtifact(identity.checker_id, target, actual_digest)


__all__ = [
    "CheckerAuthor",
    "CheckerAuthorError",
    "CheckerDraft",
    "StructuredCheckerClient",
]
