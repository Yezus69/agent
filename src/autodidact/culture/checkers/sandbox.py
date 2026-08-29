"""Static policy and subprocess execution for compiled pixel predicates.

The subprocess is a fault-containment boundary for locally generated checker
code, not an operating-system security boundary for hostile native code.
Checkers are additionally constrained by a closed AST policy and restricted
builtins. They receive only copied pixel arrays and JSON parameters.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from autodidact.contracts import PredicateReturn

from .identity import CheckerIdentity

# Validation digests bind this value. Bump it whenever the accepted AST or
# imported-module surface changes.
CHECKER_SOURCE_POLICY_VERSION = "checker-source-v2"

_ALLOWED_NUMPY_ATTRIBUTES = frozenset(
    {
        "abs",
        "all",
        "any",
        "argmax",
        "argmin",
        "array",
        "asarray",
        "ascontiguousarray",
        "bincount",
        "bool_",
        "clip",
        "concatenate",
        "count_nonzero",
        "diff",
        "equal",
        "float16",
        "float32",
        "float64",
        "full",
        "greater",
        "greater_equal",
        "histogram",
        "int16",
        "int32",
        "int64",
        "int8",
        "isfinite",
        "less",
        "less_equal",
        "logical_and",
        "logical_not",
        "logical_or",
        "max",
        "mean",
        "median",
        "min",
        "nonzero",
        "ones",
        "percentile",
        "quantile",
        "reshape",
        "round",
        "squeeze",
        "stack",
        "std",
        "sum",
        "transpose",
        "uint16",
        "uint32",
        "uint64",
        "uint8",
        "unique",
        "var",
        "where",
        "zeros",
    }
)
_ALLOWED_CV2_ATTRIBUTES = frozenset(
    {
        "BORDER_CONSTANT",
        "BORDER_DEFAULT",
        "BORDER_REFLECT",
        "BORDER_REFLECT_101",
        "BORDER_REPLICATE",
        "Canny",
        "COLOR_GRAY2RGB",
        "COLOR_RGB2BGR",
        "COLOR_RGB2GRAY",
        "COLOR_RGB2HSV",
        "COLOR_RGB2LAB",
        "COLOR_RGB2YCrCb",
        "CV_16S",
        "CV_32F",
        "CV_64F",
        "CV_8U",
        "DIST_L1",
        "DIST_L2",
        "FILLED",
        "GaussianBlur",
        "INTER_AREA",
        "INTER_CUBIC",
        "INTER_LINEAR",
        "INTER_NEAREST",
        "Laplacian",
        "MORPH_BLACKHAT",
        "MORPH_CLOSE",
        "MORPH_CROSS",
        "MORPH_ELLIPSE",
        "MORPH_GRADIENT",
        "MORPH_OPEN",
        "MORPH_RECT",
        "MORPH_TOPHAT",
        "NORM_INF",
        "NORM_L1",
        "NORM_L2",
        "Scharr",
        "Sobel",
        "THRESH_BINARY",
        "THRESH_BINARY_INV",
        "THRESH_OTSU",
        "THRESH_TOZERO",
        "THRESH_TOZERO_INV",
        "THRESH_TRUNC",
        "TM_CCOEFF",
        "TM_CCOEFF_NORMED",
        "TM_CCORR",
        "TM_CCORR_NORMED",
        "TM_SQDIFF",
        "TM_SQDIFF_NORMED",
        "absdiff",
        "adaptiveThreshold",
        "arcLength",
        "bitwise_and",
        "bitwise_not",
        "bitwise_or",
        "bitwise_xor",
        "blur",
        "boundingRect",
        "boxFilter",
        "calcHist",
        "compare",
        "connectedComponents",
        "connectedComponentsWithStats",
        "contourArea",
        "convertScaleAbs",
        "countNonZero",
        "cvtColor",
        "dilate",
        "distanceTransform",
        "erode",
        "findContours",
        "getStructuringElement",
        "inRange",
        "matchTemplate",
        "mean",
        "meanStdDev",
        "medianBlur",
        "minMaxLoc",
        "moments",
        "morphologyEx",
        "normalize",
        "resize",
        "threshold",
        "transform",
        "warpAffine",
        "warpPerspective",
    }
)
_ALLOWED_MODULE_ATTRIBUTES = {
    "numpy": _ALLOWED_NUMPY_ATTRIBUTES,
    "cv2": _ALLOWED_CV2_ATTRIBUTES,
}
_ALLOWED_IMPORTS = frozenset(_ALLOWED_MODULE_ATTRIBUTES)
_BANNED_CALLS = frozenset(
    {
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "exit",
        "getattr",
        "globals",
        "help",
        "input",
        "locals",
        "memoryview",
        "open",
        "quit",
        "setattr",
        "type",
        "vars",
        "__import__",
    }
)
_BANNED_ATTRIBUTES = frozenset(
    {
        "DataSource",
        "FileStorage",
        "RandomState",
        "VideoCapture",
        "VideoWriter",
        "ctypeslib",
        "default_rng",
        "dump",
        "dumps",
        "fromfile",
        "genfromtxt",
        "imread",
        "imwrite",
        "load",
        "loadtxt",
        "loads",
        "memmap",
        "open_memmap",
        "os",
        "pathlib",
        "random",
        "randn",
        "randu",
        "recfromcsv",
        "recfromtxt",
        "save",
        "savez",
        "savez_compressed",
        "savetxt",
        "seed",
        "setRNGSeed",
        "socket",
        "subprocess",
        "sys",
        "tofile",
    }
)
_MAX_SOURCE_BYTES = 256 * 1024
_MAX_WORKER_OUTPUT_BYTES = 4 * 1024 * 1024
_WORKER_BOOTSTRAP = (
    "import json,runpy,sys;"
    "worker=sys.argv[1];"
    "sys.path.extend(json.loads(sys.argv[2]));"
    "sys.argv=[worker,*sys.argv[3:]];"
    "runpy.run_path(worker,run_name='__main__')"
)


class CheckerError(RuntimeError):
    """Base class for checker authoring and execution failures."""


class CheckerSourceError(CheckerError):
    """Generated checker source violates the closed static policy."""


class CheckerArtifactError(CheckerError):
    """A checker artifact is missing, changed, or conflicts with its id."""


class CheckerExecutionError(CheckerError):
    """A checker subprocess failed or returned an invalid result."""


class CheckerTimeoutError(CheckerExecutionError):
    """A checker exceeded its configured wall-clock budget."""


def _digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _allowed_package_roots() -> tuple[str, ...]:
    """Locate only the installed roots needed by the isolated worker."""

    roots: list[str] = []
    for module_name in sorted(_ALLOWED_IMPORTS):
        spec = importlib.util.find_spec(module_name)
        if spec is None or spec.submodule_search_locations is None:
            continue
        for location in spec.submodule_search_locations:
            root = str(Path(location).resolve(strict=True).parent)
            if root not in roots:
                roots.append(root)
    return tuple(roots)


def checker_api_summary() -> str:
    """Return the exact imported-module surface exposed to checker source."""

    return "; ".join(
        f"{module_name}: {', '.join(sorted(attributes))}"
        for module_name, attributes in sorted(_ALLOWED_MODULE_ATTRIBUTES.items())
    )


def _assigned_names(target: ast.AST) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        names: set[str] = set()
        for item in target.elts:
            names.update(_assigned_names(item))
        return names
    return set()


def _rooted_attribute(node: ast.Attribute) -> tuple[str, tuple[str, ...]] | None:
    """Return ``(root_name, path)`` for a conventional attribute chain."""

    path: list[str] = []
    current: ast.AST = node
    while isinstance(current, ast.Attribute):
        path.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return None
    return current.id, tuple(reversed(path))


def validate_checker_source(source: str) -> str:
    """Validate generated source and return its canonical SHA-256 digest."""

    if not isinstance(source, str) or not source.strip():
        raise CheckerSourceError("checker source must be non-blank text")
    try:
        encoded = source.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise CheckerSourceError("checker source must be valid UTF-8") from error
    if len(encoded) > _MAX_SOURCE_BYTES:
        raise CheckerSourceError("checker source exceeds the 256 KiB limit")
    if "\x00" in source:
        raise CheckerSourceError("checker source contains a NUL byte")
    try:
        tree = ast.parse(source, filename="<compiled-checker>", mode="exec")
    except SyntaxError as error:
        raise CheckerSourceError(
            f"checker source is not valid Python: {error}"
        ) from error

    imported_aliases: dict[str, str] = {}
    check_functions: list[ast.FunctionDef] = []
    for index, node in enumerate(tree.body):
        if (
            index == 0
            and isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            continue
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in _ALLOWED_IMPORTS:
                    raise CheckerSourceError(
                        f"checker import {alias.name!r} is not allowed"
                    )
                local_name = alias.asname or alias.name
                previous = imported_aliases.get(local_name)
                if previous is not None and previous != alias.name:
                    raise CheckerSourceError(
                        f"checker import alias {local_name!r} is ambiguous"
                    )
                imported_aliases[local_name] = alias.name
            continue
        if isinstance(node, ast.ImportFrom):
            raise CheckerSourceError("from-imports are not allowed in checkers")
        if isinstance(node, ast.FunctionDef):
            if node.decorator_list:
                raise CheckerSourceError("checker functions cannot use decorators")
            if node.name == "check":
                check_functions.append(node)
            continue
        raise CheckerSourceError(
            "checker top level may contain only a docstring, allowed imports, "
            "and function definitions"
        )

    if len(check_functions) != 1:
        raise CheckerSourceError(
            "checker source must define exactly one check function"
        )
    check = check_functions[0]
    arguments = (*check.args.posonlyargs, *check.args.args)
    if (
        [argument.arg for argument in arguments] != ["frame_seq", "params"]
        or check.args.vararg is not None
        or check.args.kwarg is not None
        or check.args.kwonlyargs
        or check.args.defaults
        or check.args.kw_defaults
    ):
        raise CheckerSourceError(
            "check must have the exact signature check(frame_seq, params)"
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and node not in tree.body:
            raise CheckerSourceError("imports must appear at checker module scope")
        if isinstance(node, ast.ImportFrom):
            raise CheckerSourceError("from-imports are not allowed in checkers")
        if isinstance(
            node,
            (
                ast.AsyncFunctionDef,
                ast.Await,
                ast.ClassDef,
                ast.Delete,
                ast.Global,
                ast.Lambda,
                ast.Nonlocal,
                ast.With,
                ast.AsyncWith,
                ast.Yield,
                ast.YieldFrom,
            ),
        ):
            raise CheckerSourceError(f"checker source cannot use {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise CheckerSourceError("dunder names are not allowed in checkers")
        if isinstance(node, ast.Attribute):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                raise CheckerSourceError(
                    "checker source cannot assign or delete attributes"
                )
            if node.attr.startswith("_") or node.attr in _BANNED_ATTRIBUTES:
                raise CheckerSourceError(
                    f"checker attribute {node.attr!r} is not allowed"
                )
            rooted = _rooted_attribute(node)
            if rooted is not None and rooted[0] in imported_aliases:
                root, path = rooted
                module_name = imported_aliases[root]
                if (
                    len(path) != 1
                    or path[0] not in _ALLOWED_MODULE_ATTRIBUTES[module_name]
                ):
                    rendered = ".".join((root, *path))
                    raise CheckerSourceError(
                        f"checker module attribute {rendered!r} is not allowed"
                    )
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _BANNED_CALLS:
                raise CheckerSourceError(
                    f"checker call {node.func.id!r} is not allowed"
                )

    shadowed_imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                shadowed_imports.update(
                    _assigned_names(target) & imported_aliases.keys()
                )
        elif isinstance(node, (ast.For, ast.comprehension)):
            shadowed_imports.update(
                _assigned_names(node.target) & imported_aliases.keys()
            )
    if shadowed_imports:
        raise CheckerSourceError(
            f"checker cannot shadow allowed imports: {sorted(shadowed_imports)!r}"
        )
    return _digest_bytes(encoded)


@dataclass(frozen=True, slots=True)
class CheckerArtifact:
    """Immutable source identity published by the Checker Author boundary."""

    checker_id: str
    path: Path
    source_digest: str

    def __post_init__(self) -> None:
        identity = CheckerIdentity.parse(self.checker_id)
        path = Path(self.path).resolve(strict=False)
        if (
            path.parent.name != identity.game
            or path.name != identity.relative_path.name
        ):
            raise CheckerArtifactError("artifact path does not match checker_id")
        if len(self.source_digest) != 64 or any(
            character not in "0123456789abcdef" for character in self.source_digest
        ):
            raise CheckerArtifactError("source_digest must be lowercase SHA-256 hex")
        object.__setattr__(self, "path", path)

    def verify(self) -> None:
        try:
            data = self.path.read_bytes()
        except OSError as error:
            raise CheckerArtifactError(
                f"cannot read checker artifact {self.path}: {error}"
            ) from error
        if _digest_bytes(data) != self.source_digest:
            raise CheckerArtifactError(
                f"checker artifact changed after publication: {self.checker_id}"
            )
        try:
            source = data.decode("utf-8", errors="strict")
            validated_digest = validate_checker_source(source)
        except (UnicodeDecodeError, CheckerSourceError) as error:
            raise CheckerArtifactError(
                f"checker artifact violates the source policy: {self.checker_id}"
            ) from error
        if validated_digest != self.source_digest:
            raise CheckerArtifactError(
                f"checker artifact validation digest changed: {self.checker_id}"
            )


class CheckerSandbox:
    """Run validated checker artifacts in an isolated Python subprocess."""

    def __init__(self, *, timeout_s: float = 2.0) -> None:
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
            raise TypeError("timeout_s must be a positive number")
        if not np.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be a positive finite number")
        self._timeout_s = float(timeout_s)
        self._worker = Path(__file__).with_name("_worker.py").resolve()

    @property
    def timeout_s(self) -> float:
        return self._timeout_s

    def run(
        self,
        artifact: CheckerArtifact,
        frame_seq: np.ndarray,
        params: Mapping[str, object],
    ) -> PredicateReturn:
        return self.run_many(artifact, ((frame_seq, params),))[0]

    def run_many(
        self,
        artifact: CheckerArtifact,
        inputs: Sequence[tuple[np.ndarray, Mapping[str, object]]],
    ) -> tuple[PredicateReturn, ...]:
        if not isinstance(artifact, CheckerArtifact):
            raise TypeError("artifact must be a CheckerArtifact")
        if isinstance(inputs, (str, bytes)) or not isinstance(inputs, Sequence):
            raise TypeError("inputs must be a sequence of (frame_seq, params) pairs")
        if not inputs:
            raise ValueError("at least one checker input is required")
        artifact.verify()

        with tempfile.TemporaryDirectory(prefix="autodidact-checker-") as temp_name:
            temp_root = Path(temp_name)
            manifest_cases: list[dict[str, object]] = []
            frame_counts: list[int] = []
            for index, item in enumerate(inputs):
                if not isinstance(item, tuple) or len(item) != 2:
                    raise TypeError(
                        "each checker input must be a (frame_seq, params) tuple"
                    )
                frames, params = item
                normalized = self._validate_frames(frames)
                encoded_params = self._encode_params(params)
                frame_path = temp_root / f"frames-{index:05d}.npy"
                np.save(frame_path, normalized, allow_pickle=False)
                manifest_cases.append(
                    {
                        "frames": frame_path.name,
                        "params": json.loads(encoded_params),
                    }
                )
                frame_counts.append(int(normalized.shape[0]))
            manifest_path = temp_root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {"cases": manifest_cases},
                    allow_nan=False,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                ),
                encoding="utf-8",
                newline="\n",
            )
            command = (
                sys.executable,
                "-I",
                "-c",
                _WORKER_BOOTSTRAP,
                str(self._worker),
                json.dumps(_allowed_package_roots(), separators=(",", ":")),
                json.dumps(
                    {
                        name: sorted(attributes)
                        for name, attributes in _ALLOWED_MODULE_ATTRIBUTES.items()
                    },
                    separators=(",", ":"),
                    sort_keys=True,
                ),
                str(artifact.path),
                artifact.source_digest,
                str(manifest_path),
            )
            creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            try:
                completed = subprocess.run(
                    command,
                    cwd=temp_root,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=self._timeout_s,
                    check=False,
                    creationflags=creation_flags,
                )
            except subprocess.TimeoutExpired as error:
                raise CheckerTimeoutError(
                    f"checker {artifact.checker_id} exceeded {self._timeout_s:.3f}s"
                ) from error
            if len(completed.stdout) > _MAX_WORKER_OUTPUT_BYTES:
                raise CheckerExecutionError("checker worker output exceeded 4 MiB")
            if completed.returncode != 0:
                detail = (
                    completed.stderr[-4096:].decode("utf-8", errors="replace").strip()
                )
                raise CheckerExecutionError(
                    f"checker {artifact.checker_id} failed in subprocess: "
                    f"{detail or f'exit {completed.returncode}'}"
                )
            try:
                payload = json.loads(completed.stdout.decode("utf-8", errors="strict"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise CheckerExecutionError(
                    "checker worker returned malformed JSON"
                ) from error
            if not isinstance(payload, list) or len(payload) != len(inputs):
                raise CheckerExecutionError(
                    "checker worker returned the wrong number of results"
                )
            results: list[PredicateReturn] = []
            for index, (raw, frame_count) in enumerate(zip(payload, frame_counts)):
                try:
                    result = PredicateReturn.model_validate(raw)
                except ValidationError as error:
                    raise CheckerExecutionError(
                        f"checker result {index} violates PredicateReturn: {error}"
                    ) from error
                if len(result.step_returns) != frame_count:
                    raise CheckerExecutionError(
                        f"checker result {index} returned {len(result.step_returns)} "
                        f"steps for {frame_count} input frames"
                    )
                results.append(result)
            return tuple(results)

    @staticmethod
    def _validate_frames(frame_seq: np.ndarray) -> np.ndarray:
        if not isinstance(frame_seq, np.ndarray):
            raise TypeError("frame_seq must be a NumPy array")
        if frame_seq.dtype != np.uint8:
            raise ValueError("frame_seq must have dtype uint8")
        if frame_seq.ndim != 4 or frame_seq.shape[0] < 1 or frame_seq.shape[-1] != 3:
            raise ValueError("frame_seq must have shape [T,H,W,3] with T,H,W positive")
        if frame_seq.shape[1] < 1 or frame_seq.shape[2] < 1:
            raise ValueError("frame_seq spatial dimensions must be positive")
        return np.ascontiguousarray(frame_seq)

    @staticmethod
    def _encode_params(params: Mapping[str, object]) -> str:
        if not isinstance(params, Mapping):
            raise TypeError("checker params must be a mapping")
        if any(not isinstance(key, str) for key in params):
            raise ValueError("checker parameter keys must be strings")
        try:
            return json.dumps(
                dict(params),
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
        except (TypeError, ValueError) as error:
            raise ValueError("checker params must be JSON values") from error


__all__ = [
    "CHECKER_SOURCE_POLICY_VERSION",
    "CheckerArtifact",
    "CheckerArtifactError",
    "CheckerError",
    "CheckerExecutionError",
    "CheckerSandbox",
    "CheckerSourceError",
    "CheckerTimeoutError",
    "checker_api_summary",
    "validate_checker_source",
]
