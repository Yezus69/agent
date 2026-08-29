"""Trusted subprocess harness for one compiled checker artifact.

This file is invoked by absolute path under ``python -I``. It intentionally
does not import the AUTODIDACT package so the isolated interpreter does not
need the repository on ``sys.path``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

_MAX_ENCODED_RESULT_BYTES = 4 * 1024 * 1024
_MAX_ERROR_TEXT_CHARACTERS = 4096


class _ReadOnlyApi:
    """Expose an explicit set of module members without the module namespace."""

    __slots__ = ("_members", "_module_name")

    def __init__(self, module_name: str, module: object, names: list[str]) -> None:
        members: dict[str, object] = {}
        for name in names:
            if not isinstance(name, str) or name.startswith("_"):
                raise RuntimeError(f"invalid checker API member for {module_name}")
            try:
                members[name] = getattr(module, name)
            except AttributeError as error:
                raise RuntimeError(
                    f"checker API member {module_name}.{name} is unavailable"
                ) from error
        object.__setattr__(self, "_module_name", module_name)
        object.__setattr__(self, "_members", members)

    def __getattr__(self, name: str) -> object:
        try:
            return self._members[name]
        except KeyError as error:
            raise AttributeError(
                f"checker API {self._module_name!r} has no member {name!r}"
            ) from error

    def __setattr__(self, name: str, value: object) -> None:
        del name, value
        raise AttributeError("checker API proxies are read-only")


_SAFE_MODULES: dict[str, _ReadOnlyApi] = {}


def _safe_import(
    name: str,
    globals_: object = None,
    locals_: object = None,
    fromlist: tuple[object, ...] = (),
    level: int = 0,
) -> object:
    del globals_, locals_
    if level != 0 or fromlist or name not in {"numpy", "cv2"}:
        raise ImportError(f"checker import {name!r} is not allowed")
    return _SAFE_MODULES[name]


# CPython extension calls used by cv2 require the frame builtins to be a real
# dict. The static source policy makes the ``__builtins__`` name and all other
# namespace-introspection routes unavailable to generated checker code.
_SAFE_BUILTINS = {
    "__import__": _safe_import,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "set": set,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "ValueError": ValueError,
    "zip": zip,
}


def _json_default(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"checker returned non-JSON value {type(value).__name__}")


def _main(argv: list[str]) -> int:
    if len(argv) != 5:
        raise RuntimeError("checker worker expects API, source, digest, and manifest")
    api_spec = json.loads(argv[1])
    if not isinstance(api_spec, dict) or set(api_spec) != {"cv2", "numpy"}:
        raise RuntimeError("checker worker API manifest is invalid")
    modules = {"cv2": cv2, "numpy": np}
    safe_modules: dict[str, _ReadOnlyApi] = {}
    for module_name, names in api_spec.items():
        if not isinstance(names, list):
            raise RuntimeError("checker worker API members must be a list")
        safe_modules[module_name] = _ReadOnlyApi(
            module_name, modules[module_name], names
        )
    _SAFE_MODULES.clear()
    _SAFE_MODULES.update(safe_modules)

    source_path = Path(argv[2])
    expected_digest = argv[3]
    manifest_path = Path(argv[4])
    source_bytes = source_path.read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != expected_digest:
        raise RuntimeError("checker source digest changed before execution")
    source = source_bytes.decode("utf-8", errors="strict")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = manifest.get("cases")
    if not isinstance(cases, list) or not cases:
        raise RuntimeError("checker worker manifest has no cases")

    code = compile(source, str(source_path), "exec", dont_inherit=True, optimize=2)
    results: list[object] = []
    for case in cases:
        if not isinstance(case, dict) or set(case) != {"frames", "params"}:
            raise RuntimeError("checker worker manifest case is invalid")
        frame_path = (manifest_path.parent / case["frames"]).resolve(strict=True)
        if frame_path.parent != manifest_path.parent.resolve():
            raise RuntimeError("checker frame path escapes the worker directory")
        frames = np.load(frame_path, allow_pickle=False)
        frames.flags.writeable = False
        namespace: dict[str, object] = {
            "__builtins__": _SAFE_BUILTINS,
            "__name__": "compiled_checker",
        }
        exec(code, namespace, namespace)
        check = namespace.get("check")
        if not callable(check):
            raise RuntimeError("checker source did not define callable check")
        results.append(check(frames, case["params"]))

    encoded = json.dumps(
        results,
        allow_nan=False,
        default=_json_default,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(encoded) > _MAX_ENCODED_RESULT_BYTES:
        raise RuntimeError("checker worker output exceeded 4 MiB")
    sys.stdout.buffer.write(encoded)
    return 0


if __name__ == "__main__":
    try:
        exit_code = _main(sys.argv)
    except BaseException as error:
        detail = str(error)
        if len(detail) > _MAX_ERROR_TEXT_CHARACTERS:
            detail = detail[:_MAX_ERROR_TEXT_CHARACTERS] + "...<truncated>"
        print(f"{type(error).__name__}: {detail}", file=sys.stderr)
        raise SystemExit(1)
    raise SystemExit(exit_code)
