"""Implement architecture guards G1 through G5.

The checks operate on parsed structure and explicit module boundaries. G1,
G2, and G4 govern ``src/autodidact``. G3 additionally inspects first-party
production Python under ``src`` and ``scripts`` for external-data paths.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from urllib.parse import urlsplit

import yaml

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from .model import Finding, Repository, SourceFile
from .python_ast import (
    dotted_parts,
    expression_words,
    import_bindings,
    imported_modules,
    resolved_parts,
    words,
)

Guard = Callable[[Repository], list[Finding]]

OBSERVATION_FIELDS = frozenset({"frame_u8", "frame_hi_u8", "audio_i16", "t_game_ms"})
EPISODE_SOURCES = frozenset({"actor", "director_seed", "hint_biased", "eval"})


def check_observation_purity(repo: Repository) -> list[Finding]:
    """G1: seal the observation contract and adapter return boundary."""

    findings: list[Finding] = []
    contracts = repo.source("autodidact.contracts.models")
    if contracts is None:
        return [
            Finding(
                guard="G1",
                code="G1-CONTRACT-MISSING",
                path=repo.root / "src/autodidact/contracts/models.py",
                line=1,
                message="the canonical Observation contract is missing",
            )
        ]

    classes = {
        node.name: node
        for node in contracts.tree.body
        if isinstance(node, ast.ClassDef)
    }
    observation = classes.get("Observation")
    if observation is None:
        findings.append(
            Finding(
                "G1",
                "G1-CONTRACT-MISSING",
                contracts.path,
                1,
                "the canonical Observation class is missing",
            )
        )
    else:
        actual_fields = {
            node.target.id
            for node in observation.body
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        }
        if actual_fields != OBSERVATION_FIELDS:
            findings.append(
                Finding(
                    "G1",
                    "G1-CONTRACT-FIELDS",
                    contracts.path,
                    observation.lineno,
                    "Observation fields must be exactly "
                    f"{sorted(OBSERVATION_FIELDS)}; found {sorted(actual_fields)}",
                )
            )
        if not _inherits_from(observation, "ContractModel", classes):
            findings.append(
                Finding(
                    "G1",
                    "G1-CONTRACT-OPEN",
                    contracts.path,
                    observation.lineno,
                    "Observation must inherit the closed ContractModel policy",
                )
            )
        open_override = _open_extra_override(observation, classes)
        if open_override is not None:
            findings.append(
                Finding(
                    "G1",
                    "G1-CONTRACT-OPEN",
                    contracts.path,
                    open_override.lineno,
                    "Observation inheritance cannot override extra='forbid'",
                )
            )

    contract_model = classes.get("ContractModel")
    if contract_model is None or not _config_forbids_extras(contract_model):
        findings.append(
            Finding(
                "G1",
                "G1-EXTRA-POLICY",
                contracts.path,
                contract_model.lineno if contract_model else 1,
                "ContractModel.model_config must set extra='forbid'",
            )
        )

    for source in repo.sources:
        if not _is_module_within(source.module, "autodidact.device"):
            continue
        bindings = _unshadowed_import_bindings(source)
        for node in ast.walk(source.tree):
            if isinstance(node, ast.Call) and _is_observation_constructor(
                node.func, bindings
            ):
                supplied = {keyword.arg for keyword in node.keywords if keyword.arg}
                unknown = supplied - OBSERVATION_FIELDS
                expanded = any(keyword.arg is None for keyword in node.keywords)
                if unknown or expanded:
                    detail = (
                        f"unknown fields {sorted(unknown)}"
                        if unknown
                        else "dynamic **kwargs"
                    )
                    findings.append(
                        Finding(
                            "G1",
                            "G1-ADAPTER-EXTRA",
                            source.path,
                            node.lineno,
                            "adapter Observation construction contains " + detail,
                        )
                    )
        for class_node in (
            node for node in ast.walk(source.tree) if isinstance(node, ast.ClassDef)
        ):
            if not _is_device_adapter(class_node, bindings):
                continue
            for method in class_node.body:
                if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if method.name != "read":
                    continue
                if not _annotation_is_observation(method.returns, bindings):
                    findings.append(
                        Finding(
                            "G1",
                            "G1-ADAPTER-RETURN-TYPE",
                            source.path,
                            method.lineno,
                            "device read() must declare the canonical Observation return type",
                        )
                    )
                assignments = _local_assignments(method)
                for returned in _returns_in(method):
                    if not _is_observation_value(
                        returned.value,
                        assignments=assignments,
                        bindings=bindings,
                    ):
                        findings.append(
                            Finding(
                                "G1",
                                "G1-ADAPTER-RETURN-VALUE",
                                source.path,
                                returned.lineno,
                                "every device read() return must be a proven canonical Observation",
                            )
                        )
                if not _block_guarantees_exit(method.body):
                    findings.append(
                        Finding(
                            "G1",
                            "G1-ADAPTER-FALLTHROUGH",
                            source.path,
                            method.lineno,
                            "device read() has a path that can return None implicitly",
                        )
                    )
    return findings


def check_privileged_access(repo: Repository) -> list[Finding]:
    """G2: keep emulator internals and memory readers inside device modules."""

    findings: list[Finding] = []
    marked_privileged = {
        source.module for source in repo.sources if _module_marks_privileged(source)
    }
    blocked_external_roots = {
        "sm64rl",
        "pymem",
        "readwritememory",
    }
    internal_segments = {"_internal", "_privileged", "memory", "native", "telemetry"}
    blocked_symbols = {
        "get_memory",
        "get_ram",
        "memory_read",
        "peek_memory",
        "peek_ram",
        "ram_read",
        "read_address",
        "read_memory",
        "read_process_memory",
        "read_ram",
        "read_ram_bytes",
    }

    def privileged_reason(imported: str) -> str | None:
        root = imported.partition(".")[0].lower().replace("-", "")
        if root in blocked_external_roots:
            return f"emulator package {imported!r}"
        if _is_privileged_device_module(imported, internal_segments):
            return f"device-internal module {imported!r}"
        if any(
            imported == marked or imported.startswith(marked + ".")
            for marked in marked_privileged
        ):
            return f"module marked __ci_privileged__: {imported!r}"
        return None

    device_taints = _device_privileged_bindings(repo.sources, privileged_reason)

    for source in repo.sources:
        inside_device = _is_module_within(source.module, "autodidact.device")
        source_is_internal = (
            _is_privileged_device_module(source.module, internal_segments)
            or source.module in marked_privileged
        )
        seen_imports: set[tuple[int, str]] = set()
        for node, imported in imported_modules(source):
            reason = privileged_reason(imported)
            if (
                not inside_device
                and reason is not None
                and (node.lineno, reason) not in seen_imports
            ):
                seen_imports.add((node.lineno, reason))
                findings.append(
                    Finding(
                        "G2",
                        "G2-PRIVILEGED-IMPORT",
                        source.path,
                        node.lineno,
                        f"{reason} may only be imported below autodidact.device",
                    )
                )
            elif (
                inside_device
                and not source_is_internal
                and reason is not None
                and isinstance(node, ast.ImportFrom)
                and any(alias.name == "*" for alias in node.names)
            ):
                findings.append(
                    Finding(
                        "G2",
                        "G2-PRIVILEGED-REEXPORT",
                        source.path,
                        node.lineno,
                        f"wildcard import re-exports {reason} through a device facade",
                    )
                )

        bindings = import_bindings(source)
        for call, imported in _literal_dynamic_imports(source, bindings):
            reason = privileged_reason(imported)
            if reason is None:
                continue
            if not inside_device:
                findings.append(
                    Finding(
                        "G2",
                        "G2-DYNAMIC-IMPORT",
                        source.path,
                        call.lineno,
                        f"literal dynamic import of {reason} is outside device",
                    )
                )

        if inside_device and not source_is_internal:
            privileged_names = set(device_taints.get(source.module, frozenset()))
            for node, local, imported in _top_level_import_bindings(source, bindings):
                reason = privileged_reason(imported)
                if reason is not None:
                    privileged_names.add(local)
                if local in privileged_names and not local.startswith("_"):
                    findings.append(
                        Finding(
                            "G2",
                            "G2-PRIVILEGED-REEXPORT",
                            source.path,
                            node.lineno,
                            (
                                f"{reason} must be bound to a private name inside device facades"
                                if reason is not None
                                else f"transitive privileged symbol {imported!r} is publicly rebound"
                            ),
                        )
                    )
            findings.extend(
                _privileged_alias_findings(
                    source,
                    bindings,
                    privileged_names,
                    privileged_reason,
                )
            )

        if inside_device:
            continue
        for node in ast.walk(source.tree):
            symbol: str | None = None
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                symbol = "_".join(words(node.name))
            elif isinstance(node, ast.Call):
                parts = resolved_parts(node.func, bindings)
                if parts:
                    symbol = "_".join(words(parts[-1]))
            if symbol in blocked_symbols:
                findings.append(
                    Finding(
                        "G2",
                        "G2-MEMORY-SYMBOL",
                        source.path,
                        node.lineno,
                        f"privileged memory symbol {symbol!r} is outside device",
                    )
                )
    return findings


def check_provenance(repo: Repository) -> list[Finding]:
    """G3: freeze internal provenance and forbid dataset acquisition paths."""

    findings: list[Finding] = []
    contracts = repo.source("autodidact.contracts.models")
    if contracts is None:
        findings.append(
            Finding(
                "G3",
                "G3-CONTRACT-MISSING",
                repo.root / "src/autodidact/contracts/models.py",
                1,
                "EpisodeMeta provenance contract is missing",
            )
        )
    else:
        actual_sources = _literal_alias_values(contracts.tree, "EpisodeSource")
        if actual_sources != EPISODE_SOURCES:
            findings.append(
                Finding(
                    "G3",
                    "G3-SOURCE-ENUM",
                    contracts.path,
                    1,
                    "EpisodeSource must be exactly "
                    f"{sorted(EPISODE_SOURCES)}; found {sorted(actual_sources or ())}",
                )
            )
        episode_meta = next(
            (
                node
                for node in contracts.tree.body
                if isinstance(node, ast.ClassDef) and node.name == "EpisodeMeta"
            ),
            None,
        )
        source_field = (
            next(
                (
                    node
                    for node in episode_meta.body
                    if isinstance(node, ast.AnnAssign)
                    and isinstance(node.target, ast.Name)
                    and node.target.id == "source"
                ),
                None,
            )
            if episode_meta
            else None
        )
        if source_field is None or source_field.value is not None:
            findings.append(
                Finding(
                    "G3",
                    "G3-SOURCE-REQUIRED",
                    contracts.path,
                    episode_meta.lineno if episode_meta else 1,
                    "EpisodeMeta.source must be a required field",
                )
            )
        elif not _is_exact_annotation(source_field.annotation, "EpisodeSource"):
            findings.append(
                Finding(
                    "G3",
                    "G3-SOURCE-TYPE",
                    contracts.path,
                    source_field.lineno,
                    "EpisodeMeta.source must use the frozen EpisodeSource alias",
                )
            )

    for source in repo.first_party:
        findings.extend(_dataset_source_findings(source))
    for source in repo.sources:
        if _is_module_within(source.module, "autodidact.worldmodel.replay"):
            findings.extend(_replay_provenance_findings(source))
    findings.extend(_dataset_dependency_findings(repo.root))
    return findings


def check_reward_flow(repo: Repository) -> list[Finding]:
    """G4: gate learner reward consumers on the canonical registry boundary."""

    findings: list[Finding] = []
    registry = repo.source("autodidact.culture.reward_registry")
    registry_types_ready = False
    if registry is not None:
        registry_classes = {
            node.name for node in registry.tree.body if isinstance(node, ast.ClassDef)
        }
        required_types = {"RegisteredReward", "RewardRegistry"}
        registry_reassignments = set(_scope_assignments(registry.tree.body))
        registry_types_ready = required_types <= registry_classes and not (
            required_types & registry_reassignments
        )
        if not registry_types_ready:
            findings.append(
                Finding(
                    "G4",
                    "G4-REGISTRY-TYPES",
                    registry.path,
                    1,
                    "WP-10 reward_registry must define RegisteredReward and RewardRegistry",
                )
            )
        register_functions = [
            node
            for node in ast.walk(registry.tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "register"
        ]
        if not register_functions:
            findings.append(
                Finding(
                    "G4",
                    "G4-REGISTRY-API",
                    registry.path,
                    1,
                    "reward_registry must expose register(channel, source, cap, decay)",
                )
            )
        for function in register_functions:
            parameters = {
                arg.arg
                for arg in (
                    *function.args.posonlyargs,
                    *function.args.args,
                    *function.args.kwonlyargs,
                )
                if arg.arg not in {"self", "cls"}
            }
            required = {"channel", "source", "cap", "decay"}
            if not required <= parameters:
                findings.append(
                    Finding(
                        "G4",
                        "G4-REGISTRY-SIGNATURE",
                        registry.path,
                        function.lineno,
                        "register() is missing required parameters "
                        f"{sorted(required - parameters)}",
                    )
                )

    for source in repo.sources:
        if not (
            _is_module_within(source.module, "autodidact.actor")
            or _is_module_within(source.module, "autodidact.worldmodel")
        ):
            continue
        if _is_module_within(source.module, "autodidact.worldmodel.replay"):
            # Replay stores channel-labelled values but does not consume reward.
            continue
        consumers = _reward_consumers(source)
        if registry is None:
            if not consumers:
                continue
            first = consumers[0]
            findings.append(
                Finding(
                    "G4",
                    "G4-REGISTRY-MISSING",
                    source.path,
                    getattr(first, "lineno", 1),
                    "learner reward consumers are forbidden before WP-10 provides "
                    "autodidact.culture.reward_registry",
                )
            )
            findings.extend(
                Finding(
                    "G4",
                    "G4-REWARD-CONSUMER",
                    source.path,
                    getattr(node, "lineno", 1),
                    "reward-bearing learner state requires the canonical registry type",
                )
                for node in consumers
            )
            continue
        if registry_types_ready:
            findings.extend(_canonical_reward_findings(source))
    return findings


def check_acceptance_integrity(repo: Repository) -> list[Finding]:
    """G5: keep assertion thresholds sourced from acceptance.yaml."""

    config_path = repo.root / "configs" / "acceptance.yaml"
    try:
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        return [
            Finding(
                "G5",
                "G5-CONFIG-INVALID",
                config_path,
                1,
                f"cannot load acceptance config: {error}",
            )
        ]
    if not isinstance(loaded, Mapping):
        return [
            Finding(
                "G5",
                "G5-CONFIG-INVALID",
                config_path,
                1,
                "acceptance config must contain a mapping",
            )
        ]

    findings: list[Finding] = []
    for source in repo.tests:
        sections = _acceptance_sections_for_test(source, repo.root)
        if not sections:
            continue
        findings.extend(
            _acceptance_test_findings(source, sections=sections, config=loaded)
        )
    return findings


def _inherits_from(
    child: ast.ClassDef,
    ancestor: str,
    classes: Mapping[str, ast.ClassDef],
    seen: frozenset[str] = frozenset(),
) -> bool:
    if child.name in seen:
        return False
    for base in child.bases:
        parts = dotted_parts(base)
        if not parts:
            continue
        name = parts[-1]
        if name == ancestor:
            return True
        parent = classes.get(name)
        if parent and _inherits_from(parent, ancestor, classes, seen | {child.name}):
            return True
    return False


def _config_forbids_extras(node: ast.ClassDef) -> bool:
    for statement in node.body:
        if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
            continue
        targets = (
            statement.targets
            if isinstance(statement, ast.Assign)
            else [statement.target]
        )
        if not any(
            isinstance(target, ast.Name) and target.id == "model_config"
            for target in targets
        ):
            continue
        value = statement.value
        if isinstance(value, ast.Call):
            return any(
                keyword.arg == "extra"
                and isinstance(keyword.value, ast.Constant)
                and keyword.value.value == "forbid"
                for keyword in value.keywords
            )
    return False


def _open_extra_override(
    child: ast.ClassDef,
    classes: Mapping[str, ast.ClassDef],
    seen: frozenset[str] = frozenset(),
) -> ast.ClassDef | None:
    if child.name in seen:
        return None
    policy = _declared_extra_policy(child)
    if policy is not None and policy != "forbid":
        return child
    for base in child.bases:
        parts = dotted_parts(base)
        parent = classes.get(parts[-1]) if parts else None
        if parent is not None:
            override = _open_extra_override(parent, classes, seen | {child.name})
            if override is not None:
                return override
    return None


def _declared_extra_policy(node: ast.ClassDef) -> str | None:
    for statement in node.body:
        if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
            continue
        targets = (
            statement.targets
            if isinstance(statement, ast.Assign)
            else [statement.target]
        )
        if not any(
            isinstance(target, ast.Name) and target.id == "model_config"
            for target in targets
        ):
            continue
        if isinstance(statement.value, ast.Call):
            for keyword in statement.value.keywords:
                if (
                    keyword.arg == "extra"
                    and isinstance(keyword.value, ast.Constant)
                    and isinstance(keyword.value.value, str)
                ):
                    return keyword.value.value
    return None


def _is_exact_annotation(node: ast.AST, expected: str) -> bool:
    return (
        isinstance(node, ast.Name)
        and node.id == expected
        or isinstance(node, ast.Constant)
        and node.value == expected
    )


def _is_observation_constructor(
    node: ast.AST,
    bindings: dict[str, tuple[str, ...]],
) -> bool:
    parts = resolved_parts(node, bindings)
    return parts in {
        ("autodidact", "contracts", "Observation"),
        ("autodidact", "contracts", "models", "Observation"),
    }


def _unshadowed_import_bindings(
    source: SourceFile,
) -> dict[str, tuple[str, ...]]:
    bindings = import_bindings(source)
    shadowed: set[str] = set()
    for node in _module_scope_nodes(source.tree):
        if isinstance(node, ast.Assign):
            shadowed.update(
                name for target in node.targets for name in _assigned_names(target)
            )
        elif isinstance(node, ast.AnnAssign):
            shadowed.update(_assigned_names(node.target))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            shadowed.add(node.name)
    return {name: target for name, target in bindings.items() if name not in shadowed}


def _annotation_is_observation(
    node: ast.AST | None,
    bindings: dict[str, tuple[str, ...]],
) -> bool:
    if node is None:
        return False
    if _is_observation_constructor(node, bindings):
        return True
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        return False
    if node.value in {
        "autodidact.contracts.Observation",
        "autodidact.contracts.models.Observation",
    }:
        return True
    bound = bindings.get(node.value)
    return bound in {
        ("autodidact", "contracts", "Observation"),
        ("autodidact", "contracts", "models", "Observation"),
    }


_DEVICE_METHODS = frozenset(
    {"read", "write", "reset", "set_speed", "save_state", "caps"}
)


def _is_device_adapter(
    node: ast.ClassDef,
    bindings: dict[str, tuple[str, ...]],
) -> bool:
    if any(
        (resolved_parts(base, bindings) or ("",))[-1] == "Protocol"
        for base in node.bases
    ):
        return False
    methods = {
        statement.name
        for statement in node.body
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    if "read" not in methods:
        return False
    read_method = next(
        statement
        for statement in node.body
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
        and statement.name == "read"
    )
    if any(
        (resolved_parts(decorator, bindings) or ("",))[-1] == "abstractmethod"
        for decorator in read_method.decorator_list
    ):
        return False
    class_role = set(words(node.name)) & {"adapter", "device"}
    structural_role = len(methods & _DEVICE_METHODS) >= 3
    inherited_role = any(
        set(words((resolved_parts(base, bindings) or ("",))[-1]))
        & {"adapter", "device"}
        for base in node.bases
    )
    return bool(class_role or structural_role or inherited_role)


def _local_assignments(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
) -> dict[str, tuple[ast.AST, ...]]:
    found: dict[str, list[ast.AST]] = {}

    class AssignmentVisitor(ast.NodeVisitor):
        def visit_Assign(self, node: ast.Assign) -> None:  # noqa: N802
            for target in node.targets:
                for name in _assigned_names(target):
                    found.setdefault(name, []).append(node.value)
            self.visit(node.value)

        def visit_AnnAssign(self, node: ast.AnnAssign) -> None:  # noqa: N802
            if node.value is not None:
                for name in _assigned_names(node.target):
                    found.setdefault(name, []).append(node.value)
                self.visit(node.value)

        def visit_NamedExpr(self, node: ast.NamedExpr) -> None:  # noqa: N802
            for name in _assigned_names(node.target):
                found.setdefault(name, []).append(node.value)
            self.visit(node.value)

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
            if node is function:
                for statement in node.body:
                    self.visit(statement)

        def visit_AsyncFunctionDef(  # noqa: N802
            self, node: ast.AsyncFunctionDef
        ) -> None:
            if node is function:
                for statement in node.body:
                    self.visit(statement)

        def visit_Lambda(self, node: ast.Lambda) -> None:  # noqa: N802
            return

    visitor = AssignmentVisitor()
    visitor.visit(function)
    return {name: tuple(values) for name, values in found.items()}


def _is_observation_value(
    node: ast.AST | None,
    *,
    assignments: Mapping[str, tuple[ast.AST, ...]],
    bindings: dict[str, tuple[str, ...]],
    seen: frozenset[str] = frozenset(),
) -> bool:
    if isinstance(node, ast.Call):
        return _is_observation_constructor(node.func, bindings)
    if isinstance(node, ast.Name):
        values = assignments.get(node.id, ())
        return (
            bool(values)
            and node.id not in seen
            and all(
                _is_observation_value(
                    value,
                    assignments=assignments,
                    bindings=bindings,
                    seen=seen | {node.id},
                )
                for value in values
            )
        )
    if isinstance(node, ast.IfExp):
        return _is_observation_value(
            node.body,
            assignments=assignments,
            bindings=bindings,
            seen=seen,
        ) and _is_observation_value(
            node.orelse,
            assignments=assignments,
            bindings=bindings,
            seen=seen,
        )
    if isinstance(node, ast.Await):
        return _is_observation_value(
            node.value,
            assignments=assignments,
            bindings=bindings,
            seen=seen,
        )
    return False


def _block_guarantees_exit(statements: Sequence[ast.stmt]) -> bool:
    if not statements:
        return False
    for statement in statements:
        if isinstance(statement, (ast.Return, ast.Raise)):
            return True
        if isinstance(statement, ast.If) and statement.orelse:
            if _block_guarantees_exit(statement.body) and _block_guarantees_exit(
                statement.orelse
            ):
                return True
        if isinstance(statement, (ast.With, ast.AsyncWith)) and _block_guarantees_exit(
            statement.body
        ):
            return True
        if isinstance(statement, ast.Try):
            if statement.finalbody and _block_guarantees_exit(statement.finalbody):
                return True
            if (
                _block_guarantees_exit(statement.body)
                and statement.handlers
                and all(
                    _block_guarantees_exit(handler.body)
                    for handler in statement.handlers
                )
                and (not statement.orelse or _block_guarantees_exit(statement.orelse))
            ):
                return True
    return False


def _returns_in(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
) -> Iterable[ast.Return]:
    class ReturnVisitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.items: list[ast.Return] = []

        def visit_Return(self, node: ast.Return) -> None:  # noqa: N802
            self.items.append(node)

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
            if node is function:
                self.generic_visit(node)

        def visit_AsyncFunctionDef(  # noqa: N802
            self, node: ast.AsyncFunctionDef
        ) -> None:
            if node is function:
                self.generic_visit(node)

        def visit_Lambda(self, node: ast.Lambda) -> None:  # noqa: N802
            return

    visitor = ReturnVisitor()
    visitor.visit(function)
    return visitor.items


def _module_marks_privileged(source: SourceFile) -> bool:
    for statement in source.tree.body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__ci_privileged__"
            for target in statement.targets
        ):
            return (
                isinstance(statement.value, ast.Constant)
                and statement.value.value is True
            )
    return False


def _top_level_import_bindings(
    source: SourceFile,
    bindings: Mapping[str, tuple[str, ...]],
) -> Iterable[tuple[ast.AST, str, str]]:
    for node in _module_scope_nodes(source.tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.partition(".")[0]
                yield node, local, alias.name
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                imported = bindings.get(local)
                if imported:
                    yield node, local, ".".join(imported)


def _module_scope_nodes(tree: ast.Module) -> Iterable[ast.AST]:
    class ModuleScopeVisitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.items: list[ast.AST] = []

        def generic_visit(self, node: ast.AST) -> None:
            if node is not tree:
                self.items.append(node)
            super().generic_visit(node)

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
            self.items.append(node)

        def visit_AsyncFunctionDef(  # noqa: N802
            self, node: ast.AsyncFunctionDef
        ) -> None:
            self.items.append(node)

        def visit_ClassDef(self, node: ast.ClassDef) -> None:  # noqa: N802
            self.items.append(node)

        def visit_Lambda(self, node: ast.Lambda) -> None:  # noqa: N802
            self.items.append(node)

    visitor = ModuleScopeVisitor()
    visitor.visit(tree)
    return visitor.items


def _literal_dynamic_imports(
    source: SourceFile,
    bindings: Mapping[str, tuple[str, ...]],
) -> Iterable[tuple[ast.Call, str]]:
    for node in ast.walk(source.tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        parts = resolved_parts(node.func, dict(bindings))
        if parts not in {
            ("importlib", "import_module"),
            ("__import__",),
        }:
            continue
        module = node.args[0]
        if isinstance(module, ast.Constant) and isinstance(module.value, str):
            yield node, module.value


def _device_privileged_bindings(
    sources: Sequence[SourceFile],
    privileged_reason: Callable[[str], str | None],
) -> dict[str, frozenset[str]]:
    device_sources = {
        source.module: source
        for source in sources
        if _is_module_within(source.module, "autodidact.device")
    }
    tainted: dict[str, set[str]] = {module: set() for module in device_sources}
    imports: dict[str, tuple[tuple[str, str], ...]] = {}
    assignments: dict[str, tuple[ast.Assign | ast.AnnAssign, ...]] = {}
    for module, source in device_sources.items():
        bindings = import_bindings(source)
        module_imports = tuple(
            (local, imported)
            for _node, local, imported in _top_level_import_bindings(source, bindings)
        )
        imports[module] = module_imports
        tainted[module].update(
            local
            for local, imported in module_imports
            if privileged_reason(imported) is not None
        )
        module_assignments = tuple(
            node
            for node in _module_scope_nodes(source.tree)
            if isinstance(node, (ast.Assign, ast.AnnAssign))
        )
        assignments[module] = module_assignments
        privileged_calls = {
            call
            for call, imported in _literal_dynamic_imports(source, bindings)
            if privileged_reason(imported) is not None
        }
        for assignment in module_assignments:
            value = assignment.value
            if value is None or not (set(ast.walk(value)) & privileged_calls):
                continue
            targets = (
                assignment.targets
                if isinstance(assignment, ast.Assign)
                else [assignment.target]
            )
            tainted[module].update(
                name for target in targets for name in _assigned_names(target)
            )

    changed = True
    while changed:
        changed = False
        for module in device_sources:
            for local, imported in imports[module]:
                for imported_module, imported_taints in tainted.items():
                    prefix = imported_module + "."
                    if not imported.startswith(prefix):
                        continue
                    symbol = imported.removeprefix(prefix).partition(".")[0]
                    if symbol in imported_taints and local not in tainted[module]:
                        tainted[module].add(local)
                        changed = True
            for assignment in assignments[module]:
                value = assignment.value
                if value is None:
                    continue
                value_names = {
                    node.id for node in ast.walk(value) if isinstance(node, ast.Name)
                }
                if not value_names & tainted[module]:
                    continue
                targets = (
                    assignment.targets
                    if isinstance(assignment, ast.Assign)
                    else [assignment.target]
                )
                for target in targets:
                    for name in _assigned_names(target):
                        if name not in tainted[module]:
                            tainted[module].add(name)
                            changed = True
    return {module: frozenset(names) for module, names in tainted.items()}


def _privileged_alias_findings(
    source: SourceFile,
    bindings: Mapping[str, tuple[str, ...]],
    initial_names: set[str],
    privileged_reason: Callable[[str], str | None],
) -> list[Finding]:
    findings: list[Finding] = []
    tainted = set(initial_names)
    assignments = [
        node
        for node in _module_scope_nodes(source.tree)
        if isinstance(node, (ast.Assign, ast.AnnAssign))
    ]
    changed = True
    while changed:
        changed = False
        for assignment in assignments:
            value = assignment.value
            if value is None:
                continue
            targets = (
                assignment.targets
                if isinstance(assignment, ast.Assign)
                else [assignment.target]
            )
            target_names = {
                name for target in targets for name in _assigned_names(target)
            }
            value_names = {
                node.id for node in ast.walk(value) if isinstance(node, ast.Name)
            }
            dynamic_privileged = any(
                privileged_reason(module) is not None
                for call, module in _literal_dynamic_imports(source, bindings)
                if call in set(ast.walk(value))
            )
            if not (value_names & tainted or dynamic_privileged):
                continue
            for name in target_names:
                if name not in tainted:
                    tainted.add(name)
                    changed = True
                if not name.startswith("_"):
                    findings.append(
                        Finding(
                            "G2",
                            "G2-PRIVILEGED-REEXPORT",
                            source.path,
                            assignment.lineno,
                            f"privileged value is re-exported as public name {name!r}",
                        )
                    )

    for function in (
        node
        for node in _module_scope_nodes(source.tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and (not node.name.startswith("_") or node.name == "__getattr__")
    ):
        for returned in _returns_in(function):
            if not isinstance(returned.value, (ast.Name, ast.Attribute)):
                continue
            if _expression_roots(returned.value) & tainted:
                findings.append(
                    Finding(
                        "G2",
                        "G2-PRIVILEGED-REEXPORT",
                        source.path,
                        returned.lineno,
                        f"public device function {function.name!r} returns a privileged symbol",
                    )
                )

    for assignment in assignments:
        targets = (
            assignment.targets
            if isinstance(assignment, ast.Assign)
            else [assignment.target]
        )
        if not any(
            isinstance(target, ast.Name) and target.id == "__all__"
            for target in targets
        ):
            continue
        value = assignment.value
        if not isinstance(value, (ast.List, ast.Tuple, ast.Set)):
            continue
        exported = {
            item.value
            for item in value.elts
            if isinstance(item, ast.Constant) and isinstance(item.value, str)
        }
        for name in sorted(exported & tainted):
            findings.append(
                Finding(
                    "G2",
                    "G2-PRIVILEGED-REEXPORT",
                    source.path,
                    assignment.lineno,
                    f"__all__ exposes privileged binding {name!r}",
                )
            )
    return list(dict.fromkeys(findings))


def _is_privileged_device_module(
    module: str,
    internal_segments: set[str],
) -> bool:
    parts = module.split(".")
    return (
        len(parts) > 2
        and parts[:2] == ["autodidact", "device"]
        and any(part in internal_segments for part in parts[2:])
    )


def _literal_alias_values(tree: ast.Module, alias_name: str) -> frozenset[str] | None:
    for statement in tree.body:
        value: ast.AST | None = None
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == alias_name
            for target in statement.targets
        ):
            value = statement.value
        elif (
            isinstance(statement, ast.AnnAssign)
            and isinstance(statement.target, ast.Name)
            and statement.target.id == alias_name
        ):
            value = statement.value
        if not isinstance(value, ast.Subscript):
            continue
        base = dotted_parts(value.value)
        if not base or base[-1] != "Literal":
            continue
        slice_value = value.slice
        items = (
            slice_value.elts if isinstance(slice_value, ast.Tuple) else [slice_value]
        )
        if all(
            isinstance(item, ast.Constant) and isinstance(item.value, str)
            for item in items
        ):
            return frozenset(
                item.value for item in items if isinstance(item, ast.Constant)
            )
    return None


def _dataset_source_findings(source: SourceFile) -> list[Finding]:
    findings: list[Finding] = []
    blocked_modules = {
        "datasets",
        "kaggle",
        "kagglehub",
        "pytube",
        "pytubefix",
        "sklearn.datasets",
        "tensorflow_datasets",
        "torchvision.datasets",
        "webdataset",
        "youtube_dl",
        "yt_dlp",
    }
    for node, imported in imported_modules(source):
        normalized = imported.lower().replace("-", "_")
        if any(
            normalized == blocked or normalized.startswith(blocked + ".")
            for blocked in blocked_modules
        ):
            findings.append(
                Finding(
                    "G3",
                    "G3-DATASET-IMPORT",
                    source.path,
                    node.lineno,
                    f"dataset acquisition module {imported!r} is forbidden",
                )
            )
    bindings = import_bindings(source)
    for call, imported in _literal_dynamic_imports(source, bindings):
        normalized = imported.lower().replace("-", "_")
        if any(
            normalized == blocked or normalized.startswith(blocked + ".")
            for blocked in blocked_modules
        ):
            findings.append(
                Finding(
                    "G3",
                    "G3-DATASET-IMPORT",
                    source.path,
                    call.lineno,
                    f"dynamic dataset acquisition module {imported!r} is forbidden",
                )
            )
    blocked_hosts = {
        "kaggle.com",
        "twitch.tv",
        "youtu.be",
        "youtube.com",
    }
    for node in ast.walk(source.tree):
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
            continue
        try:
            hostname = (urlsplit(node.value).hostname or "").lower().rstrip(".")
        except ValueError:
            continue
        if any(
            hostname == host or hostname.endswith("." + host) for host in blocked_hosts
        ):
            findings.append(
                Finding(
                    "G3",
                    "G3-EXTERNAL-GAMEPLAY-URL",
                    source.path,
                    node.lineno,
                    f"external gameplay host {hostname!r} is forbidden",
                )
            )
    return findings


def _dataset_dependency_findings(root: Path) -> list[Finding]:
    path = root / "pyproject.toml"
    try:
        text = path.read_text(encoding="utf-8")
        parsed = tomllib.loads(text)
    except OSError:
        return []
    except tomllib.TOMLDecodeError as error:
        return [
            Finding(
                "G3",
                "G3-PYPROJECT-TOML",
                path,
                getattr(error, "lineno", 1),
                f"cannot parse pyproject.toml: {error}",
            )
        ]
    blocked = {
        "datasets",
        "kaggle",
        "kagglehub",
        "pytube",
        "pytubefix",
        "tensorflow-datasets",
        "webdataset",
        "youtube-dl",
        "yt-dlp",
    }
    findings: list[Finding] = []
    project = parsed.get("project", {})
    dependencies: list[str] = []
    if isinstance(project, Mapping):
        direct = project.get("dependencies", [])
        if isinstance(direct, list):
            dependencies.extend(item for item in direct if isinstance(item, str))
        optional = project.get("optional-dependencies", {})
        if isinstance(optional, Mapping):
            for group in optional.values():
                if isinstance(group, list):
                    dependencies.extend(item for item in group if isinstance(item, str))
    for dependency in dependencies:
        package = re.split(r"[<>=!~;@\s\[]", dependency, maxsplit=1)[0]
        normalized = package.lower().replace("_", "-").replace(".", "-")
        if normalized in blocked:
            findings.append(
                Finding(
                    "G3",
                    "G3-DATASET-DEPENDENCY",
                    path,
                    _dependency_line(text, dependency),
                    f"dataset acquisition dependency {package!r} is forbidden",
                )
            )
    return findings


def _dependency_line(text: str, dependency: str) -> int:
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        if dependency in raw_line:
            return line_number
    return 1


_INGEST_NAMES = {
    "add_shard",
    "append_shard",
    "ingest",
    "ingest_shard",
    "store_shard",
    "write_shard",
}
_WRITE_METHODS = {
    "commit",
    "dump",
    "persist",
    "publish",
    "replace",
    "save",
    "write",
    "write_bytes",
    "write_text",
}


def _replay_provenance_findings(source: SourceFile) -> list[Finding]:
    bindings = _unshadowed_import_bindings(source)
    functions = [
        node
        for node in ast.walk(source.tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    ingest = [node for node in functions if node.name in _INGEST_NAMES]
    has_write = any(
        isinstance(node, ast.Call)
        and (resolved_parts(node.func, bindings) or ("",))[-1] in _WRITE_METHODS
        for node in ast.walk(source.tree)
    )
    findings: list[Finding] = []
    if has_write and not ingest:
        findings.append(
            Finding(
                "G3",
                "G3-INGEST-ENTRYPOINT",
                source.path,
                1,
                "replay persistence requires an explicit *_shard ingest entrypoint",
            )
        )
        return findings
    validators = {
        function.name: summary
        for function in functions
        if (summary := _validator_parameter_positions(function, bindings))
    }
    for function in ingest:
        issue = _ingest_provenance_issue(function, bindings, validators)
        if issue is not None:
            findings.append(
                Finding(
                    "G3",
                    "G3-INGEST-PROVENANCE",
                    source.path,
                    function.lineno,
                    issue,
                )
            )
    return findings


def _validator_parameter_positions(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    bindings: dict[str, tuple[str, ...]],
) -> frozenset[int]:
    parameters = [
        argument.arg
        for argument in (
            *function.args.posonlyargs,
            *function.args.args,
            *function.args.kwonlyargs,
        )
        if argument.arg not in {"self", "cls"}
    ]
    positions = {name: index for index, name in enumerate(parameters)}
    assignments = _local_assignments(function)

    def validated_parameters(
        node: ast.AST | None,
        seen: frozenset[str] = frozenset(),
    ) -> frozenset[str]:
        call = node if isinstance(node, ast.Call) else None
        if call is not None and _is_episode_validation_call(call, bindings):
            if not call.args or not _validation_is_enforced(function, call):
                return frozenset()
            return _expression_roots(call.args[0]) & positions.keys()
        if isinstance(node, ast.Name) and node.id not in seen:
            values = assignments.get(node.id, ())
            if not values:
                return frozenset()
            sources = [
                validated_parameters(value, seen | {node.id}) for value in values
            ]
            if any(not source for source in sources):
                return frozenset()
            return frozenset().union(*sources)
        if isinstance(node, ast.IfExp):
            body = validated_parameters(node.body, seen)
            other = validated_parameters(node.orelse, seen)
            return body & other
        return frozenset()

    returns = tuple(_returns_in(function))
    if not returns:
        return frozenset()
    sources = [validated_parameters(returned.value) for returned in returns]
    if any(not source for source in sources):
        return frozenset()
    names = frozenset().union(*sources)
    return frozenset(positions[name] for name in names)


def _ingest_provenance_issue(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    bindings: dict[str, tuple[str, ...]],
    validators: Mapping[str, frozenset[int]],
) -> str | None:
    arguments = [
        argument
        for argument in (
            *function.args.posonlyargs,
            *function.args.args,
            *function.args.kwonlyargs,
        )
        if argument.arg not in {"self", "cls"}
    ]
    provenance = {
        argument.arg
        for argument in arguments
        if argument.arg in {"episode_meta", "meta", "provenance"}
        or _annotation_contains_canonical_episode_meta(argument.annotation, bindings)
    }
    if not provenance:
        return (
            "replay ingest must accept explicit caller-supplied EpisodeMeta provenance"
        )

    assignments = _local_assignments(function)
    allowed_raw_uses: set[ast.Name] = set()

    def validated_sources(
        node: ast.AST | None,
        safe_names: Mapping[str, frozenset[str]],
    ) -> frozenset[str]:
        if isinstance(node, ast.Name):
            return safe_names.get(node.id, frozenset())
        if not isinstance(node, ast.Call):
            return frozenset()
        if _is_episode_validation_call(node, bindings):
            if not node.args or not _validation_is_enforced(function, node):
                return frozenset()
            roots = _expression_roots(node.args[0]) & provenance
            if roots:
                allowed_raw_uses.update(
                    child
                    for child in ast.walk(node.args[0])
                    if isinstance(child, ast.Name) and child.id in roots
                )
            return roots
        parts = resolved_parts(node.func, bindings) or ()
        positions = validators.get(parts[-1] if parts else "", frozenset())
        sources: set[str] = set()
        for position in positions:
            if position >= len(node.args):
                continue
            roots = _expression_roots(node.args[position]) & provenance
            if roots:
                sources.update(roots)
                allowed_raw_uses.update(
                    child
                    for child in ast.walk(node.args[position])
                    if isinstance(child, ast.Name) and child.id in roots
                )
        return frozenset(sources)

    safe_names: dict[str, frozenset[str]] = {}
    changed = True
    while changed:
        changed = False
        for name, values in assignments.items():
            sources = [validated_sources(value, safe_names) for value in values]
            if not sources or any(not source for source in sources):
                continue
            combined = frozenset().union(*sources)
            if safe_names.get(name) != combined:
                safe_names[name] = combined
                changed = True

    validated = frozenset().union(*safe_names.values()) if safe_names else frozenset()
    if not provenance <= validated:
        missing = ", ".join(sorted(provenance - validated))
        return f"replay ingest does not retain validated provenance for: {missing}"

    persistence_values = dict(safe_names)
    changed = True
    while changed:
        changed = False
        for name, values in assignments.items():
            sources = [
                frozenset().union(
                    *(
                        persistence_values[root]
                        for root in _expression_roots(value)
                        if root in persistence_values
                    )
                )
                for value in values
            ]
            if not sources or any(not source for source in sources):
                continue
            combined = frozenset().union(*sources)
            if persistence_values.get(name) != combined:
                persistence_values[name] = combined
                changed = True

    persisted: set[str] = set()
    persistence_words = {
        "commit",
        "dump",
        "persist",
        "publish",
        "replace",
        "save",
        "write",
    }
    for call in (node for node in ast.walk(function) if isinstance(node, ast.Call)):
        parts = resolved_parts(call.func, bindings) or ()
        if not parts or not (set(words(parts[-1])) & persistence_words):
            continue
        for argument in (*call.args, *(keyword.value for keyword in call.keywords)):
            for root in _expression_roots(argument):
                persisted.update(persistence_values.get(root, frozenset()))
    if not provenance <= persisted:
        return "validated EpisodeMeta does not flow into replay persistence"

    raw_uses = {
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Load)
        and node.id in provenance
    }
    if raw_uses - allowed_raw_uses:
        return "raw provenance is used after validation instead of the validated EpisodeMeta"
    return None


def _annotation_contains_canonical_episode_meta(
    node: ast.AST | None,
    bindings: Mapping[str, tuple[str, ...]],
) -> bool:
    if node is None:
        return False
    return any(
        resolved_parts(child, dict(bindings))
        in {
            ("autodidact", "contracts", "EpisodeMeta"),
            ("autodidact", "contracts", "models", "EpisodeMeta"),
        }
        for child in ast.walk(node)
    )


def _is_episode_validation_call(
    node: ast.Call,
    bindings: Mapping[str, tuple[str, ...]],
) -> bool:
    return resolved_parts(node.func, dict(bindings)) in {
        ("autodidact", "contracts", "EpisodeMeta", "model_validate"),
        (
            "autodidact",
            "contracts",
            "models",
            "EpisodeMeta",
            "model_validate",
        ),
    }


def _validation_is_enforced(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    call: ast.Call,
) -> bool:
    parents = {
        child: parent
        for parent in ast.walk(function)
        for child in ast.iter_child_nodes(parent)
    }
    child: ast.AST = call
    parent = parents.get(child)
    while parent is not None and parent is not function:
        if isinstance(parent, ast.Try) and any(
            child in set(ast.walk(statement)) for statement in parent.body
        ):
            for handler in parent.handlers:
                if _handler_catches_validation(handler) and not _block_guarantees_raise(
                    handler.body
                ):
                    return False
        child = parent
        parent = parents.get(child)
    return True


def _handler_catches_validation(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    caught = {
        (dotted_parts(node) or ("",))[-1]
        for node in ast.walk(handler.type)
        if isinstance(node, (ast.Name, ast.Attribute))
    }
    return bool(
        caught
        & {
            "BaseException",
            "Exception",
            "TypeError",
            "ValidationError",
            "ValueError",
        }
    )


def _block_guarantees_raise(statements: Sequence[ast.stmt]) -> bool:
    for statement in statements:
        if isinstance(statement, ast.Raise):
            return True
        if (
            isinstance(statement, ast.If)
            and statement.orelse
            and _block_guarantees_raise(statement.body)
            and _block_guarantees_raise(statement.orelse)
        ):
            return True
    return False


def _expression_roots(node: ast.AST) -> frozenset[str]:
    return frozenset(
        child.id for child in ast.walk(node) if isinstance(child, ast.Name)
    )


_REWARD_METADATA_WORDS = frozenset(
    {"cap", "channel", "decay", "id", "name", "registry", "source", "spec"}
)
_REGISTERED_REWARD_TYPE = (
    "autodidact",
    "culture",
    "reward_registry",
    "RegisteredReward",
)
_REWARD_REGISTRY_TYPE = (
    "autodidact",
    "culture",
    "reward_registry",
    "RewardRegistry",
)
_REWARD_ISSUER_TYPE = (
    "autodidact",
    "culture",
    "reward_registry",
    "RewardIssuer",
)
_REGISTRY_ISSUANCE_METHODS = frozenset({"issuer", "resolve"})
_REGISTRY_CONSUMPTION_METHODS = frozenset({"aggregate", "tensor"})
_CANONICAL_REGISTRY_ISSUANCE = frozenset(
    (*_REWARD_REGISTRY_TYPE, method) for method in _REGISTRY_ISSUANCE_METHODS
)
_CANONICAL_ISSUER_ISSUANCE = (*_REWARD_ISSUER_TYPE, "issue")


def _is_reward_identifier(value: str) -> bool:
    tokens = set(words(value))
    return bool(tokens & {"reward", "rewards"}) and not bool(
        tokens & _REWARD_METADATA_WORDS
    )


def _target_is_reward(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return _is_reward_identifier(node.id)
    if isinstance(node, ast.Attribute):
        return _is_reward_identifier(node.attr)
    if isinstance(node, ast.Subscript):
        key = node.slice
        return (
            isinstance(key, ast.Constant)
            and isinstance(key.value, str)
            and _is_reward_identifier(key.value)
        )
    if isinstance(node, (ast.Tuple, ast.List)):
        return any(_target_is_reward(item) for item in node.elts)
    return False


def _reward_consumers(source: SourceFile) -> tuple[ast.AST, ...]:
    consumers: list[ast.AST] = []
    assignment_attributes: set[ast.Attribute] = set()
    for node in ast.walk(source.tree):
        if isinstance(node, ast.Assign):
            if any(_target_is_reward(target) for target in node.targets):
                consumers.append(node)
            assignment_attributes.update(
                child
                for target in node.targets
                for child in ast.walk(target)
                if isinstance(child, ast.Attribute)
            )
        elif isinstance(node, ast.AnnAssign):
            if _target_is_reward(node.target):
                consumers.append(node)
            assignment_attributes.update(
                child
                for child in ast.walk(node.target)
                if isinstance(child, ast.Attribute)
            )
        elif isinstance(node, ast.arg) and _is_reward_identifier(node.arg):
            consumers.append(node)
        elif (
            isinstance(node, ast.keyword)
            and node.arg
            and _is_reward_identifier(node.arg)
        ):
            consumers.append(node)
        elif (
            isinstance(node, ast.Attribute)
            and node not in assignment_attributes
            and _is_reward_identifier(node.attr)
        ):
            consumers.append(node)
        elif isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        ) and _is_reward_identifier(node.name):
            consumers.append(node)
    return tuple(dict.fromkeys(consumers))


def _canonical_reward_findings(source: SourceFile) -> list[Finding]:
    """Activate exact registry/type flow once WP-10 defines its canonical API."""

    bindings = _unshadowed_import_bindings(source)
    findings: list[Finding] = []
    scoped_nodes: set[ast.AST] = set()

    for function in (
        node
        for node in ast.walk(source.tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ):
        safe_values: set[str] = set()
        registry_values: set[str] = set()
        issuer_values: set[str] = set()
        for argument in (
            *function.args.posonlyargs,
            *function.args.args,
            *function.args.kwonlyargs,
        ):
            annotation = resolved_parts(argument.annotation, bindings)
            if annotation == _REGISTERED_REWARD_TYPE:
                safe_values.add(argument.arg)
            if annotation == _REWARD_REGISTRY_TYPE:
                registry_values.add(argument.arg)
            if annotation == _REWARD_ISSUER_TYPE:
                issuer_values.add(argument.arg)
            if (
                _is_reward_identifier(argument.arg)
                and annotation != _REGISTERED_REWARD_TYPE
            ):
                findings.append(
                    Finding(
                        "G4",
                        "G4-UNREGISTERED-PARAMETER",
                        source.path,
                        argument.lineno,
                        "reward parameters must use canonical RegisteredReward",
                    )
                )

        function_nodes = tuple(_function_scope_nodes(function))
        scoped_nodes.update(function_nodes)
        scoped_nodes.add(function)
        findings.extend(
            _canonical_reward_scope_findings(
                source,
                nodes=function_nodes,
                bindings=bindings,
                safe_values=safe_values,
                registry_values=registry_values,
                issuer_values=issuer_values,
            )
        )

    unscoped_nodes = tuple(
        node for node in ast.walk(source.tree) if node not in scoped_nodes
    )
    findings.extend(
        _canonical_reward_scope_findings(
            source,
            nodes=unscoped_nodes,
            bindings=bindings,
            safe_values=set(),
            registry_values=set(),
            issuer_values=set(),
        )
    )
    return findings


def _canonical_reward_scope_findings(
    source: SourceFile,
    *,
    nodes: Sequence[ast.AST],
    bindings: dict[str, tuple[str, ...]],
    safe_values: set[str],
    registry_values: set[str],
    issuer_values: set[str],
) -> list[Finding]:
    findings: list[Finding] = []
    forbidden_issuance_calls: set[ast.Call] = set()
    for call in (node for node in nodes if isinstance(node, ast.Call)):
        parts = resolved_parts(call.func, bindings) or ()
        receiver = parts[-2] if len(parts) >= 2 else ""
        method = parts[-1] if parts else ""
        registry_issuance = (
            receiver in registry_values and method in _REGISTRY_ISSUANCE_METHODS
        ) or parts in _CANONICAL_REGISTRY_ISSUANCE
        issuer_issuance = (
            receiver in issuer_values and method == "issue"
        ) or parts == _CANONICAL_ISSUER_ISSUANCE
        if not (registry_issuance or issuer_issuance):
            continue
        forbidden_issuance_calls.add(call)
        findings.append(
            Finding(
                "G4",
                "G4-LEARNER-ISSUANCE",
                source.path,
                call.lineno,
                "learner modules cannot acquire issuers or issue rewards; consume "
                "RegisteredReward through RewardRegistry.tensor() or aggregate()",
            )
        )

    for node in nodes:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        value = node.value
        if value is None:
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if not any(_target_is_reward(target) for target in targets):
            continue
        if isinstance(value, ast.Name) and value.id in safe_values:
            continue
        if isinstance(value, ast.Call):
            parts = resolved_parts(value.func, bindings) or ()
            if parts == _REGISTERED_REWARD_TYPE:
                findings.append(
                    Finding(
                        "G4",
                        "G4-LEARNER-CONSTRUCTOR",
                        source.path,
                        node.lineno,
                        "learners cannot construct RegisteredReward directly",
                    )
                )
                continue
            if value in forbidden_issuance_calls:
                continue
            receiver = parts[-2] if len(parts) >= 2 else ""
            if (
                receiver in registry_values
                and parts[-1] in _REGISTRY_CONSUMPTION_METHODS
            ):
                continue
        findings.append(
            Finding(
                "G4",
                "G4-UNREGISTERED-REWARD",
                source.path,
                node.lineno,
                "reward assignment is not produced by canonical RewardRegistry",
            )
        )
    return findings


def _function_scope_nodes(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[ast.AST, ...]:
    """Return nodes owned by ``function`` without crossing nested scopes."""

    class FunctionScopeVisitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.items: list[ast.AST] = []

        def generic_visit(self, node: ast.AST) -> None:
            if node is not function:
                self.items.append(node)
            super().generic_visit(node)

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
            if node is function:
                self.generic_visit(node)

        def visit_AsyncFunctionDef(  # noqa: N802
            self, node: ast.AsyncFunctionDef
        ) -> None:
            if node is function:
                self.generic_visit(node)

        def visit_ClassDef(self, node: ast.ClassDef) -> None:  # noqa: N802
            return

        def visit_Lambda(self, node: ast.Lambda) -> None:  # noqa: N802
            return

    visitor = FunctionScopeVisitor()
    visitor.visit(function)
    return tuple(visitor.items)


def _assigned_names(node: ast.AST) -> Iterable[str]:
    if isinstance(node, ast.Name):
        yield node.id
    elif isinstance(node, (ast.Tuple, ast.List)):
        for item in node.elts:
            yield from _assigned_names(item)


def _acceptance_sections_for_test(source: SourceFile, root: Path) -> tuple[str, ...]:
    tests_root = root / "tests"
    try:
        relative = source.path.relative_to(tests_root)
    except ValueError:
        relative = source.path
    tokens = {token for part in relative.with_suffix("").parts for token in words(part)}
    sections: set[str] = set()
    aliases = {
        "device_sm64": ({"device"}, {"sm64"}),
        "substrate": ({"substrate"},),
        "worldmodel": ({"worldmodel"}, {"world", "model"}),
        "actor": ({"actor"},),
        "culture": ({"culture"},),
        "judges": ({"judge"}, {"judges"}),
        "selfplay": ({"selfplay"}, {"self", "play"}),
        "memory": ({"memory"},),
        "eval": ({"eval"}, {"evalx"}),
        "tripwires": ({"tripwire"}, {"tripwires"}, {"orchestrator"}),
        "milestones": ({"milestone"}, {"milestones"}),
    }
    for section, alternatives in aliases.items():
        if any(required <= tokens for required in alternatives):
            sections.add(section)
    if "judges" in sections:
        sections.add("tripwires")
    if "eval" in sections:
        sections.add("milestones")
    if "orchestrator" in tokens:
        sections.update({"eval", "milestones", "tripwires"})
    return tuple(sorted(sections))


def _acceptance_test_findings(
    source: SourceFile,
    *,
    sections: Sequence[str],
    config: Mapping[object, object],
) -> list[Finding]:
    configured = {
        (section, key): value
        for section in sections
        for key, value in _numeric_mapping(config.get(section)).items()
    }
    if not configured:
        return []
    bindings = _unshadowed_import_bindings(source)
    findings: list[Finding] = []

    for call in (node for node in ast.walk(source.tree) if isinstance(node, ast.Call)):
        if not _is_canonical_threshold_call(call, bindings):
            continue
        reference = _threshold_call_reference(call, bindings)
        if reference not in configured:
            findings.append(
                Finding(
                    "G5",
                    "G5-THRESHOLD-REFERENCE",
                    source.path,
                    call.lineno,
                    "threshold() must use literal section/key values from this acceptance suite",
                )
            )

    module_assignments = _scope_assignments(source.tree.body)
    for function in (
        node
        for node in ast.walk(source.tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ):
        assignments = dict(module_assignments)
        assignments.update(_local_assignments(function))
        threshold_names = _threshold_bound_names(assignments, bindings, configured)
        context = set(words(function.name))
        for assertion in (
            node for node in ast.walk(function) if isinstance(node, ast.Assert)
        ):
            for compare in (
                node
                for node in ast.walk(assertion.test)
                if isinstance(node, ast.Compare)
            ):
                finding = _comparison_threshold_finding(
                    source,
                    compare,
                    bindings=bindings,
                    assignments=assignments,
                    threshold_names=threshold_names,
                    configured=configured,
                    context=context,
                )
                if finding is not None:
                    findings.append(finding)
    return list(dict.fromkeys(findings))


def _numeric_mapping(value: object) -> dict[str, int | float]:
    if not isinstance(value, Mapping):
        return {}
    return {
        key: item
        for key, item in value.items()
        if isinstance(key, str)
        and isinstance(item, (int, float))
        and not isinstance(item, bool)
        and math.isfinite(item)
    }


def _scope_assignments(
    statements: Sequence[ast.stmt],
) -> dict[str, tuple[ast.AST, ...]]:
    found: dict[str, list[ast.AST]] = {}
    for statement in statements:
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                for name in _assigned_names(target):
                    found.setdefault(name, []).append(statement.value)
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            for name in _assigned_names(statement.target):
                found.setdefault(name, []).append(statement.value)
    return {name: tuple(values) for name, values in found.items()}


def _is_canonical_threshold_call(
    node: ast.Call,
    bindings: Mapping[str, tuple[str, ...]],
) -> bool:
    return resolved_parts(node.func, dict(bindings)) == (
        "ci_guards",
        "acceptance",
        "threshold",
    )


def _threshold_call_reference(
    node: ast.Call,
    bindings: Mapping[str, tuple[str, ...]],
) -> tuple[str, str] | None:
    if not _is_canonical_threshold_call(node, bindings) or len(node.args) < 2:
        return None
    section, key = node.args[:2]
    if not (
        isinstance(section, ast.Constant)
        and isinstance(section.value, str)
        and isinstance(key, ast.Constant)
        and isinstance(key.value, str)
    ):
        return None
    return section.value, key.value


def _threshold_bound_names(
    assignments: Mapping[str, tuple[ast.AST, ...]],
    bindings: Mapping[str, tuple[str, ...]],
    configured: Mapping[tuple[str, str], int | float],
) -> dict[str, tuple[str, str]]:
    bound: dict[str, tuple[str, str]] = {}
    changed = True
    while changed:
        changed = False
        for name, values in assignments.items():
            references: list[tuple[str, str] | None] = []
            for value in values:
                if isinstance(value, ast.Call):
                    references.append(_threshold_call_reference(value, bindings))
                elif isinstance(value, ast.Name):
                    references.append(bound.get(value.id))
                else:
                    references.append(None)
            concrete = {reference for reference in references if reference is not None}
            if (
                references
                and len(concrete) == 1
                and all(reference is not None for reference in references)
            ):
                reference = concrete.pop()
                if reference in configured and bound.get(name) != reference:
                    bound[name] = reference
                    changed = True
    return bound


def _threshold_expression_reference(
    node: ast.AST,
    *,
    bindings: Mapping[str, tuple[str, ...]],
    threshold_names: Mapping[str, tuple[str, str]],
) -> tuple[str, str] | None:
    if isinstance(node, ast.Call):
        return _threshold_call_reference(node, bindings)
    if isinstance(node, ast.Name):
        return threshold_names.get(node.id)
    return None


def _constant_number(
    node: ast.AST,
    assignments: Mapping[str, tuple[ast.AST, ...]],
    seen: frozenset[str] = frozenset(),
) -> int | float | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _constant_number(node.operand, assignments, seen)
        if value is not None:
            return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.Name) and node.id not in seen:
        values = assignments.get(node.id, ())
        resolved = [
            _constant_number(expression, assignments, seen | {node.id})
            for expression in values
        ]
        constants = {value for value in resolved if value is not None}
        if (
            values
            and all(value is not None for value in resolved)
            and len(constants) == 1
        ):
            return constants.pop()
    return None


def _comparison_threshold_finding(
    source: SourceFile,
    compare: ast.Compare,
    *,
    bindings: Mapping[str, tuple[str, ...]],
    assignments: Mapping[str, tuple[ast.AST, ...]],
    threshold_names: Mapping[str, tuple[str, str]],
    configured: Mapping[tuple[str, str], int | float],
    context: set[str],
) -> Finding | None:
    operands = [compare.left, *compare.comparators]
    for index, operator in enumerate(compare.ops):
        left, right = operands[index], operands[index + 1]
        left_reference = _threshold_expression_reference(
            left, bindings=bindings, threshold_names=threshold_names
        )
        right_reference = _threshold_expression_reference(
            right, bindings=bindings, threshold_names=threshold_names
        )
        candidate = _acceptance_comparison_candidate(
            left,
            right,
            operator,
            left_reference=left_reference,
            right_reference=right_reference,
            assignments=assignments,
            configured=configured,
            context=context,
        )
        if candidate is None:
            continue
        expected, limit = candidate
        reference = _threshold_expression_reference(
            limit, bindings=bindings, threshold_names=threshold_names
        )
        if reference is None:
            return Finding(
                "G5",
                "G5-THRESHOLD-SOURCE",
                source.path,
                compare.lineno,
                "acceptance limits must come from ci_guards.acceptance.threshold()",
            )
        if reference != expected:
            return Finding(
                "G5",
                "G5-THRESHOLD-MISMATCH",
                source.path,
                compare.lineno,
                f"metric expects threshold {expected[0]}.{expected[1]}, "
                f"not {reference[0]}.{reference[1]}",
            )
    return None


def _acceptance_comparison_candidate(
    left: ast.AST,
    right: ast.AST,
    operator: ast.cmpop,
    *,
    left_reference: tuple[str, str] | None,
    right_reference: tuple[str, str] | None,
    assignments: Mapping[str, tuple[ast.AST, ...]],
    configured: Mapping[tuple[str, str], int | float],
    context: set[str],
) -> tuple[tuple[str, str], ast.AST] | None:
    key_words = {
        coordinate: set(words(coordinate[1]))
        - {"max", "min", "maximum", "minimum", "target", "ms", "seconds"}
        for coordinate in configured
    }
    left_words = set(expression_words(left))
    right_words = set(expression_words(right))
    referenced = right_reference or left_reference
    forced_side = (
        True
        if right_reference is not None and left_reference is None
        else False
        if left_reference is not None and right_reference is None
        else None
    )
    ranked: list[tuple[int, tuple[str, str], bool]] = []
    for coordinate, significant in key_words.items():
        left_context = int(bool(left_words) and bool(context & significant))
        right_context = int(bool(right_words) and bool(context & significant))
        left_score = len(left_words & significant) + left_context
        right_score = len(right_words & significant) + right_context
        if forced_side is True and left_score:
            ranked.append((left_score, coordinate, True))
        elif forced_side is False and right_score:
            ranked.append((right_score, coordinate, False))
        elif forced_side is None:
            if left_score > right_score:
                ranked.append((left_score, coordinate, True))
            elif right_score > left_score:
                ranked.append((right_score, coordinate, False))
    if ranked:
        _score, coordinate, measured_is_left = max(ranked)
    elif referenced in configured and forced_side is not None:
        coordinate = referenced
        measured_is_left = forced_side
    else:
        return None

    measured_operator = operator if measured_is_left else _invert_comparison(operator)
    key_tokens = set(words(coordinate[1]))
    limit = right if measured_is_left else left
    limit_number = _constant_number(limit, assignments)
    limit_role = bool(
        set(expression_words(limit))
        & {"bound", "budget", "ceiling", "floor", "limit", "maximum", "minimum"}
    )
    limit_is_explicit = (
        left_reference is not None
        or right_reference is not None
        or limit_number is not None
        or limit_role
    )
    if not limit_is_explicit:
        return None
    if (
        limit_number in {0, 1}
        and limit_number != configured[coordinate]
        and left_reference is None
        and right_reference is None
        and not limit_role
    ):
        return None
    if "max" in key_tokens:
        acceptance_direction = isinstance(measured_operator, (ast.Lt, ast.LtE))
    elif "min" in key_tokens:
        acceptance_direction = isinstance(measured_operator, (ast.Gt, ast.GtE))
    else:
        acceptance_direction = isinstance(measured_operator, (ast.Eq, ast.NotEq))
    if isinstance(measured_operator, (ast.Eq, ast.NotEq)):
        acceptance_direction = (
            left_reference is not None
            or right_reference is not None
            or limit_role
            or limit_number == configured[coordinate]
        )
    return (coordinate, limit) if acceptance_direction else None


def _invert_comparison(operator: ast.cmpop) -> ast.cmpop:
    inverse: dict[type[ast.cmpop], type[ast.cmpop]] = {
        ast.Lt: ast.Gt,
        ast.LtE: ast.GtE,
        ast.Gt: ast.Lt,
        ast.GtE: ast.LtE,
        ast.Eq: ast.Eq,
        ast.NotEq: ast.NotEq,
    }
    return inverse.get(type(operator), type(operator))()


def _is_module_within(module: str, package: str) -> bool:
    return module == package or module.startswith(package + ".")


GUARDS: tuple[tuple[str, Guard], ...] = (
    ("G1", check_observation_purity),
    ("G2", check_privileged_access),
    ("G3", check_provenance),
    ("G4", check_reward_flow),
    ("G5", check_acceptance_integrity),
)


__all__ = [
    "GUARDS",
    "check_acceptance_integrity",
    "check_observation_purity",
    "check_privileged_access",
    "check_provenance",
    "check_reward_flow",
]
