"""Focused positive and red-team tests for architecture guards G1-G5."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from ci_guards.acceptance import threshold
from ci_guards.check import main, run_checks
from ci_guards.guards import (
    check_acceptance_integrity,
    check_observation_purity,
    check_privileged_access,
    check_provenance,
    check_reward_flow,
)
from ci_guards.model import Finding, Repository

REPO_ROOT = Path(__file__).resolve().parents[1]
RED_TEAM = REPO_ROOT / "tests" / "fixtures" / "ci_guards" / "red_team"


def _codes(
    fixture: str,
    checker: Callable[[Repository], list[Finding]],
) -> set[str]:
    repository = Repository.load(RED_TEAM / fixture)
    findings = checker(repository)
    return {finding.code for finding in findings}


def _findings(
    fixture: str,
    checker: Callable[[Repository], list[Finding]],
) -> list[Finding]:
    return checker(Repository.load(RED_TEAM / fixture))


def test_current_autodidact_scaffold_satisfies_every_guard() -> None:
    assert run_checks(REPO_ROOT) == ()


def test_pull_request_workflow_enforces_guards_and_their_red_team_tests() -> None:
    workflow_path = REPO_ROOT / ".github" / "workflows" / "ci-guards.yml"
    workflow = yaml.load(
        workflow_path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader
    )

    assert "pull_request" in workflow["on"]
    steps = workflow["jobs"]["ci-guards"]["steps"]
    commands = {step.get("run") for step in steps}
    assert "python -m ci_guards.check" in commands
    assert "python -m pytest tests -q" in commands


def test_g1_catches_canonical_type_local_mapping_and_fallthrough_bypasses() -> None:
    findings = _findings("g1_observation", check_observation_purity)
    assert {
        "G1-ADAPTER-EXTRA",
        "G1-ADAPTER-RETURN-TYPE",
        "G1-ADAPTER-RETURN-VALUE",
        "G1-ADAPTER-FALLTHROUGH",
    } <= {finding.code for finding in findings}
    assert any(finding.path.name == "rebound_adapter.py" for finding in findings)
    assert all(
        finding.path.name not in {"packet_reader.py", "protocol.py"}
        for finding in findings
    )


def test_g2_catches_imports_dynamic_imports_and_device_reexports() -> None:
    findings = _findings("g2_privileged", check_privileged_access)
    assert {
        "G2-PRIVILEGED-IMPORT",
        "G2-DYNAMIC-IMPORT",
        "G2-PRIVILEGED-REEXPORT",
    } <= {finding.code for finding in findings}
    assert any(finding.path.name == "transitive_facade.py" for finding in findings)
    assert all(finding.path.name != "safe_adapter.py" for finding in findings)


def test_g3_catches_external_provenance_ingest_and_dataset_paths() -> None:
    assert {
        "G3-SOURCE-ENUM",
        "G3-SOURCE-TYPE",
        "G3-INGEST-PROVENANCE",
        "G3-DATASET-IMPORT",
        "G3-DATASET-DEPENDENCY",
    } <= _codes("g3_provenance", check_provenance)
    dataset_findings = [
        finding
        for finding in _findings("g3_provenance", check_provenance)
        if finding.code == "G3-DATASET-IMPORT"
    ]
    assert {finding.path.name for finding in dataset_findings} == {
        "dynamic_download.py",
        "download_gameplay.py",
    }
    ingest_findings = [
        finding
        for finding in _findings("g3_provenance", check_provenance)
        if finding.code == "G3-INGEST-PROVENANCE"
    ]
    assert len(ingest_findings) == 2


def test_g3_requires_ingest_boundary_for_publish_style_replay_sinks() -> None:
    assert "G3-INGEST-ENTRYPOINT" in _codes("g3_publish_sink", check_provenance)


def test_g4_rejects_fake_registry_and_attribute_reward_before_wp10() -> None:
    codes = _codes("g4_reward", check_reward_flow)
    assert "G4-REGISTRY-MISSING" in codes
    assert "G4-REWARD-CONSUMER" in codes


def test_g4_does_not_trust_fake_receiver_after_registry_types_exist() -> None:
    codes = _codes("g4_fake_registry_with_api", check_reward_flow)
    assert "G4-UNREGISTERED-REWARD" in codes


def _write_g4_learner_fixture(
    root: Path,
    expression: str,
    *,
    registry_annotation: str = "RewardRegistry",
    module_prelude: str = "",
) -> None:
    registry = root / "src" / "autodidact" / "culture" / "reward_registry.py"
    learner = root / "src" / "autodidact" / "worldmodel" / "learner.py"
    registry.parent.mkdir(parents=True)
    learner.parent.mkdir(parents=True)
    registry.write_text(
        """\
class RegisteredReward:
    pass

class RewardIssuer:
    def issue(self, value):
        return RegisteredReward()

class RewardRegistry:
    def register(self, channel, source, cap, decay):
        return None

    def resolve(self, channel, value, step):
        return RegisteredReward()

    def issuer(self, channel):
        return RewardIssuer()

    def aggregate(self, rewards):
        return RegisteredReward()

    def tensor(self, reward):
        return object()
""",
        encoding="utf-8",
    )
    learner.write_text(
        "from autodidact.culture.reward_registry import (\n"
        "    RegisteredReward,\n"
        "    RewardIssuer,\n"
        "    RewardRegistry,\n"
        ")\n\n"
        f"{module_prelude}"
        "def learn(\n"
        f"    registry: {registry_annotation},\n"
        "    issuer: RewardIssuer,\n"
        "    registered: RegisteredReward,\n"
        "    value: object,\n"
        ") -> object:\n"
        f"    {expression}\n"
        "    return None\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    "expression",
    [
        "credit = registry.resolve('verified', value, step=0)",
        "return issuer.issue(value)",
        "credit_source = registry.issuer('verified')",
        "credit = registry.issuer('verified').issue(value)",
    ],
)
def test_g4_forbids_learner_side_reward_issuance(
    tmp_path: Path,
    expression: str,
) -> None:
    _write_g4_learner_fixture(tmp_path, expression)

    findings = check_reward_flow(Repository.load(tmp_path))

    assert [finding.code for finding in findings].count("G4-LEARNER-ISSUANCE") == 1


@pytest.mark.parametrize(
    "expression",
    [
        "reward = registry.tensor(registered)",
        "reward = registry.aggregate([registered])",
        "reward = registry.tensor(registry.aggregate([registered]))",
    ],
)
def test_g4_accepts_registry_consumption_of_registered_rewards(
    tmp_path: Path,
    expression: str,
) -> None:
    _write_g4_learner_fixture(tmp_path, expression)

    assert check_reward_flow(Repository.load(tmp_path)) == []


def test_g4_does_not_leak_canonical_receiver_names_between_functions(
    tmp_path: Path,
) -> None:
    _write_g4_learner_fixture(
        tmp_path,
        "reward = registry.tensor(registered)",
        registry_annotation="object",
        module_prelude=(
            "def establish_canonical_name(registry: RewardRegistry) -> None:\n"
            "    return None\n\n"
        ),
    )

    codes = {finding.code for finding in check_reward_flow(Repository.load(tmp_path))}

    assert "G4-UNREGISTERED-REWARD" in codes


def test_g5_catches_local_limit_in_prefixed_split_test_without_boundary_noise() -> None:
    findings = _findings("g5_acceptance", check_acceptance_integrity)
    source_findings = [
        finding for finding in findings if finding.code == "G5-THRESHOLD-SOURCE"
    ]
    assert len(source_findings) == 1
    assert source_findings[0].path.name == "test_actor_latency_limits.py"
    assert source_findings[0].line == 9


def test_acceptance_helper_reads_the_canonical_yaml() -> None:
    assert threshold("actor", "act_latency_p99_max_ms", root=REPO_ROOT) == 35.0


def test_cli_returns_nonzero_and_addresses_red_team_source(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(
        [
            "--root",
            str(RED_TEAM / "g2_privileged"),
            "--guard",
            "G2",
        ]
    )
    output = capsys.readouterr().out
    assert exit_code == 1
    assert "G2-PRIVILEGED-IMPORT" in output
    assert "src/autodidact/actor/policy.py:1" in output
