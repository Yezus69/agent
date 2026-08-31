from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import math

import pytest
import torch

from autodidact.culture.reward_registry import (
    CheckerSource,
    IntrinsicSource,
    RegisteredReward,
    RewardIssuer,
    RewardRegistry,
    VLMVerdictSource,
)

CHECKER_DIGEST = "a" * 64


def test_sources_are_closed_typed_and_validate_their_identifiers() -> None:
    checker = CheckerSource(
        checker_id="sm64/star_count_delta@v3",
        validation_digest=CHECKER_DIGEST,
    )
    verdict = VLMVerdictSource(verdict_id="sm64/mountain-star")
    intrinsic = IntrinsicSource(signal="world_model_ensemble_disagreement")

    assert checker.kind == "checker_id"
    assert verdict.kind == "vlm_verdict"
    assert intrinsic.kind == "intrinsic"

    with pytest.raises(ValueError, match="checker_id"):
        CheckerSource(checker_id=" ", validation_digest=CHECKER_DIGEST)
    with pytest.raises(ValueError, match="SHA-256"):
        CheckerSource(checker_id="checker@v1", validation_digest="A" * 64)
    with pytest.raises(ValueError, match="verdict_id"):
        VLMVerdictSource(verdict_id=" leading")
    with pytest.raises(ValueError, match="signal"):
        IntrinsicSource(signal="")


def test_registration_is_exact_idempotent_and_returns_immutable_handle() -> None:
    registry = RewardRegistry()
    source = CheckerSource("sm64/star_count_delta@v3", CHECKER_DIGEST)

    first = registry.register("star", source, cap=2, decay=1)
    again = registry.register(
        "star",
        CheckerSource("sm64/star_count_delta@v3", CHECKER_DIGEST),
        cap=2.0,
        decay=1.0,
    )

    assert again is first
    assert registry.registration("star") is first
    assert registry.registrations() == (first,)
    assert first.source_kind == "checker_id"
    with pytest.raises(FrozenInstanceError):
        first.cap = 3.0  # type: ignore[misc]


@pytest.mark.parametrize(
    ("replacement", "cap", "decay"),
    [
        (VLMVerdictSource("star"), 2.0, 1.0),
        (CheckerSource("sm64/star_count_delta@v3", "b" * 64), 2.0, 1.0),
        (CheckerSource("sm64/star_count_delta@v3", CHECKER_DIGEST), 3.0, 1.0),
        (CheckerSource("sm64/star_count_delta@v3", CHECKER_DIGEST), 2.0, 0.9),
    ],
)
def test_registration_rejects_conflicts(
    replacement: object,
    cap: float,
    decay: float,
) -> None:
    registry = RewardRegistry()
    registry.register(
        "star",
        CheckerSource("sm64/star_count_delta@v3", CHECKER_DIGEST),
        cap=2.0,
        decay=1.0,
    )

    with pytest.raises(ValueError, match="already registered"):
        registry.register(  # type: ignore[arg-type]
            "star",
            replacement,
            cap=cap,
            decay=decay,
        )


@pytest.mark.parametrize("cap", [0.0, -1.0, math.inf, -math.inf, math.nan])
def test_registration_requires_a_finite_positive_cap(cap: float) -> None:
    registry = RewardRegistry()
    with pytest.raises(ValueError):
        registry.register(
            "star",
            VLMVerdictSource("star"),
            cap=cap,
            decay=1.0,
        )


def test_decay_is_explicit_bounded_and_strict_for_intrinsic_sources() -> None:
    registry = RewardRegistry()
    for invalid in (0.0, -0.5, 1.1, math.inf, math.nan):
        with pytest.raises(ValueError):
            registry.register(
                f"verdict-{invalid!r}",
                VLMVerdictSource("goal-family"),
                cap=1.0,
                decay=invalid,
            )

    with pytest.raises(ValueError, match="strictly less"):
        registry.register(
            "novelty",
            IntrinsicSource("ensemble_disagreement"),
            cap=1.0,
            decay=1.0,
        )
    registered = registry.register(
        "novelty",
        IntrinsicSource("ensemble_disagreement"),
        cap=1.0,
        decay=0.999,
    )
    assert registered.decay == 0.999


def test_registration_rejects_unbound_or_open_ended_sources() -> None:
    registry = RewardRegistry()
    with pytest.raises(TypeError, match="source"):
        registry.register(  # type: ignore[arg-type]
            "novelty",
            "intrinsic",
            cap=1.0,
            decay=0.9,
        )


def test_issuer_caps_decays_and_materialization_preserves_autograd() -> None:
    registry = RewardRegistry()
    channel = registry.register(
        "novelty",
        IntrinsicSource("ensemble_disagreement"),
        cap=2.0,
        decay=0.5,
    )
    raw = torch.tensor([-10.0, -1.0, 1.0, 10.0], requires_grad=True)
    issuer = registry.issuer(channel)

    reward = issuer.issue(raw, step=2)

    assert not hasattr(registry, "resolve")
    assert isinstance(issuer, RewardIssuer)
    assert issuer.channel is channel
    assert registry.issuer("novelty") is issuer
    assert isinstance(reward, RegisteredReward)
    assert reward.channels == ("novelty",)
    assert reward.steps == (2,)
    torch.testing.assert_close(
        registry.tensor(reward),
        torch.tensor([-0.5, -0.25, 0.25, 0.5]),
    )
    with pytest.raises(ValueError, match="not issued by this registry"):
        replace(issuer).issue(torch.zeros(1), step=0)
    registry.tensor(reward).sum().backward()
    torch.testing.assert_close(raw.grad, torch.tensor([0.0, 0.25, 0.25, 0.0]))


@pytest.mark.parametrize(
    "value",
    [
        torch.tensor(float("nan")),
        torch.tensor(float("inf")),
        torch.tensor(float("-inf")),
        torch.tensor([0.0, float("nan")]),
    ],
)
def test_issuer_rejects_nonfinite_tensor_values(value: torch.Tensor) -> None:
    registry = RewardRegistry()
    channel = registry.register(
        "verdict",
        VLMVerdictSource("goal-family"),
        cap=1.0,
        decay=1.0,
    )
    with pytest.raises(ValueError, match="finite"):
        registry.issuer(channel).issue(value, step=0)


def test_issuer_requires_a_real_tensor_and_explicit_nonnegative_step() -> None:
    registry = RewardRegistry()
    channel = registry.register(
        "verdict",
        VLMVerdictSource("goal-family"),
        cap=1.0,
        decay=1.0,
    )

    issuer = registry.issuer(channel)
    with pytest.raises(TypeError, match="torch.Tensor"):
        issuer.issue([1.0], step=0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="floating-point"):
        issuer.issue(torch.tensor([1]), step=0)
    with pytest.raises(ValueError, match="nonnegative integer"):
        issuer.issue(torch.tensor([1.0]), step=-1)
    with pytest.raises(TypeError):
        issuer.issue(torch.tensor([1.0]))  # type: ignore[call-arg]


def test_materialization_returns_independent_clones_and_hides_canonical_tensor() -> (
    None
):
    registry = RewardRegistry()
    channel = registry.register(
        "verdict",
        VLMVerdictSource("goal-family"),
        cap=1.0,
        decay=1.0,
    )
    reward = registry.issuer(channel).issue(torch.tensor([0.5]), step=0)

    with pytest.raises(AttributeError):
        getattr(reward, "tensor")
    assert not hasattr(reward, "_tensor")
    with pytest.raises(TypeError):
        replace(reward, _tensor=torch.tensor([1000.0]))
    copied_wrapper = replace(reward)
    with pytest.raises(ValueError, match="not issued by this registry"):
        registry.tensor(copied_wrapper)
    with pytest.raises(ValueError, match="not issued by this registry"):
        registry.aggregate([copied_wrapper])
    reconstructed = RegisteredReward(
        _entries=reward._entries,
        _registry_token=reward._registry_token,
    )
    with pytest.raises(ValueError, match="not issued by this registry"):
        registry.tensor(reconstructed)

    mutated = registry.tensor(reward)
    mutated.fill_(1000.0)

    torch.testing.assert_close(registry.tensor(reward), torch.tensor([0.5]))
    torch.testing.assert_close(
        registry.tensor(registry.aggregate([reward])),
        torch.tensor([0.5]),
    )


def test_wrapper_metadata_tampering_cannot_replace_canonical_provenance() -> None:
    registry = RewardRegistry()
    original = registry.register(
        "original",
        VLMVerdictSource("original-family"),
        cap=1.0,
        decay=1.0,
    )
    replacement = registry.register(
        "replacement",
        VLMVerdictSource("replacement-family"),
        cap=1.0,
        decay=1.0,
    )
    reward = registry.issuer(original).issue(torch.tensor([0.5]), step=0)
    registry.suspend(original)

    object.__setattr__(reward, "_entries", ((replacement, 0),))

    with pytest.raises(ValueError, match="metadata was modified"):
        registry.tensor(reward)
    with pytest.raises(ValueError, match="metadata was modified"):
        registry.aggregate([reward])


def test_aggregate_keeps_provenance_and_autograd() -> None:
    registry = RewardRegistry()
    checker = registry.register(
        "star",
        CheckerSource("sm64/star_count_delta@v3", CHECKER_DIGEST),
        cap=1.0,
        decay=1.0,
    )
    verdict = registry.register(
        "verdict",
        VLMVerdictSource("mountain-star"),
        cap=2.0,
        decay=0.5,
    )
    first = torch.tensor([0.25, 0.75], requires_grad=True)
    second = torch.tensor([1.0, 2.0], requires_grad=True)

    total = registry.aggregate(
        [
            registry.issuer(verdict).issue(second, step=1),
            registry.issuer(checker).issue(first, step=0),
        ]
    )

    assert total.channels == ("star", "verdict")
    assert total.steps == (0, 1)
    torch.testing.assert_close(registry.tensor(total), torch.tensor([0.75, 1.75]))
    registry.tensor(total).sum().backward()
    torch.testing.assert_close(first.grad, torch.ones(2))
    torch.testing.assert_close(second.grad, torch.full((2,), 0.5))


def test_aggregate_rejects_foreign_empty_and_incompatible_rewards() -> None:
    first_registry = RewardRegistry()
    second_registry = RewardRegistry()
    first_channel = first_registry.register(
        "verdict",
        VLMVerdictSource("goal-family"),
        cap=1.0,
        decay=1.0,
    )
    second_channel = second_registry.register(
        "verdict",
        VLMVerdictSource("goal-family"),
        cap=1.0,
        decay=1.0,
    )
    local = first_registry.issuer(first_channel).issue(torch.zeros(2), step=0)
    foreign = second_registry.issuer(second_channel).issue(torch.zeros(2), step=0)

    with pytest.raises(ValueError, match="at least one"):
        first_registry.aggregate([])
    with pytest.raises(ValueError, match="different registry"):
        first_registry.aggregate([foreign])
    with pytest.raises(ValueError, match="different registry"):
        first_registry.tensor(foreign)
    with pytest.raises(ValueError, match="identical shapes"):
        first_registry.aggregate(
            [
                local,
                first_registry.issuer(first_channel).issue(torch.zeros(3), step=0),
            ]
        )
    with pytest.raises(ValueError, match="at most once"):
        first_registry.aggregate([local, local])


def test_aggregate_rejects_a_nonfinite_sum() -> None:
    registry = RewardRegistry()
    cap = float(torch.finfo(torch.float16).max)
    first = registry.register(
        "first",
        VLMVerdictSource("first-family"),
        cap=cap,
        decay=1.0,
    )
    second = registry.register(
        "second",
        VLMVerdictSource("second-family"),
        cap=cap,
        decay=1.0,
    )
    value = torch.tensor(cap, dtype=torch.float16)

    with pytest.raises(ValueError, match="finite"):
        registry.aggregate(
            [
                registry.issuer(first).issue(value, step=0),
                registry.issuer(second).issue(value, step=0),
            ]
        )


def test_suspension_is_idempotent_and_blocks_issuance_materialization_and_aggregation() -> (
    None
):
    registry = RewardRegistry()
    channel = registry.register(
        "star",
        CheckerSource("sm64/star_count_delta@v3", CHECKER_DIGEST),
        cap=1.0,
        decay=1.0,
    )
    issuer = registry.issuer(channel)
    issued_before_suspension = issuer.issue(torch.tensor(1.0), step=0)

    registry.suspend(channel)
    registry.suspend("star")

    assert registry.is_suspended(channel)
    with pytest.raises(RuntimeError, match="suspended"):
        issuer.issue(torch.tensor(1.0), step=0)
    with pytest.raises(RuntimeError, match="suspended"):
        registry.tensor(issued_before_suspension)
    with pytest.raises(RuntimeError, match="suspended"):
        registry.aggregate([issued_before_suspension])


def test_exact_registration_is_thread_safe() -> None:
    registry = RewardRegistry()
    source = VLMVerdictSource("goal-family")

    def register_once(_index: int) -> object:
        return registry.register("verdict", source, cap=1.0, decay=1.0)

    with ThreadPoolExecutor(max_workers=8) as pool:
        handles = tuple(pool.map(register_once, range(64)))

    assert all(handle is handles[0] for handle in handles)
    assert len(registry.registrations()) == 1


def test_suspended_channel_issues_and_materializes_exactly_zero_credit() -> None:
    registry = RewardRegistry()
    channel = registry.register(
        "intrinsic.zero-under-suspension",
        IntrinsicSource("zero-under-suspension"),
        cap=1.0,
        decay=0.5,
    )
    issuer = registry.issuer(channel)
    registry.suspend(channel)

    with pytest.raises(RuntimeError, match="suspended"):
        issuer.issue(torch.tensor([0.5, 0.0]), step=0)

    zero = issuer.issue(torch.zeros(3), step=0)
    value = registry.tensor(zero)
    assert value.shape == (3,)
    assert bool((value == 0.0).all().item())
    total = registry.aggregate([zero])
    assert bool((registry.tensor(total) == 0.0).all().item())
