from __future__ import annotations

import torch
from torch import nn

import autodidact.actor.service as service_module
from autodidact.actor.policy import (
    GOAL_TOKEN_DIM,
    PAD_ACTION_DIM,
    GoalConditionedActor,
    action_vectors_to_contracts,
    contracts_to_action_vectors,
)
from autodidact.actor.service import LatentBatch, PActPipeline, PActRequest


def test_device_canonicalization_matches_exact_public_action_round_trip() -> None:
    rows = (
        (-1.75, 1.75, 0.0, 0.49, 0.5, 0.51, -2.0, 2.0),
        (0.123456789123, -0.987654321987, 1.0, 0.0, 0.75, 0.25, 0.5, 0.5),
    )
    for dtype in (torch.bfloat16, torch.float32, torch.float64):
        vectors = torch.zeros((2, PAD_ACTION_DIM), dtype=dtype)
        vectors[:, : len(rows[0])] = torch.tensor(rows, dtype=dtype)

        actions = action_vectors_to_contracts(vectors)
        expected = contracts_to_action_vectors(actions, dtype=dtype)
        actual = service_module._canonical_executed_vectors(vectors)

        assert actual.device == vectors.device
        assert actual.dtype == dtype
        assert torch.equal(actual, expected)


def test_trace_columns_are_one_owned_exact_float32_materialization() -> None:
    first = torch.arange(12, dtype=torch.float64).reshape(3, 4)
    second = (torch.arange(6, dtype=torch.bfloat16) + 20).reshape(3, 2)
    expected_first = first.to(dtype=torch.float32).clone()
    expected_second = second.to(dtype=torch.float32).clone()

    materialized = service_module._materialize_trace_columns(first, second)

    assert len(materialized) == 2
    assert torch.equal(materialized[0], expected_first)
    assert torch.equal(materialized[1], expected_second)
    assert all(value.device.type == "cpu" for value in materialized)
    assert all(value.dtype == torch.float32 for value in materialized)
    assert len({value.untyped_storage().data_ptr() for value in materialized}) == 1

    first.zero_()
    second.zero_()
    assert torch.equal(materialized[0], expected_first)
    assert torch.equal(materialized[1], expected_second)


class _Encoder(nn.Module):
    def forward(self, frames_u8: torch.Tensor) -> torch.Tensor:
        means = frames_u8.to(dtype=torch.float32).mean(dim=(1, 2, 3, 4))
        return means[:, None].repeat(1, 512)


class _Stepper:
    def __init__(self) -> None:
        self.priors: list[torch.Tensor] = []

    def step(
        self,
        embeddings: torch.Tensor,
        previous_actions: torch.Tensor,
        is_first: torch.Tensor,
        states: tuple[object | None, ...],
    ) -> LatentBatch:
        del is_first, states
        self.priors.append(previous_actions.detach().clone())
        latents = embeddings[:, :8]
        return LatentBatch(
            latents=latents,
            states=tuple(latents[index : index + 1] for index in range(len(latents))),
        )


def test_batched_traces_and_next_priors_match_actions_sent_to_device() -> None:
    torch.manual_seed(947)
    actor = GoalConditionedActor(8, hidden_dim=32, hidden_layers=1)
    stepper = _Stepper()
    pipeline = PActPipeline(_Encoder(), actor, stepper, device="cpu")
    requests = tuple(
        PActRequest(
            env_id=f"trace-env-{index}",
            frames_u8=torch.full(
                (4, 90, 160, 3),
                index + 1,
                dtype=torch.uint8,
            ),
            goal=torch.full(
                (GOAL_TOKEN_DIM,),
                float(index) / 10.0,
                dtype=torch.float64,
            ),
            deterministic=True,
        )
        for index in range(3)
    )

    actions = pipeline.act_batch(requests)
    traces = tuple(pipeline.take_trace(request.env_id) for request in requests)
    expected_actions = contracts_to_action_vectors(actions)

    assert torch.equal(
        torch.stack([trace.action_vector for trace in traces]),
        expected_actions,
    )
    assert all(trace.is_first for trace in traces)
    assert all(trace.action_vector.is_contiguous() for trace in traces)
    assert all(trace.action_vector.device.type == "cpu" for trace in traces)
    assert all(trace.action_vector.dtype == torch.float32 for trace in traces)
    assert torch.equal(
        torch.stack([trace.goal for trace in traces]),
        torch.stack([request.goal.to(dtype=torch.float32) for request in requests]),
    )

    packed_fields = tuple(
        field
        for trace in traces
        for field in (
            trace.act_embedding,
            trace.audio_embedding,
            trace.latent,
            trace.previous_action,
            trace.action_vector,
        )
    )
    assert len({field.untyped_storage().data_ptr() for field in packed_fields}) == 1

    pipeline.act_batch(requests)
    assert torch.equal(stepper.priors[1], expected_actions)
