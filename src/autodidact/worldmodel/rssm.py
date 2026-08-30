"""Categorical recurrent state-space model ported from DreamerV3.

The implementation follows the pinned PyTorch reference in
``extern/dreamerv3-torch-reference``: a LayerNorm GRU, grouped categorical
states with straight-through samples and uniform mixing, balanced dynamics /
representation KL terms, and free bits.  It exposes both sequence and one-step
interfaces so the same transition is used by the learner and ``P-ACT``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True, slots=True)
class RSSMState:
    """One batched categorical RSSM state, or a stacked state sequence."""

    deter: Tensor
    stoch: Tensor
    logits: Tensor

    @property
    def feature(self) -> Tensor:
        """Flatten categorical groups and append them to deterministic state."""

        flat = self.stoch.flatten(start_dim=-2)
        return torch.cat((self.deter, flat), dim=-1)

    @property
    def batch_size(self) -> int:
        return int(self.deter.shape[0])

    def detach(self) -> "RSSMState":
        return RSSMState(
            deter=self.deter.detach(),
            stoch=self.stoch.detach(),
            logits=self.logits.detach(),
        )

    def to(self, *args: object, **kwargs: object) -> "RSSMState":
        return RSSMState(
            deter=self.deter.to(*args, **kwargs),
            stoch=self.stoch.to(*args, **kwargs),
            logits=self.logits.to(*args, **kwargs),
        )


@dataclass(frozen=True, slots=True)
class RSSMSequence:
    """Observation posterior and action-only prior for one sequence."""

    posterior: RSSMState
    prior: RSSMState


class LayerNormGRUCell(nn.Module):
    """DreamerV3's normalized single-matrix GRU cell."""

    def __init__(self, input_dim: int, deter_dim: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.deter_dim = deter_dim
        self.gates = nn.Sequential(
            nn.Linear(input_dim + deter_dim, 3 * deter_dim, bias=False),
            nn.LayerNorm(3 * deter_dim, eps=1e-3),
        )

    def forward(self, inputs: Tensor, state: Tensor) -> Tensor:
        state = state.to(dtype=inputs.dtype)
        reset, candidate, update = self.gates(
            torch.cat((inputs, state), dim=-1)
        ).chunk(3, dim=-1)
        reset = torch.sigmoid(reset)
        candidate = torch.tanh(reset * candidate)
        update = torch.sigmoid(update - 1.0)
        output = update * candidate + (1.0 - update) * state
        return output.to(dtype=inputs.dtype)


class RSSM(nn.Module):
    """DreamerV3-style grouped-categorical recurrent dynamics."""

    def __init__(
        self,
        *,
        embedding_dim: int,
        action_dim: int,
        deter_dim: int,
        stoch_groups: int,
        stoch_classes: int,
        hidden_dim: int,
        unimix_ratio: float = 0.01,
    ) -> None:
        super().__init__()
        dimensions = {
            "embedding_dim": embedding_dim,
            "action_dim": action_dim,
            "deter_dim": deter_dim,
            "stoch_groups": stoch_groups,
            "stoch_classes": stoch_classes,
            "hidden_dim": hidden_dim,
        }
        for name, value in dimensions.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not 0.0 <= unimix_ratio < 1.0:
            raise ValueError("unimix_ratio must be in [0, 1)")

        self.embedding_dim = embedding_dim
        self.action_dim = action_dim
        self.deter_dim = deter_dim
        self.stoch_groups = stoch_groups
        self.stoch_classes = stoch_classes
        self.hidden_dim = hidden_dim
        self.unimix_ratio = float(unimix_ratio)
        self.stochastic_dim = stoch_groups * stoch_classes
        self.feature_dim = deter_dim + self.stochastic_dim

        self.imagination_input = nn.Sequential(
            nn.Linear(self.stochastic_dim + action_dim, hidden_dim, bias=False),
            nn.LayerNorm(hidden_dim, eps=1e-3),
            nn.SiLU(),
        )
        self.recurrent = LayerNormGRUCell(hidden_dim, deter_dim)
        self.prior_hidden = nn.Sequential(
            nn.Linear(deter_dim, hidden_dim, bias=False),
            nn.LayerNorm(hidden_dim, eps=1e-3),
            nn.SiLU(),
        )
        self.posterior_hidden = nn.Sequential(
            nn.Linear(deter_dim + embedding_dim, hidden_dim, bias=False),
            nn.LayerNorm(hidden_dim, eps=1e-3),
            nn.SiLU(),
        )
        self.prior_logits = nn.Linear(
            hidden_dim, self.stochastic_dim, bias=True
        )
        self.posterior_logits = nn.Linear(
            hidden_dim, self.stochastic_dim, bias=True
        )
        self.apply(_initialize)

    def initial(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> RSSMState:
        """Return the pinned reference's all-zero recurrent initial state."""

        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be a positive integer")
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        parameter = self.prior_logits.weight
        selected_device = parameter.device if device is None else torch.device(device)
        selected_dtype = parameter.dtype if dtype is None else dtype
        deter = torch.zeros(
            (batch_size, self.deter_dim),
            device=selected_device,
            dtype=selected_dtype,
        )
        logits = torch.zeros(
            (batch_size, self.stoch_groups, self.stoch_classes),
            device=selected_device,
            dtype=selected_dtype,
        )
        stoch = torch.zeros_like(logits)
        return RSSMState(deter=deter, stoch=stoch, logits=logits)

    def observe_step(
        self,
        embedding: Tensor,
        previous_action: Tensor,
        previous_state: RSSMState | None = None,
        is_first: Tensor | None = None,
        *,
        sample: bool = True,
    ) -> tuple[RSSMState, RSSMState]:
        """Advance once and condition the prior on one observation embedding."""

        self._validate_step_inputs(embedding, previous_action)
        batch_size = int(embedding.shape[0])
        initial = self.initial(
            batch_size, device=embedding.device, dtype=embedding.dtype
        )
        if previous_state is None:
            previous_state = initial
        self._validate_state(previous_state, batch_size=batch_size)
        if is_first is None:
            is_first = torch.zeros(
                batch_size, device=embedding.device, dtype=torch.bool
            )
        if is_first.shape != (batch_size,):
            raise ValueError(f"is_first must have shape [{batch_size}]")
        if is_first.dtype != torch.bool:
            raise TypeError("is_first must have dtype torch.bool")

        return self._observe_step_impl(
            embedding,
            previous_action,
            previous_state,
            is_first,
            initial,
            sample=sample,
        )

    def _observe_step_impl(
        self,
        embedding: Tensor,
        previous_action: Tensor,
        previous_state: RSSMState,
        is_first: Tensor,
        initial: RSSMState,
        *,
        sample: bool,
    ) -> tuple[RSSMState, RSSMState]:
        previous_state = _where_state(is_first, initial, previous_state)
        previous_action = torch.where(
            is_first[:, None], torch.zeros_like(previous_action), previous_action
        )

        prior = self.imagine_step(previous_state, previous_action, sample=sample)
        hidden = self.posterior_hidden(
            torch.cat((prior.deter, embedding), dim=-1)
        )
        logits = self._reshape_logits(self.posterior_logits(hidden)).to(
            dtype=prior.deter.dtype
        )
        stoch = self._categorical(logits, sample=sample)
        posterior = RSSMState(deter=prior.deter, stoch=stoch, logits=logits)
        return posterior, prior

    def imagine_step(
        self,
        previous_state: RSSMState,
        previous_action: Tensor,
        *,
        sample: bool = True,
    ) -> RSSMState:
        """Advance one action using dynamics only."""

        batch_size = int(previous_action.shape[0])
        if previous_action.ndim != 2 or previous_action.shape[1] != self.action_dim:
            raise ValueError(
                "previous_action must have shape "
                f"[B, {self.action_dim}], got {tuple(previous_action.shape)}"
            )
        if not torch.is_floating_point(previous_action):
            raise TypeError("previous_action must be floating point")
        self._validate_state(previous_state, batch_size=batch_size)
        inputs = self.imagination_input(
            torch.cat((previous_state.stoch.flatten(start_dim=-2), previous_action), -1)
        )
        deter = self.recurrent(inputs, previous_state.deter)
        logits = self._prior_statistics(deter).to(dtype=deter.dtype)
        stoch = self._categorical(logits, sample=sample)
        return RSSMState(deter=deter, stoch=stoch, logits=logits)

    def observe(
        self,
        embeddings: Tensor,
        previous_actions: Tensor,
        is_first: Tensor,
        previous_state: RSSMState | None = None,
        *,
        sample: bool = True,
    ) -> RSSMSequence:
        """Filter a batch-major sequence with explicit recurrent reset flags."""

        if embeddings.ndim != 3 or embeddings.shape[-1] != self.embedding_dim:
            raise ValueError(
                "embeddings must have shape "
                f"[B, T, {self.embedding_dim}], got {tuple(embeddings.shape)}"
            )
        batch_size, length = embeddings.shape[:2]
        expected_actions = (batch_size, length, self.action_dim)
        if tuple(previous_actions.shape) != expected_actions:
            raise ValueError(
                f"previous_actions must have shape {expected_actions}, "
                f"got {tuple(previous_actions.shape)}"
            )
        if tuple(is_first.shape) != (batch_size, length):
            raise ValueError(
                f"is_first must have shape {(batch_size, length)}, "
                f"got {tuple(is_first.shape)}"
            )
        if length <= 0:
            raise ValueError("sequence length must be non-empty")
        if not torch.is_floating_point(embeddings):
            raise TypeError("embeddings must be floating point")
        if previous_actions.dtype != embeddings.dtype:
            raise TypeError("previous_actions and embeddings must have one dtype")
        if is_first.dtype != torch.bool:
            raise TypeError("is_first must have dtype torch.bool")

        initial = self.initial(
            batch_size, device=embeddings.device, dtype=embeddings.dtype
        )
        state = initial if previous_state is None else previous_state
        self._validate_state(state, batch_size=batch_size)
        posterior_states: list[RSSMState] = []
        prior_states: list[RSSMState] = []
        for index in range(length):
            state, prior = self._observe_step_impl(
                embeddings[:, index],
                previous_actions[:, index],
                state,
                is_first[:, index],
                initial,
                sample=sample,
            )
            posterior_states.append(state)
            prior_states.append(prior)
        return RSSMSequence(
            posterior=_stack_states(posterior_states),
            prior=_stack_states(prior_states),
        )

    def imagine(
        self,
        actions: Tensor,
        start: RSSMState,
        *,
        sample: bool = True,
    ) -> RSSMState:
        """Roll action-only priors from ``start`` and return a batch-major sequence."""

        if actions.ndim != 3 or actions.shape[-1] != self.action_dim:
            raise ValueError(
                f"actions must have shape [B, T, {self.action_dim}], "
                f"got {tuple(actions.shape)}"
            )
        batch_size, length = actions.shape[:2]
        if length <= 0:
            raise ValueError("imagination horizon must be non-empty")
        self._validate_state(start, batch_size=batch_size)
        state = start
        states: list[RSSMState] = []
        for index in range(length):
            state = self.imagine_step(state, actions[:, index], sample=sample)
            states.append(state)
        return _stack_states(states)

    def kl_terms(
        self,
        posterior: RSSMState,
        prior: RSSMState,
        *,
        free_nats: float,
        dynamic_scale: float,
        representation_scale: float,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return balanced free-bit KL loss and its diagnostic components."""

        post_probability = self._mixed_probabilities(posterior.logits.float())
        prior_probability = self._mixed_probabilities(prior.logits.float())
        dynamic = _categorical_kl(
            post_probability.detach(), prior_probability
        )
        representation = _categorical_kl(
            post_probability, prior_probability.detach()
        )
        raw = _categorical_kl(post_probability, prior_probability)
        dynamic_free = dynamic.clamp_min(float(free_nats))
        representation_free = representation.clamp_min(float(free_nats))
        combined = (
            float(dynamic_scale) * dynamic_free
            + float(representation_scale) * representation_free
        )
        return combined, raw, dynamic, representation

    def _prior_statistics(self, deter: Tensor) -> Tensor:
        return self._reshape_logits(self.prior_logits(self.prior_hidden(deter)))

    def _reshape_logits(self, logits: Tensor) -> Tensor:
        return logits.reshape(*logits.shape[:-1], self.stoch_groups, self.stoch_classes)

    def _mixed_probabilities(self, logits: Tensor) -> Tensor:
        probabilities = torch.softmax(logits.float(), dim=-1)
        if self.unimix_ratio:
            probabilities = probabilities * (1.0 - self.unimix_ratio)
            probabilities = probabilities + self.unimix_ratio / self.stoch_classes
        return probabilities.to(dtype=logits.dtype)

    def _categorical(self, logits: Tensor, *, sample: bool) -> Tensor:
        probabilities = self._mixed_probabilities(logits)
        if sample:
            # Gumbel-max is an exact categorical draw while remaining a fully
            # asynchronous CUDA path.  torch.multinomial synchronizes the
            # stream for every call; an RSSM learner invokes this twice per
            # sequence step, which materially stalls co-resident P-ACT work.
            sampling_probabilities = probabilities.float()
            tiny = torch.finfo(sampling_probabilities.dtype).tiny
            log_probabilities = sampling_probabilities.clamp_min(tiny).log()
            gumbel = -torch.empty_like(log_probabilities).exponential_().log()
            indices = (log_probabilities + gumbel).argmax(dim=-1)
        else:
            indices = probabilities.argmax(dim=-1)
        hard = F.one_hot(indices, self.stoch_classes).to(probabilities.dtype)
        return hard.detach() + probabilities - probabilities.detach()

    def _validate_step_inputs(
        self, embedding: Tensor, previous_action: Tensor
    ) -> None:
        if embedding.ndim != 2 or embedding.shape[1] != self.embedding_dim:
            raise ValueError(
                f"embedding must have shape [B, {self.embedding_dim}], "
                f"got {tuple(embedding.shape)}"
            )
        expected = (embedding.shape[0], self.action_dim)
        if tuple(previous_action.shape) != expected:
            raise ValueError(
                f"previous_action must have shape {expected}, "
                f"got {tuple(previous_action.shape)}"
            )
        if not torch.is_floating_point(embedding):
            raise TypeError("embedding must be floating point")
        if previous_action.dtype != embedding.dtype:
            raise TypeError("previous_action and embedding must have one dtype")
        if previous_action.device != embedding.device:
            raise ValueError("previous_action and embedding must share a device")

    def _validate_state(self, state: RSSMState, *, batch_size: int) -> None:
        if not isinstance(state, RSSMState):
            raise TypeError("state must be RSSMState")
        if tuple(state.deter.shape) != (batch_size, self.deter_dim):
            raise ValueError("state.deter has the wrong shape")
        categorical_shape = (batch_size, self.stoch_groups, self.stoch_classes)
        if tuple(state.stoch.shape) != categorical_shape:
            raise ValueError("state.stoch has the wrong shape")
        if tuple(state.logits.shape) != categorical_shape:
            raise ValueError("state.logits has the wrong shape")
        tensors = (state.deter, state.stoch, state.logits)
        if not all(torch.is_floating_point(value) for value in tensors):
            raise TypeError("RSSM state tensors must be floating point")
        if len({value.device for value in tensors}) != 1:
            raise ValueError("RSSM state tensors must share one device")
        if len({value.dtype for value in tensors}) != 1:
            raise TypeError(
                "RSSM state tensors must share one dtype, got "
                f"{tuple(value.dtype for value in tensors)}"
            )
        if state.deter.device.type == "cpu" and not all(
            bool(torch.isfinite(value).all().item()) for value in tensors
        ):
            raise ValueError("RSSM state tensors must be finite")


def _where_state(mask: Tensor, yes: RSSMState, no: RSSMState) -> RSSMState:
    return RSSMState(
        deter=torch.where(mask[:, None], yes.deter, no.deter),
        stoch=torch.where(mask[:, None, None], yes.stoch, no.stoch),
        logits=torch.where(mask[:, None, None], yes.logits, no.logits),
    )


def _stack_states(states: list[RSSMState]) -> RSSMState:
    if not states:
        raise ValueError("at least one RSSM state is required")
    return RSSMState(
        deter=torch.stack([state.deter for state in states], dim=1),
        stoch=torch.stack([state.stoch for state in states], dim=1),
        logits=torch.stack([state.logits for state in states], dim=1),
    )


def _categorical_kl(left_probability: Tensor, right_probability: Tensor) -> Tensor:
    epsilon = torch.finfo(left_probability.dtype).tiny
    left_log_probability = left_probability.clamp_min(epsilon).log()
    right_log_probability = right_probability.clamp_min(epsilon).log()
    per_group = (
        left_probability * (left_log_probability - right_log_probability)
    ).sum(dim=-1)
    return per_group.sum(dim=-1)


def _initialize(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


__all__ = [
    "LayerNormGRUCell",
    "RSSM",
    "RSSMSequence",
    "RSSMState",
]
