"""Minimal audit snapshot from NM512/dreamerv3-torch at 6ef8646d.

This file is vendored reference material, not an AUTODIDACT runtime module.
It preserves the upstream equations used by the local port while omitting
unrelated environment, encoder, decoder, optimizer, and actor code.
"""

from __future__ import annotations

import torch
from torch import distributions as torchd
from torch import nn
from torch.nn import functional as F


def symlog(x):
    return torch.sign(x) * torch.log(torch.abs(x) + 1.0)


def symexp(x):
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1.0)


class OneHotDist(torchd.one_hot_categorical.OneHotCategorical):
    def __init__(self, logits=None, probs=None, unimix_ratio=0.0):
        if logits is not None and unimix_ratio > 0.0:
            probs = F.softmax(logits, dim=-1)
            probs = probs * (1.0 - unimix_ratio) + unimix_ratio / probs.shape[-1]
            logits = torch.log(probs)
            super().__init__(logits=logits, probs=None)
        else:
            super().__init__(logits=logits, probs=probs)

    def mode(self):
        mode = F.one_hot(
            torch.argmax(super().logits, axis=-1), super().logits.shape[-1]
        )
        return mode.detach() + super().logits - super().logits.detach()

    def sample(self, sample_shape=torch.Size(), seed=None):
        if seed is not None:
            raise ValueError("seeded sampling was not implemented upstream")
        sample = super().sample(sample_shape).detach()
        probs = super().probs
        while len(probs.shape) < len(sample.shape):
            probs = probs[None]
        return sample + probs - probs.detach()


class GRUCell(nn.Module):
    def __init__(self, inp_size, size, norm=True, act=torch.tanh, update_bias=-1):
        super().__init__()
        self._size = size
        self._act = act
        self._update_bias = update_bias
        layers = [nn.Linear(inp_size + size, 3 * size, bias=False)]
        if norm:
            layers.append(nn.LayerNorm(3 * size, eps=1e-3))
        self.layers = nn.Sequential(*layers)

    def forward(self, inputs, state):
        state = state[0]
        reset, cand, update = torch.split(
            self.layers(torch.cat([inputs, state], -1)), [self._size] * 3, -1
        )
        reset = torch.sigmoid(reset)
        cand = self._act(reset * cand)
        update = torch.sigmoid(update + self._update_bias)
        output = update * cand + (1 - update) * state
        return output, [output]


class CategoricalRSSMReference(nn.Module):
    """Self-contained excerpt of the upstream categorical RSSM equations."""

    def __init__(
        self,
        *,
        stoch,
        discrete,
        deter,
        hidden,
        num_actions,
        embed,
        unimix_ratio=0.01,
    ):
        super().__init__()
        self._stoch = stoch
        self._discrete = discrete
        self._deter = deter
        self._hidden = hidden
        self._num_actions = num_actions
        self._embed = embed
        self._unimix_ratio = unimix_ratio
        self._img_in_layers = nn.Sequential(
            nn.Linear(stoch * discrete + num_actions, hidden, bias=False),
            nn.LayerNorm(hidden, eps=1e-3),
            nn.SiLU(),
        )
        self._cell = GRUCell(hidden, deter, norm=True)
        self._img_out_layers = nn.Sequential(
            nn.Linear(deter, hidden, bias=False),
            nn.LayerNorm(hidden, eps=1e-3),
            nn.SiLU(),
        )
        self._obs_out_layers = nn.Sequential(
            nn.Linear(deter + embed, hidden, bias=False),
            nn.LayerNorm(hidden, eps=1e-3),
            nn.SiLU(),
        )
        self._imgs_stat_layer = nn.Linear(hidden, stoch * discrete)
        self._obs_stat_layer = nn.Linear(hidden, stoch * discrete)

    def initial(self, batch_size, device):
        return {
            "logit": torch.zeros(
                batch_size, self._stoch, self._discrete, device=device
            ),
            "stoch": torch.zeros(
                batch_size, self._stoch, self._discrete, device=device
            ),
            "deter": torch.zeros(batch_size, self._deter, device=device),
        }

    def get_feat(self, state):
        stoch = state["stoch"].reshape(
            *state["stoch"].shape[:-2], self._stoch * self._discrete
        )
        return torch.cat([stoch, state["deter"]], -1)

    def get_dist(self, state):
        return torchd.independent.Independent(
            OneHotDist(
                state["logit"], unimix_ratio=self._unimix_ratio
            ),
            1,
        )

    def img_step(self, prev_state, prev_action, sample=True):
        prev_stoch = prev_state["stoch"].reshape(
            *prev_state["stoch"].shape[:-2], self._stoch * self._discrete
        )
        x = self._img_in_layers(torch.cat([prev_stoch, prev_action], -1))
        x, deter = self._cell(x, [prev_state["deter"]])
        deter = deter[0]
        x = self._img_out_layers(x)
        logit = self._imgs_stat_layer(x).reshape(
            *x.shape[:-1], self._stoch, self._discrete
        )
        stats = {"logit": logit}
        stoch = self.get_dist(stats).sample() if sample else self.get_dist(stats).mode()
        return {"stoch": stoch, "deter": deter, **stats}

    def obs_step(self, prev_state, prev_action, embed, is_first, sample=True):
        initial = self.initial(len(is_first), embed.device)
        mask = is_first[:, None]
        prev_action = prev_action * (1.0 - mask)
        for key, value in prev_state.items():
            expanded = mask.reshape(mask.shape + (1,) * (value.ndim - mask.ndim))
            prev_state[key] = value * (1.0 - expanded) + initial[key] * expanded
        prior = self.img_step(prev_state, prev_action, sample=sample)
        x = self._obs_out_layers(torch.cat([prior["deter"], embed], -1))
        logit = self._obs_stat_layer(x).reshape(
            *x.shape[:-1], self._stoch, self._discrete
        )
        stats = {"logit": logit}
        stoch = self.get_dist(stats).sample() if sample else self.get_dist(stats).mode()
        post = {"stoch": stoch, "deter": prior["deter"], **stats}
        return post, prior

    def kl_loss(self, post, prior, free, dyn_scale, rep_scale):
        stop = lambda state: {key: value.detach() for key, value in state.items()}
        rep_loss = value = torchd.kl.kl_divergence(
            self.get_dist(post), self.get_dist(stop(prior))
        )
        dyn_loss = torchd.kl.kl_divergence(
            self.get_dist(stop(post)), self.get_dist(prior)
        )
        rep_loss = torch.clip(rep_loss, min=free)
        dyn_loss = torch.clip(dyn_loss, min=free)
        loss = dyn_scale * dyn_loss + rep_scale * rep_loss
        return loss, value, dyn_loss, rep_loss
