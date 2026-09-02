"""The body: a small recurrent pixel policy with factored action heads.

IMPALA-style residual CNN over a short frame stack, a GRU for memory,
a learned skill embedding so a body can serve several skills, and one
categorical head per action head (from the game's ActionSpace) plus a
value head. Pixels in, actions out. Nothing privileged ever enters here.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from agent.gamespec import ActionSpace

MAX_SKILLS = 256
UNIMIX = 0.01   # 1% uniform mixture on every head: a hard floor against entropy collapse


def _mixed_log_probs(logits: torch.Tensor, unimix: float = UNIMIX) -> torch.Tensor:
    """log of (1-UNIMIX) * softmax(logits) + UNIMIX / K. Used for sampling,
    log-probs, and entropy alike so the policy gradient is consistent."""
    k = logits.shape[-1]
    probs = F.softmax(logits, -1) * (1.0 - unimix) + unimix / k
    return torch.log(probs)


class _ResBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.c1(F.relu(x))
        y = self.c2(F.relu(y))
        return x + y


class _Stage(nn.Module):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)
        self.r1 = _ResBlock(cout)
        self.r2 = _ResBlock(cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = F.max_pool2d(x, 3, stride=2, padding=1)
        return self.r2(self.r1(x))


def _default_space() -> ActionSpace:
    from agent.actions import N64_ACTIONS
    return N64_ACTIONS


_FROZEN: dict = {}     # (kind, device) -> frozen pretrained encoder, shared by every body and its actor copy


def _frozen_encoder(kind: str, device):
    """A frozen pretrained visual encoder, built once per device. Not a
    submodule: it is never trained, never checkpointed, never deep-copied."""
    key = (kind, str(device))
    if key not in _FROZEN:
        if kind != "dino":
            raise ValueError(f"unknown encoder {kind!r}")
        from agent.place import PlaceEmbedder
        _FROZEN[key] = PlaceEmbedder(device=torch.device(device), grid=(3, 4))
    return _FROZEN[key]


class Body(nn.Module):
    """The pixels-to-pad policy. ``encoder="cnn"`` learns vision from scratch
    (IMPALA CNN over a 2-frame stack); ``encoder="dino"`` reads the current
    frame through a frozen pretrained transformer (grid-pooled patch
    features) and learns only what sits on top. The frozen path caches its
    features (``perceive``) so PPO never re-runs the big model."""

    def __init__(self, space: ActionSpace | None = None, obs_hw: tuple[int, int] = (90, 160), frame_stack: int = 2,
                 channels: tuple[int, ...] = (32, 64, 64), fc: int = 512,
                 gru: int = 512, skill_dim: int = 32, encoder: str = "cnn") -> None:
        super().__init__()
        self.space = space or _default_space()
        self.obs_hw = tuple(obs_hw)
        self.frame_stack = int(frame_stack)
        self.gru_dim = int(gru)
        self.encoder = str(encoder)
        self.unimix = UNIMIX           # uniform mixture on every head; practice raises it when a rung yields no success
        if self.encoder == "cnn":
            cin = 3 * self.frame_stack
            stages = []
            for c in channels:
                stages.append(_Stage(cin, c))
                cin = c
            self.cnn = nn.Sequential(*stages)
            with torch.no_grad():
                flat = self.cnn(torch.zeros(1, 3 * self.frame_stack, *self.obs_hw)).numel()
            self.percept_shape = (*self.obs_hw, 3 * self.frame_stack)
            self.percept_dtype = torch.uint8
        else:
            self.cnn = None
            flat = 384 * 3 * 4
            self.percept_shape = (flat,)
            self.percept_dtype = torch.float16
        self.fc = nn.Linear(flat, fc)
        self.skill = nn.Embedding(MAX_SKILLS, skill_dim)
        self.gru = nn.GRU(fc + skill_dim + self.space.onehot_dim, gru, batch_first=False)
        self.heads = nn.ModuleList([nn.Linear(gru, k) for k in self.space.sizes])
        self.value = nn.Sequential(nn.Linear(gru, 256), nn.ReLU(), nn.Linear(256, 1))
        for h in self.heads:
            nn.init.orthogonal_(h.weight, gain=0.01)
            nn.init.zeros_(h.bias)

    @property
    def n_heads(self) -> int:
        return self.space.n_heads

    # -- encoders ------------------------------------------------------
    @torch.no_grad()
    def perceive(self, obs_u8: torch.Tensor) -> torch.Tensor:
        """The frozen part. (B, H, W, 3*F) uint8 -> percept: the same tensor
        for the CNN body; (B, 4608) float16 features of the current frame for
        the pretrained body. Rollouts store percepts."""
        if self.encoder == "cnn":
            return obs_u8
        enc = _frozen_encoder(self.encoder, self.fc.weight.device)
        cur = obs_u8[..., -3:]                                  # the newest frame of the stack
        feats = enc.embed_tensor(cur)                           # (B, 4608) float32, unit norm
        return feats.to(torch.float16)

    def encode(self, percept: torch.Tensor) -> torch.Tensor:
        """percept (from perceive) -> (B, fc) float."""
        if self.encoder == "cnn":
            x = percept.permute(0, 3, 1, 2).float() / 255.0
            x = self.cnn(x)
            return F.relu(self.fc(torch.flatten(F.relu(x), 1)))
        return F.relu(self.fc(percept.float()))

    def initial_state(self, batch: int, device) -> torch.Tensor:
        return torch.zeros(1, batch, self.gru_dim, device=device)

    # -- one step (acting) --------------------------------------------
    @torch.no_grad()
    def act(self, obs_u8: torch.Tensor, prev_onehot: torch.Tensor, skill: torch.Tensor,
            h: torch.Tensor, deterministic: bool = False):
        """Single step for B envs. Returns actions (B,n_heads), logp (B,), value (B,), h.

        Sampling uses the Gumbel-max trick on the mixed log-probs: no
        torch.distributions objects, whose validation and multinomial each
        force a GPU sync per head per step."""
        percept = obs_u8 if (self.encoder != "cnn" and obs_u8.dtype != torch.uint8) else self.perceive(obs_u8)
        feat = self.encode(percept)
        z = torch.cat([feat, self.skill(skill), prev_onehot], dim=-1)[None]
        out, h = self.gru(z, h)
        out = out[0]
        acts, logps = [], []
        for head in self.heads:
            lsm = _mixed_log_probs(head(out), self.unimix)
            if deterministic:
                a = lsm.argmax(-1)
            else:
                u = torch.rand_like(lsm).clamp_(1e-10, 1.0)
                a = (lsm - torch.log(-torch.log(u))).argmax(-1)
            logp = lsm.gather(-1, a[..., None])[..., 0]
            acts.append(a)
            logps.append(logp)
        v = self.value(out)[..., 0]
        return torch.stack(acts, -1), torch.stack(logps, -1).sum(-1), v, h

    # -- sequence (training) -----------------------------------------
    def evaluate(self, percept: torch.Tensor, prev_onehot: torch.Tensor, skill: torch.Tensor,
                 done: torch.Tensor, h0: torch.Tensor, actions: torch.Tensor, unimix: float | None = None):
        """percept (T,B,*percept_shape) as stored by the rollout; prev_onehot (T,B,onehot_dim);
        skill (T,B); done (T,B) float with 1 where the state before step t was terminal
        (reset h); h0 (1,B,G); actions (T,B,n_heads). Returns logp, entropy, value, each (T,B)."""
        T, B = percept.shape[:2]
        feat = self.encode(percept.reshape(T * B, *percept.shape[2:])).reshape(T, B, -1)
        z = torch.cat([feat, self.skill(skill), prev_onehot], dim=-1)
        outs = []
        h = h0
        for t in range(T):
            h = h * (1.0 - done[t])[None, :, None]
            o, h = self.gru(z[t:t + 1], h)
            outs.append(o[0])
        out = torch.stack(outs)  # (T,B,G)
        logp = torch.zeros(T, B, device=out.device)
        ent = torch.zeros(T, B, device=out.device)
        um = self.unimix if unimix is None else float(unimix)
        for i, head in enumerate(self.heads):
            lsm = _mixed_log_probs(head(out), um)
            logp = logp + lsm.gather(-1, actions[..., i:i + 1])[..., 0]
            ent = ent - (lsm.exp() * lsm).sum(-1)
        v = self.value(out)[..., 0]
        return logp, ent, v

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


__all__ = ["Body", "MAX_SKILLS"]
