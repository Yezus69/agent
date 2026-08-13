"""THE INSERTION POINT: where a distilled preference is allowed to touch
a running agent, and where it is not.

Read this before touching anything below it. The paragraph the design
owes an explicit answer to is the first one.

WHY CHUNK-PROPOSAL REWEIGHTING AND NOT AN ACTOR-KL IN IMAGINATION.
Both are legal insertions of q_G(u|h) ~ mu(u|h) * exp(A_phi(h,u)/tau).
For THIS stack the proposal side is the right one, for three reasons and
one of them is decisive. (1) DreamerV3's actor is trained entirely in
IMAGINATION, from world-model latents, against the native reward -- it
never reads the behaviour distribution directly. Changing which
experience gets collected is therefore a pure exploration intervention
with no path into the objective: native reward stays the only thing that
defines winning, and no annealing schedule can accidentally leave a
distilled preference inside the return. (2) A_phi is a function of an
ACTION CHUNK, because that is the unit whose consequences a reasoner can
see -- seconds, not a 100 ms twitch. Converting a chunk-level prior into
a per-decision KL inside imagination means either marginalising it onto
the first action, which throws away the temporal structure that made the
judgement semantic in the first place, or evaluating A_phi on imagined
latents, where the pixels-derived history features it consumes do not
exist. (3) The control arm is then bit-identical rather than merely
similar: at lambda = 0 this module returns the policy's own action
without drawing a single random number, and `tests/test_rl_steer.py`
proves the action streams match exactly. This repo has already voided one
A/B because its two arms differed in a string; an arm that differs by an
unconsumed RNG draw is the same class of defect.

HOW THE CONSERVATISM IS ENFORCED, mechanically rather than by intention.
The K candidates are sampled FROM THE POLICY, by rolling its own actor
through its own world model. Resampling those candidates with weights
proportional to exp(lambda*A/tau) is sampling-importance-resampling from
mu * exp(lambda*A/tau) exactly. The mu factor is not a term someone could
delete: it is where the candidates came from. A chunk the policy would
never propose has weight zero because it is never in the list. That is
what stops this from becoming a reward model to be optimised into its own
blind spot -- the failure mode that this repo's record would otherwise
predict, since four of its five dense signals were satisfied by the
cheapest available means.

WHAT IS ANNEALED, AND ON WHAT EVIDENCE. lambda is a statement about where
to LOOK, made while the native critic has no evidence. Two things reduce
it. GLOBALLY: native progress events -- the game's own counter moving, a
scene advancing -- are the signal that the critic has acquired some, and
lambda falls linearly to a floor as they accumulate. LOCALLY: A_phi's own
disagreement with itself under dropout. Where the distilled preference is
uncertain, the weights it produces are shrunk toward uniform, which is
mu. Note the honest limit -- there is no per-history record of how
consistent the REASONER was, because a fork is judged once; the local
term is the distilled net's uncertainty, and it is named as such rather
than dressed up as the judge's.

GAME-AGNOSTIC. The masked heads arrive as a plain dict from the caller,
which is the same route `rl.vecenv` uses. No game name here.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from rl.advantage import anneal, prior_weights


@dataclass
class SteerSettings:
    """Every knob, and zero is off for all of them."""

    lam: float = 0.0                # lambda_0; 0 disables the whole module
    tau: float = 1.0                # matches AdvantageSpec.tau
    candidates: int = 8             # K chunks drawn from mu per proposal
    horizon: int = 20               # must match the fork corpus's horizon
    context_frames: int = 3
    #: Native progress events at which lambda reaches its floor. The
    #: prior gets out of the way as the native critic acquires evidence.
    anneal_events: int = 20
    lam_floor: float = 0.0
    #: Dropout passes for the local uncertainty term. 1 disables it.
    mc_samples: int = 4
    #: A_phi spread (in judge log-odds) at which the local confidence
    #: term has halved. Larger = more tolerant of an uncertain net.
    uncertainty_scale: float = 1.0
    seed: int = 0


class ChunkSteerer:
    """Proposes K chunks from mu, reweights by A_phi, executes the winner.

    One instance of this drives the whole fleet. It holds per-env chunk
    buffers and a short history of the observations A_phi reads, and it
    is the ONLY thing in the loop that consults the distilled prior.
    """

    def __init__(self, distiller, settings: SteerSettings, n_envs: int,
                 mask: dict | None = None, head_names: tuple = ()) -> None:
        self.distiller = distiller
        self.settings = settings
        self.n = int(n_envs)
        self.rng = np.random.default_rng(int(settings.seed))
        self.head_names = tuple(head_names)
        self._mask_indices = {
            self.head_names.index(name): int(value)
            for name, value in dict(mask or {}).items()
            if name in self.head_names}
        self._chunks: dict[int, list] = {}
        self._history: dict[int, deque] = {
            i: deque(maxlen=int(settings.context_frames)) for i in range(self.n)}
        self.events = 0
        self.proposals = 0
        self.overrides = 0
        self.skipped_no_history = 0
        self.advantage_sum = 0.0
        self.chosen_rank_sum = 0
        self.uncertainty_sum = 0.0

    # -- lambda -------------------------------------------------------
    @property
    def lam(self) -> float:
        settings = self.settings
        if settings.lam == 0.0:
            return 0.0
        progress = (self.events / float(settings.anneal_events)
                    if settings.anneal_events > 0 else 0.0)
        return anneal(float(settings.lam), progress, float(settings.lam_floor))

    def record_events(self, count: int) -> None:
        """Native progress events, from the runner. Drives the anneal."""

        self.events += int(count)

    # -- the proposal --------------------------------------------------
    def _mask(self, chunks: np.ndarray) -> np.ndarray:
        if not self._mask_indices:
            return chunks
        chunks = np.array(chunks, dtype=np.int64, copy=True)
        for head, value in self._mask_indices.items():
            chunks[..., head] = value
        return chunks

    @torch.no_grad()
    def imagine(self, agent, env_index: int, count: int,
                horizon: int) -> np.ndarray:
        """K action chunks sampled from mu, by rolling its own world model.

        This is what makes the prior conservative: the candidate set IS a
        sample from the policy, so reweighting it cannot reach anywhere
        the policy would not have gone on its own.
        """

        world = agent.world_model
        state = {key: agent.state[key][env_index].unsqueeze(0).expand(
            count, -1).contiguous().float()
            for key in ("deter", "stoch")}
        context = None
        if world.goal_context is not None:
            # The goal in force conditions the actor, and it is held
            # constant across the rollout exactly as the learner does --
            # an imagined trajectory is a trajectory toward one goal.
            zeros = torch.zeros(
                (count, agent.config.obs_size, agent.config.obs_size, 3),
                dtype=torch.uint8, device=agent.device)
            absent = torch.zeros(count, dtype=torch.bool, device=agent.device)
            goal = getattr(self, "_goal_pixels", {}).get(env_index)
            if goal is not None:
                zeros[:] = torch.from_numpy(goal).to(agent.device)
                absent[:] = True
            context = world.context(zeros, absent)
        rows = []
        for _ in range(int(horizon)):
            features = world.conditioned(
                world.rssm.features(state).float(), context)
            onehot, indices, _logprob, _entropy = agent.actor.sample(features)
            rows.append(indices.cpu().numpy())
            state = world.rssm.img_step(
                {"deter": state["deter"], "stoch": state["stoch"],
                 "logits": None}, onehot.to(state["deter"].dtype))
            state = {"deter": state["deter"], "stoch": state["stoch"]}
        return self._mask(np.stack(rows, axis=1))     # [K, horizon, n_heads]

    def _score(self, history: np.ndarray, chunks: np.ndarray) -> tuple:
        """A_phi per candidate, and how much it disagrees with itself."""

        settings = self.settings
        samples = max(1, int(settings.mc_samples))
        if samples == 1:
            values = self.distiller.score(history, chunks)
            return values, 0.0
        # MC dropout: the net is put back in train mode for the passes,
        # which is what makes the dropout active, and restored after.
        self.distiller.net.train()
        draws = []
        with torch.no_grad():
            for _ in range(samples):
                draws.append(self.distiller.score(history, chunks))
        stacked = np.stack(draws)
        return stacked.mean(axis=0), float(stacked.std(axis=0).mean())

    def set_goal_pixels(self, env_index: int, pixels) -> None:
        """The goal image in force, so imagination conditions on it."""

        store = getattr(self, "_goal_pixels", None)
        if store is None:
            store = {}
            self._goal_pixels = store
        store[int(env_index)] = None if pixels is None else np.asarray(
            pixels, dtype=np.uint8)

    def propose(self, agent, env_index: int) -> list | None:
        settings = self.settings
        history = list(self._history[env_index])
        if not history:
            self.skipped_no_history += 1
            return None
        chunks = self.imagine(agent, env_index, int(settings.candidates),
                              int(settings.horizon))
        values, uncertainty = self._score(np.stack(history), chunks)
        # LOCAL UNCERTAINTY: where the distilled net disagrees with
        # itself, shrink toward uniform -- and uniform over a sample from
        # mu IS mu, so the fallback is the unsteered policy rather than
        # anything invented.
        confidence = 1.0 / (1.0 + uncertainty
                            / max(float(settings.uncertainty_scale), 1e-6))
        weights = prior_weights(values, self.lam * confidence,
                                float(settings.tau))
        pick = int(self.rng.choice(len(weights), p=weights))
        self.proposals += 1
        self.advantage_sum += float(values[pick] - values.mean())
        self.chosen_rank_sum += int((values > values[pick]).sum())
        self.uncertainty_sum += float(uncertainty)
        return [np.asarray(row, dtype=np.int64) for row in chunks[pick]]

    # -- the loop's seam ------------------------------------------------
    def observe(self, env_index: int, pixels: np.ndarray,
                is_first: bool) -> None:
        if is_first:
            self._history[env_index].clear()
            self._chunks.pop(env_index, None)
        self._history[env_index].append(np.asarray(pixels, dtype=np.uint8))

    def override(self, agent, obs, valid, is_first,
                 indices: np.ndarray) -> np.ndarray:
        """Replace the policy's action where a proposed chunk is in force.

        AT lambda = 0 THIS RETURNS `indices` UNTOUCHED AND DRAWS NO
        RANDOM NUMBERS AT ALL -- not from numpy, not from torch. That is
        the control arm, and it has to be bit-identical rather than
        statistically indistinguishable, because an A/B whose arms differ
        by an unconsumed RNG draw is not an A/B.
        """

        if self.lam == 0.0 or self.distiller is None:
            return indices
        out = np.array(indices, dtype=np.int64, copy=True)
        for env_index in range(min(self.n, len(out))):
            if not valid[env_index] or obs[env_index] is None:
                continue
            self.observe(env_index, obs[env_index].pixels,
                         bool(is_first[env_index]))
            queue = self._chunks.get(env_index)
            if not queue:
                # The goal in force conditions the actor, so imagination
                # has to see it or the candidates are drawn from a
                # different policy than the one acting.
                self.set_goal_pixels(env_index,
                                     getattr(obs[env_index], "goal", None))
                queue = self.propose(agent, env_index)
                if not queue:
                    continue
                self._chunks[env_index] = queue
            action = queue.pop(0)
            out[env_index] = action
            self.overrides += 1
            # KEEP THE ACTOR'S MEMORY HONEST. `agent.act` sets
            # `prev_action` to the action it SAMPLED; the world it will
            # see next is the one produced by the action actually
            # EXECUTED. Leaving the sampled one there would feed the
            # recurrent state a transition that never happened.
            agent.prev_action[env_index] = torch.from_numpy(
                agent.action_spec.onehot(action[None])[0]).to(
                    agent.prev_action.dtype).to(agent.prev_action.device)
        return out

    def report(self) -> dict:
        return {
            "lam0": float(self.settings.lam),
            "lam_now": round(float(self.lam), 4),
            "events": int(self.events),
            "proposals": int(self.proposals),
            "overrides": int(self.overrides),
            "candidates": int(self.settings.candidates),
            "horizon": int(self.settings.horizon),
            "skipped_no_history": int(self.skipped_no_history),
            # How much better than the average candidate the chosen one
            # scored. Near zero means the prior is not actually choosing
            # -- either A_phi is flat or lambda has annealed away -- and
            # a steered arm that reads zero here is a control arm.
            "mean_chosen_advantage": round(
                self.advantage_sum / max(1, self.proposals), 4),
            "mean_chosen_rank": round(
                self.chosen_rank_sum / max(1, self.proposals), 3),
            "mean_uncertainty": round(
                self.uncertainty_sum / max(1, self.proposals), 4),
        }


__all__ = ["ChunkSteerer", "SteerSettings"]
