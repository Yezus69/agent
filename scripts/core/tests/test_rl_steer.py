"""GOLDEN — rl.steer: the control arm is BIT-IDENTICAL, and mu is a wall.

WHY THE INSERTION IS HERE AND NOT IN THE ACTOR LOSS. DreamerV3's actor
trains entirely in imagination against the NATIVE reward and never reads
the behaviour distribution, so changing which experience gets collected
cannot reach the objective: no annealing schedule can accidentally leave
a distilled preference inside the return. A_phi is also a function of an
action CHUNK -- seconds, the scale at which a consequence exists -- and
folding that into a per-decision KL inside imagination would mean either
marginalising onto the first action, discarding the temporal structure
that made the judgement semantic, or evaluating A_phi on imagined
latents, where the pixels it reads do not exist.

What this suite proves, and what each test would catch:

  1. lambda = 0 RETURNS THE POLICY'S OWN ACTIONS AND DRAWS NO RANDOM
     NUMBERS. Not "statistically indistinguishable" -- identical, with
     the numpy and torch RNG states untouched. This repo has voided an
     A/B whose two arms differed in a STRING; two arms differing by an
     unconsumed RNG draw is the same class of defect, and it would be
     undetectable in any summary.
  2. THE PRIOR CAN ONLY EVER CHOOSE A CHUNK mu PROPOSED. The candidate
     set is a sample from the policy, so conservatism is a property of
     where the candidates come from rather than of a check someone can
     delete. Four of this repo's five dense signals were satisfied by the
     cheapest available means; a preference model with no support
     constraint is the fifth waiting to happen.
  3. THE EXECUTED ACTION IS THE ONE THE ACTOR'S MEMORY IS TOLD ABOUT.
     `agent.act` records the action it SAMPLED; if the chunk overrides
     it and nobody corrects `prev_action`, the recurrent state is fed a
     transition that never happened.
  4. THE MASKED HEADS STAY MASKED in proposed chunks -- the pause-menu
     finding again, now on the steering path.
  5. LAMBDA ANNEALS TO ITS FLOOR ON NATIVE EVENTS ONLY.
  6. A CHUNK IS PLAYED TO ITS END and re-proposed only then, because a
     chunk played half way is not the object that was judged.
  7. AN EPISODE BOUNDARY DROPS THE CHUNK AND THE HISTORY.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl.actions import N64_ACTION_SPEC as SPEC  # noqa: E402
from rl.ring2 import PolicyObservation  # noqa: E402
from rl.steer import ChunkSteerer, SteerSettings  # noqa: E402

MASKED = SPEC.head_names.index("Start")
HORIZON = 4
CANDIDATES = 3


class _StubAgent:
    """Just enough DreamerV3 surface for the steerer to drive."""

    def __init__(self, n_envs: int = 2) -> None:
        self.action_spec = SPEC
        self.device = torch.device("cpu")
        self.prev_action = torch.zeros(n_envs, SPEC.onehot_dim)
        self.state = {"deter": torch.zeros(n_envs, 4),
                      "stoch": torch.zeros(n_envs, 4)}


class _StubDistiller:
    """A_phi that scores a declared head value, so the pick is predictable."""

    def __init__(self, values) -> None:
        self.values = np.asarray(values, dtype=np.float64)
        self.net = torch.nn.Linear(1, 1)
        self.calls = 0

    def score(self, history, chunks):
        self.calls += 1
        return self.values[:len(chunks)]


def _steerer(lam: float, values=(0.0, 5.0, -5.0), mc: int = 1,
             n_envs: int = 2) -> ChunkSteerer:
    settings = SteerSettings(lam=lam, tau=1.0, candidates=CANDIDATES,
                             horizon=HORIZON, context_frames=2,
                             mc_samples=mc, seed=3)
    steerer = ChunkSteerer(_StubDistiller(values), settings, n_envs,
                           mask={"Start": 0}, head_names=SPEC.head_names)
    return steerer


def _obs(n: int = 2):
    return tuple(PolicyObservation(np.full((8, 8, 3), i + 1, dtype=np.uint8))
                 for i in range(n))


def _fixed_candidates(steerer, chunks):
    steerer.imagine = lambda agent, index, count, horizon: np.asarray(
        chunks, dtype=np.int64)[:count]


def test_lambda_zero_is_bit_identical_and_draws_nothing():
    steerer = _steerer(lam=0.0)
    agent = _StubAgent()
    called = []
    steerer.imagine = lambda *a, **k: called.append(1) or np.zeros(
        (CANDIDATES, HORIZON, SPEC.n_heads), dtype=np.int64)

    numpy_before = steerer.rng.bit_generator.state
    torch_before = torch.get_rng_state().clone()
    prev_before = agent.prev_action.clone()
    indices = np.array([[1, 0, 0, 0, 1, 0], [7, 1, 0, 0, 0, 2]],
                       dtype=np.int64)

    out = steerer.override(agent, _obs(), np.array([True, True]),
                           np.array([True, True]), indices)

    assert np.array_equal(out, indices), (
        "at lambda = 0 the steered arm must return the policy's own "
        "actions, not an equivalent sample of them")
    assert not called, "no candidate was proposed, so nothing was imagined"
    assert steerer.rng.bit_generator.state == numpy_before, (
        "the numpy stream advanced at lambda = 0; the control arm would "
        "then diverge from the unsteered stack after the first decision")
    assert torch.equal(torch.get_rng_state(), torch_before), \
        "the torch stream advanced at lambda = 0"
    assert torch.equal(agent.prev_action, prev_before)
    assert steerer.report()["overrides"] == 0


def test_the_prior_can_only_choose_a_chunk_mu_proposed():
    steerer = _steerer(lam=1.0, values=(0.0, 5.0, -5.0))
    agent = _StubAgent()
    chunks = np.zeros((CANDIDATES, HORIZON, SPEC.n_heads), dtype=np.int64)
    for k in range(CANDIDATES):
        chunks[k, :, 0] = k + 1          # a recognisable stick value each
    _fixed_candidates(steerer, chunks)

    indices = np.zeros((2, SPEC.n_heads), dtype=np.int64)
    out = steerer.override(agent, _obs(), np.array([True, False]),
                           np.array([True, False]), indices)
    played = int(out[0, 0])
    assert played in {1, 2, 3}, (
        f"the executed action's stick value {played} is not any candidate's; "
        f"the prior must be unable to reach outside the sample from mu")
    # The strongly preferred candidate is the one that gets played.
    assert played == 2, (
        f"A_phi scored candidate 1 highest (5.0) and candidate {played - 1} "
        f"was played instead")
    assert steerer.report()["proposals"] == 1


def test_the_actors_memory_is_told_what_was_actually_executed():
    steerer = _steerer(lam=1.0, values=(0.0, 5.0, -5.0))
    agent = _StubAgent()
    chunks = np.zeros((CANDIDATES, HORIZON, SPEC.n_heads), dtype=np.int64)
    chunks[1, :, 0] = 9
    _fixed_candidates(steerer, chunks)
    out = steerer.override(agent, _obs(), np.array([True, False]),
                           np.array([True, False]),
                           np.zeros((2, SPEC.n_heads), dtype=np.int64))
    want = torch.from_numpy(SPEC.onehot(out[0][None])[0]).float()
    assert torch.allclose(agent.prev_action[0], want), (
        "prev_action still holds the action the actor SAMPLED, not the one "
        "the chunk EXECUTED; the recurrent state is being fed a transition "
        "that never happened")


def test_a_proposed_chunk_never_varies_a_masked_head():
    steerer = _steerer(lam=1.0)
    agent = _StubAgent()
    chunks = np.zeros((CANDIDATES, HORIZON, SPEC.n_heads), dtype=np.int64)
    chunks[:, :, MASKED] = 1            # every candidate presses it
    steerer.imagine = ChunkSteerer.imagine.__get__(steerer)
    steerer._mask = ChunkSteerer._mask.__get__(steerer)
    masked = steerer._mask(chunks)
    assert (masked[:, :, MASKED] == 0).all(), (
        "a proposed chunk pressed a head the adapter says a policy may not "
        "vary; the cheapest scene change in this game is not in the game")
    assert agent is not None


def test_lambda_anneals_on_native_events_only():
    steerer = _steerer(lam=1.0)
    steerer.settings.anneal_events = 10
    assert steerer.lam == 1.0
    steerer.record_events(5)
    assert abs(steerer.lam - 0.5) < 1e-9, steerer.lam
    steerer.record_events(5)
    assert steerer.lam == 0.0, steerer.lam
    steerer.record_events(100)
    assert steerer.lam == 0.0, "past the floor lambda must not go negative"
    floored = _steerer(lam=1.0)
    floored.settings.anneal_events = 10
    floored.settings.lam_floor = 0.25
    floored.record_events(50)
    assert abs(floored.lam - 0.25) < 1e-9, floored.lam


def test_a_chunk_is_played_to_its_end_before_the_next_proposal():
    steerer = _steerer(lam=1.0, values=(0.0, 5.0, -5.0))
    agent = _StubAgent()
    chunks = np.zeros((CANDIDATES, HORIZON, SPEC.n_heads), dtype=np.int64)
    chunks[1, :, 0] = [3, 4, 5, 6]
    _fixed_candidates(steerer, chunks)
    played = []
    for step in range(HORIZON):
        out = steerer.override(agent, _obs(), np.array([True, False]),
                               np.array([step == 0, False]),
                               np.zeros((2, SPEC.n_heads), dtype=np.int64))
        played.append(int(out[0, 0]))
    assert played == [3, 4, 5, 6], played
    assert steerer.report()["proposals"] == 1, (
        "the chunk was re-proposed mid-flight; a chunk played half way is "
        "not the object the reasoner judged")
    steerer.override(agent, _obs(), np.array([True, False]),
                     np.array([False, False]),
                     np.zeros((2, SPEC.n_heads), dtype=np.int64))
    assert steerer.report()["proposals"] == 2


def test_an_episode_boundary_drops_the_chunk_and_the_history():
    steerer = _steerer(lam=1.0, values=(0.0, 5.0, -5.0))
    agent = _StubAgent()
    chunks = np.zeros((CANDIDATES, HORIZON, SPEC.n_heads), dtype=np.int64)
    chunks[1, :, 0] = [3, 4, 5, 6]
    _fixed_candidates(steerer, chunks)
    zeros = np.zeros((2, SPEC.n_heads), dtype=np.int64)
    steerer.override(agent, _obs(), np.array([True, False]),
                     np.array([True, False]), zeros)
    assert steerer._chunks.get(0), "a chunk should be in flight"
    steerer.override(agent, _obs(), np.array([True, False]),
                     np.array([True, False]), zeros)
    assert len(steerer._history[0]) == 1, (
        "an is_first must clear the history a LOAD teleported away from")
    assert steerer.report()["proposals"] == 2


def test_the_module_names_no_game():
    import re

    banned = re.compile(
        r"\b(sm64|mario|luigi|bowser|painting|bob[- ]?omb|nintendo|"
        r"coin|goomba|koopa)\b", re.IGNORECASE)
    source = (REPO / "scripts" / "core" / "rl" / "steer.py").read_text(
        encoding="utf-8")
    hits = banned.findall(source)
    assert not hits, f"rl/steer.py names a game: {hits}"
    assert "rl.games" not in source and "rl.adapter" not in source


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_steer")
