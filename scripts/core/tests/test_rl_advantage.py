"""GOLDEN — rl.advantage: an ADVANTAGE, on pixels and actions only.

WHAT THIS MODULE IS AND WHY THE DISTINCTION MATTERS. A_phi(h, u) answers
"which chunk is better GIVEN THIS HISTORY", never "how good is this
frame". The second question is the one this repo has already killed
twice: per-frame VLM scores are pose-dominated (two frames from one spot,
camera swung round, scored 0.26 and 0.00) and regressing them on position
gives R^2 0.014-0.067 against a null that is never beaten. A difference
between siblings of one savestate cannot contain either failure, because
the offending term is common to both and cancels.

What this suite proves, and what each test would catch:

  1. BRADLEY-TERRY RECOVERS THE ORDER the judge gave, on data where the
     right answer is constructed and known.
  2. THE GAUGE IS PINNED. The BT loss cannot see a per-history offset, so
     without the centring term the level of A drifts and "advantage"
     stops being the right word. The mean over the alternatives actually
     compared must sit near zero.
  3. THE SPLIT IS BY FORK, NEVER BY PAIR. Two branches of one savestate
     share their whole history and most of their pixels; a pair-level
     split reports a held-out number measured on near-copies of the
     training rows. This repo already fixed that once in `reach_probe`
     (held out BY RUN, never by row).
  4. lambda = 0 GIVES EXACTLY THE POLICY. `prior_weights` must return
     uniform weights, because uniform resampling of a sample from mu IS
     mu -- that identity is what makes the control arm bit-identical.
  5. THE mu FACTOR CANNOT BE DELETED. Weights are defined only over the
     candidates handed in, so a chunk mu never proposed has probability
     zero by construction rather than by a check someone could remove.
  6. ANNEALING REACHES ITS FLOOR and never overshoots.
  7. A_phi READS PIXELS AND ACTIONS AND NOTHING ELSE. Proved statically:
     this net is consulted inside the control loop, where telemetry is
     illegal (v3 rule 4), and it has to survive a ring-1 claim run where
     telemetry does not exist at all.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from dataclasses import asdict  # noqa: E402

from rl.advantage import (  # noqa: E402
    AdvantageDistiller, AdvantageSpec, Comparison, ComparisonSet, anneal,
    onehot_chunk, prior_weights)

CARDS = (5, 2, 2)
SPEC = AdvantageSpec(obs_size=16, context_frames=2, horizon=6,
                     cardinalities=CARDS, depth=8, hidden=32, chunk_dim=16,
                     dropout=0.0, seed=7)


class _FakeReader:
    """A fork corpus whose right answer is constructed, not judged.

    Branch quality is a function of the FIRST head's value, and the
    history is noise. So a net that has learned anything has learned it
    from the chunk, which is the only thing that separates siblings.
    """

    def __init__(self, forks: int = 24, branches: int = 4,
                 seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.records = []
        self._pixels = {}
        self.quality = {}
        for fork in range(forks):
            chunks = []
            for branch in range(branches):
                value = int(rng.integers(0, CARDS[0]))
                chunk = np.zeros((SPEC.horizon, len(CARDS)), dtype=np.int64)
                chunk[:, 0] = value
                chunk[:, 1] = int(rng.integers(0, CARDS[1]))
                chunks.append(chunk.tolist())
                self.quality[(fork, branch)] = float(value)
            self.records.append({
                "index": fork, "horizon": SPEC.horizon,
                "branches": [{"chunk": c, "source": "policy" if k < 2
                              else "hold"} for k, c in enumerate(chunks)]})
            self._pixels[fork] = {
                "context_obs": rng.integers(
                    0, 255, (SPEC.context_frames, SPEC.obs_size,
                             SPEC.obs_size, 3), dtype=np.uint8)}

    def pixels(self, index: int) -> dict:
        return self._pixels[int(index)]


def _dataset(reader, noise: float = 0.0, seed: int = 0) -> ComparisonSet:
    rng = np.random.default_rng(seed)
    rows = []
    for record in reader.records:
        fork = record["index"]
        n = len(record["branches"])
        for i in range(n):
            for j in range(i + 1, n):
                gap = reader.quality[(fork, i)] - reader.quality[(fork, j)]
                if gap == 0:
                    continue
                m = gap + (rng.normal(0, noise) if noise else 0.0)
                rows.append(Comparison(fork, i, j, float(m)))
    return ComparisonSet(reader, rows)


def test_bradley_terry_recovers_the_order():
    reader = _FakeReader(forks=24, seed=1)
    train, test = _dataset(reader, seed=2).split(0.25, seed=3)
    distiller = AdvantageDistiller(SPEC)
    distiller.train(train, test, steps=400, batch_size=32, evaluate_every=200)
    report = distiller.evaluate(test)
    assert report["n_decisive"] > 10, report
    assert report["accuracy"] >= 0.75, (
        f"held-out agreement with the judge is {report['accuracy']}; a net "
        f"that cannot recover a constructed order will not recover a real "
        f"one: {report}")


def test_the_gauge_is_pinned_so_A_is_an_advantage():
    reader = _FakeReader(forks=16, seed=4)
    train, test = _dataset(reader, seed=5).split(0.25, seed=6)
    distiller = AdvantageDistiller(SPEC)
    distiller.train(train, test, steps=300, batch_size=32, evaluate_every=300)
    record = reader.records[0]
    chunks = [np.asarray(b["chunk"], dtype=np.int64)
              for b in record["branches"]]
    values = distiller.score(reader.pixels(0)["context_obs"], chunks)
    assert abs(float(np.mean(values))) < 1.0, (
        f"A must be roughly zero-mean over the alternatives offered, got "
        f"mean {float(np.mean(values))}; the Bradley-Terry loss cannot see "
        f"a per-history offset, so nothing else pins the level")
    assert float(np.std(values)) > 1e-3, "a flat A has learned nothing"


def test_the_split_holds_out_whole_forks():
    reader = _FakeReader(forks=20, seed=7)
    dataset = _dataset(reader, seed=8)
    train, test = dataset.split(0.3, seed=9)
    overlap = set(train.forks()) & set(test.forks())
    assert not overlap, (
        f"forks {sorted(overlap)} appear on both sides; two branches of one "
        f"savestate share their history and most of their pixels, so a "
        f"pair-level split measures memorisation")
    assert len(train) + len(test) == len(dataset)
    assert test.forks(), "an empty held-out set proves nothing"


def test_lambda_zero_is_exactly_the_policy():
    values = np.array([3.0, -1.0, 0.5, 7.0])
    weights = prior_weights(values, lam=0.0, tau=1.0)
    assert np.allclose(weights, 0.25), weights
    assert abs(float(weights.sum()) - 1.0) < 1e-12


def test_the_mu_factor_is_where_the_candidates_came_from():
    """A chunk mu never proposed has weight zero, structurally."""

    values = np.array([0.0, 10.0])
    weights = prior_weights(values, lam=1.0, tau=1.0)
    assert weights.shape == (2,), weights
    assert weights[1] > weights[0], weights
    # There is no argument by which a third chunk could receive weight:
    # the function only ever returns as many weights as candidates, and
    # the candidates are a sample from mu.
    assert len(weights) == len(values)
    # An extreme advantage must not produce a NaN or a zero-sum vector.
    hot = prior_weights(np.array([0.0, 1e6]), lam=1.0, tau=1.0)
    assert np.isfinite(hot).all() and abs(float(hot.sum()) - 1.0) < 1e-9, hot


def test_annealing_reaches_the_floor_and_stops():
    assert anneal(1.0, 0.0) == 1.0
    assert abs(anneal(1.0, 0.5) - 0.5) < 1e-12
    assert anneal(1.0, 1.0) == 0.0
    assert anneal(1.0, 3.0) == 0.0, "progress past 1 must not go negative"
    assert abs(anneal(1.0, 1.0, floor=0.2) - 0.2) < 1e-12


def test_onehot_is_local_and_correct():
    chunk = np.array([[0, 1, 0], [4, 0, 1]], dtype=np.int64)
    hot = onehot_chunk(chunk, CARDS)
    assert hot.shape == (2, sum(CARDS))
    assert hot.sum() == 6.0, hot
    assert hot[0, 0] == 1.0 and hot[0, 5 + 1] == 1.0
    assert hot[1, 4] == 1.0 and hot[1, 5] == 1.0


def test_A_phi_reads_pixels_and_actions_and_nothing_else():
    import re

    source = (REPO / "scripts" / "core" / "rl" / "advantage.py").read_text(
        encoding="utf-8")
    for forbidden in ("rl.games", "rl.adapter", "rl.reward", "rl.goals",
                      "rl.reach", "rl.portals", "Ring2", "GameState",
                      "sm64rl"):
        assert forbidden not in source, (
            f"rl/advantage.py reaches {forbidden}; A_phi is consulted inside "
            f"the control loop, where telemetry is illegal (v3 rule 4), and "
            f"has to survive a ring-1 claim run where it does not exist")
    banned = re.compile(
        r"\b(sm64|mario|luigi|bowser|castle|painting|bob[- ]?omb|nintendo|"
        r"coin|goomba|koopa)\b", re.IGNORECASE)
    assert not banned.findall(source), banned.findall(source)
    # The forward signature is the proof that carries: history and chunk.
    assert re.search(r"def forward\(self, history[^)]*chunk", source), \
        "AdvantageNet.forward must take exactly (history, chunk)"


def test_mc_dropout_actually_varies_or_reports_exactly_zero():
    """The uncertainty term that was silently always zero.

    `score` forced eval() on the way in, so a caller doing K passes for
    an MC-dropout estimate got K identical draws and an uncertainty of
    exactly 0.0 -- and the steering weights it fed were therefore never
    shrunk, forever, with nothing saying so.
    """

    reader = _FakeReader(forks=6, seed=12)
    wet = AdvantageSpec(**{**asdict(SPEC), "dropout": 0.5,
                           "cardinalities": CARDS})
    distiller = AdvantageDistiller(wet)
    history = reader.pixels(0)["context_obs"]
    chunks = [np.asarray(b["chunk"], dtype=np.int64)
              for b in reader.records[0]["branches"]]
    _mean, spread = distiller.score_mc(history, chunks, samples=8)
    assert spread > 0.0, (
        "dropout is on and eight passes agreed exactly; the uncertainty "
        "term is a no-op")
    # With dropout off it must report zero rather than a fabricated number.
    dry = AdvantageDistiller(AdvantageSpec(**{**asdict(SPEC), "dropout": 0.0,
                                              "cardinalities": CARDS}))
    _m, zero = dry.score_mc(history, chunks, samples=8)
    assert zero == 0.0, zero
    # And plain `score` must leave the module's mode as it found it.
    distiller.net.eval()
    distiller.score(history, chunks)
    assert not distiller.net.training, "score() changed the module's mode"


def test_a_short_history_is_padded_rather_than_silently_mixed():
    reader = _FakeReader(forks=4, seed=10)
    dataset = _dataset(reader, seed=11)
    short = reader.pixels(0)["context_obs"][:1]
    fitted = ComparisonSet._fit_history(short, SPEC)
    assert fitted.shape[0] == SPEC.context_frames, fitted.shape
    assert np.array_equal(fitted[0], fitted[-1]), \
        "the oldest frame is repeated, matching the is_first convention"
    long_chunk = np.zeros((SPEC.horizon + 3, len(CARDS)), dtype=np.int64)
    assert ComparisonSet._fit_chunk(long_chunk, SPEC).shape[0] == SPEC.horizon
    assert len(dataset) > 0


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_advantage")
