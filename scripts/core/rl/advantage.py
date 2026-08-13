"""A_phi: the reasoner's judgement of consequences, distilled into a net.

Read this before touching anything below it.

WHAT IS BEING DISTILLED, AND WHY IT IS AN ADVANTAGE AND NOT A REWARD.
`rl.judge` extracts, for two branches of ONE savestate, a signed
preference m_ij. This module fits a small fast net

    A_phi(h, u) -> R,   P(u_i > u_j | h) = sigmoid((A_i - A_j) / tau)

against those preferences with the Bradley-Terry objective. Note what
A_phi is never asked for: a global goodness for a frame. It answers only
"WHICH CHUNK IS BETTER GIVEN THIS HISTORY", which is exactly the object
policy optimisation consumes --

    grad J = E[ grad log pi(u|h) * A(h, u) ]

-- an advantage relative to the alternatives available at the same state.
That difference is the whole reason this evades the walls in findings.md.
Any offset the reasoner assigns to a PLACE rather than to a consequence
is shared by siblings of one fork and cancels in A_i - A_j. Pose
domination cancels the same way, because siblings share the fork's camera
state. This is a contextual dueling problem embedded in RL, not a reward
model.

THE GAUGE, AND WHY IT NEEDS PINNING. The Bradley-Terry loss is invariant
under A_phi(h, .) += c(h) for any per-history constant, so nothing in the
data determines the level of A -- only its spread within a fork. Left
free, the net will happily drift the level around and the numbers stop
meaning anything comparable across states. `center_weight` pins the gauge
by pushing each fork's own mean to zero, which also makes the name
honest: A is a within-state advantage, and its mean over the alternatives
actually offered is zero.

WHAT A_phi IS ALLOWED TO READ. Pixels-derived history features and the
raw action chunk. NOTHING ELSE. No position, no scene, no counter, no
goal. That is not a style preference: this net is consulted inside the
control loop at steering time, where telemetry is illegal (v3 rule 4),
and it has to survive a ring-1 claim run where telemetry does not exist.
`tests/test_rl_advantage.py` proves the import graph statically.

HOW IT IS SPLIT. BY FORK, never by pair. Two branches of one savestate
share their whole history and most of their pixels; splitting by pair
would put near-copies of the training data in the held-out set and report
a number that means nothing. This repo has already paid for that lesson
once (`reach_probe`: held out BY RUN, never by row).

GAME-AGNOSTIC, and it does not even import the action space: the head
cardinalities arrive as a plain tuple. There is no game name here and
nothing that could produce one.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------
# The net
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class AdvantageSpec:
    """Shape and optimisation, all in one place.

    `tau` is 1.0 on purpose and it is not a free knob. m_ij is a
    DIFFERENCE OF LOG PROBABILITIES, so it already is a log-odds, and
    sigmoid(m) is therefore the natural Bradley-Terry target with no
    rescaling. Setting tau to 1 puts A_phi in the reasoner's own units,
    which is what makes `exp(A/tau)` in the steering prior a
    reweighting by the reasoner's own odds rather than by an arbitrary
    multiple of them. `judge_tau` above 1 SOFTENS an over-confident
    judge, and it is the knob to turn if calibration says the logprob
    gaps are sharper than the judge's accuracy justifies.
    """

    obs_size: int = 96
    context_frames: int = 3
    horizon: int = 20
    cardinalities: tuple = (25, 2, 2, 2, 2, 5)
    depth: int = 24
    hidden: int = 128
    chunk_dim: int = 64
    tau: float = 1.0
    judge_tau: float = 1.0
    lr: float = 3e-4
    weight_decay: float = 1e-4
    center_weight: float = 0.05
    dropout: float = 0.1
    seed: int = 0

    @property
    def onehot_dim(self) -> int:
        return int(sum(self.cardinalities))

    @property
    def n_heads(self) -> int:
        return len(self.cardinalities)


def onehot_chunk(chunk: np.ndarray, cardinalities) -> np.ndarray:
    """[..., H, n_heads] indices -> [..., H, onehot_dim] float32.

    Local rather than imported from `rl.actions` so this module's import
    graph stays free of anything that could reach a game or a substrate.
    """

    chunk = np.asarray(chunk, dtype=np.int64)
    heads = len(cardinalities)
    if chunk.shape[-1] != heads:
        raise ValueError(f"chunk has {chunk.shape[-1]} heads, spec has {heads}")
    flat = chunk.reshape(-1, heads)
    out = np.zeros((flat.shape[0], int(sum(cardinalities))), dtype=np.float32)
    offset = 0
    for head, cardinality in enumerate(cardinalities):
        values = np.clip(flat[:, head], 0, cardinality - 1)
        out[np.arange(flat.shape[0]), offset + values] = 1.0
        offset += cardinality
    return out.reshape(*chunk.shape[:-1], out.shape[-1])


class AdvantageNet(nn.Module):
    """History CNN + chunk temporal-conv + a scalar head.

    Sized after the distilled potential this repo already measured at
    4.2 ms per vec-step for 8 environments on CPU (findings.md,
    2026-08-11). The steering path calls this once per instance per
    chunk, i.e. every `horizon` decisions, so it has an order of
    magnitude more headroom than that measurement needed.
    """

    def __init__(self, spec: AdvantageSpec) -> None:
        super().__init__()
        self.spec = spec
        channels = 3 * int(spec.context_frames)
        depth = int(spec.depth)
        layers, size, in_channels = [], int(spec.obs_size), channels
        for stage in range(4):
            out_channels = depth * (2 ** min(stage, 2))
            layers += [nn.Conv2d(in_channels, out_channels, 4, 2, 1),
                       nn.SiLU()]
            in_channels = out_channels
            size //= 2
        self.vision = nn.Sequential(*layers, nn.Flatten())
        self.vision_dim = in_channels * size * size
        self.vision_out = nn.Sequential(
            nn.Linear(self.vision_dim, int(spec.hidden)), nn.SiLU())

        chunk_layers, length, in_dim = [], int(spec.horizon), spec.onehot_dim
        for _ in range(2):
            chunk_layers += [nn.Conv1d(in_dim, int(spec.chunk_dim), 3, 2, 1),
                             nn.SiLU()]
            in_dim = int(spec.chunk_dim)
            length = (length + 1) // 2
        self.chunk = nn.Sequential(*chunk_layers, nn.Flatten())
        self.chunk_out = nn.Sequential(
            nn.Linear(int(spec.chunk_dim) * length, int(spec.chunk_dim)),
            nn.SiLU())

        self.head = nn.Sequential(
            nn.Linear(int(spec.hidden) + int(spec.chunk_dim), int(spec.hidden)),
            nn.SiLU(), nn.Dropout(float(spec.dropout)),
            nn.Linear(int(spec.hidden), 1))

    def forward(self, history: torch.Tensor, chunk: torch.Tensor) \
            -> torch.Tensor:
        """history [B, C, H, W, 3] uint8/float; chunk [B, T, onehot]. -> [B]."""

        if history.dtype == torch.uint8:
            history = history.float() / 255.0 - 0.5
        batch = history.shape[0]
        images = history.permute(0, 1, 4, 2, 3).reshape(
            batch, -1, history.shape[2], history.shape[3])
        vision = self.vision_out(self.vision(images))
        sequence = self.chunk_out(self.chunk(chunk.transpose(1, 2)))
        return self.head(torch.cat([vision, sequence], dim=-1)).squeeze(-1)


# ---------------------------------------------------------------------
# Training data
# ---------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Comparison:
    """One judged sibling pair, addressed by fork and branch."""

    fork: int
    i: int
    j: int
    m: float
    family: str = "fork"

    def meta(self) -> dict:
        return {"fork": int(self.fork), "i": int(self.i), "j": int(self.j),
                "m": float(self.m), "family": self.family}


class ComparisonSet:
    """Pairs plus the pixels and chunks they address, split BY FORK."""

    def __init__(self, reader, comparisons: list[Comparison]) -> None:
        self.reader = reader
        self.comparisons = list(comparisons)
        self._pixels: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.comparisons)

    def forks(self) -> list[int]:
        return sorted({c.fork for c in self.comparisons})

    def split(self, held_out: float, seed: int = 0) \
            -> tuple["ComparisonSet", "ComparisonSet"]:
        """Hold out whole FORKS. Two branches of one savestate share their
        entire history and most of their pixels; a pair-level split would
        put near-copies of the training rows in the test set."""

        forks = self.forks()
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(forks))
        cut = max(1, int(round(len(forks) * float(held_out))))
        test_forks = {forks[int(i)] for i in order[:cut]}
        train = [c for c in self.comparisons if c.fork not in test_forks]
        test = [c for c in self.comparisons if c.fork in test_forks]
        return (ComparisonSet(self.reader, train),
                ComparisonSet(self.reader, test))

    def history(self, fork: int) -> np.ndarray:
        cached = self._pixels.get(int(fork))
        if cached is None:
            cached = np.asarray(self.reader.pixels(int(fork))["context_obs"],
                                dtype=np.uint8)
            self._pixels[int(fork)] = cached
        return cached

    def chunk(self, fork: int, branch: int) -> np.ndarray:
        record = self.reader.records[int(fork)]
        return np.asarray(record["branches"][int(branch)]["chunk"],
                          dtype=np.int64)

    def batch(self, rows: list[Comparison], spec: AdvantageSpec,
              device) -> dict:
        history = np.stack([self._fit_history(self.history(c.fork), spec)
                            for c in rows])
        chunk_i = onehot_chunk(
            np.stack([self._fit_chunk(self.chunk(c.fork, c.i), spec)
                      for c in rows]), spec.cardinalities)
        chunk_j = onehot_chunk(
            np.stack([self._fit_chunk(self.chunk(c.fork, c.j), spec)
                      for c in rows]), spec.cardinalities)
        return {
            "history": torch.from_numpy(history).to(device),
            "chunk_i": torch.from_numpy(chunk_i).to(device),
            "chunk_j": torch.from_numpy(chunk_j).to(device),
            "m": torch.from_numpy(
                np.array([c.m for c in rows], dtype=np.float32)).to(device),
            "fork": np.array([c.fork for c in rows], dtype=np.int64),
        }

    @staticmethod
    def _fit_history(history: np.ndarray, spec: AdvantageSpec) -> np.ndarray:
        """Pad or trim a context strip to the spec's frame count.

        A harvest whose context is shorter than the net expects must not
        be silently mixed in at a different width -- the oldest frame is
        repeated, which is the same convention `is_first` uses at the
        start of an episode.
        """

        want = int(spec.context_frames)
        if history.shape[0] == want:
            return history
        if history.shape[0] > want:
            return history[-want:]
        pad = np.repeat(history[:1], want - history.shape[0], axis=0)
        return np.concatenate([pad, history], axis=0)

    @staticmethod
    def _fit_chunk(chunk: np.ndarray, spec: AdvantageSpec) -> np.ndarray:
        want = int(spec.horizon)
        if chunk.shape[0] == want:
            return chunk
        if chunk.shape[0] > want:
            return chunk[:want]
        pad = np.repeat(chunk[-1:], want - chunk.shape[0], axis=0)
        return np.concatenate([chunk, pad], axis=0)


# ---------------------------------------------------------------------
# The distiller
# ---------------------------------------------------------------------

class AdvantageDistiller:
    """Fits A_phi to judged pairs, and reports the numbers that gate it."""

    def __init__(self, spec: AdvantageSpec, device: str = "cpu") -> None:
        self.spec = spec
        self.device = torch.device(device)
        torch.manual_seed(int(spec.seed))
        self.net = AdvantageNet(spec).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=float(spec.lr),
            weight_decay=float(spec.weight_decay))
        self.rng = np.random.default_rng(int(spec.seed))
        self.steps = 0
        self.history: list[dict] = []

    # -- the objective ------------------------------------------------
    def losses(self, batch: dict) -> tuple:
        spec = self.spec
        a_i = self.net(batch["history"], batch["chunk_i"])
        a_j = self.net(batch["history"], batch["chunk_j"])
        target = torch.sigmoid(batch["m"] / float(spec.judge_tau))
        logits = (a_i - a_j) / float(spec.tau)
        bt = F.binary_cross_entropy_with_logits(logits, target)
        # THE GAUGE. Bradley-Terry cannot see a per-history offset, so
        # without this the level of A wanders and "advantage" stops being
        # the right word for it. Pinning the mean of the alternatives
        # actually compared makes A zero-mean within a fork by
        # construction.
        centre = 0.5 * (a_i + a_j)
        gauge = float(spec.center_weight) * (centre ** 2).mean()
        return bt + gauge, {"bt": float(bt.detach()),
                            "gauge": float(gauge.detach()),
                            "a_mean": float(centre.mean().detach()),
                            "a_spread": float((a_i - a_j).abs().mean().detach())}

    def train(self, train_set: ComparisonSet, test_set: ComparisonSet,
              steps: int, batch_size: int = 64,
              evaluate_every: int = 100, log=None) -> dict:
        log = log or (lambda message: None)
        rows = train_set.comparisons
        if not rows:
            raise ValueError("no training comparisons")
        best = None
        for step in range(int(steps)):
            picks = [rows[int(i)] for i in
                     self.rng.integers(0, len(rows), size=min(batch_size,
                                                              len(rows)))]
            batch = train_set.batch(picks, self.spec, self.device)
            loss, metrics = self.losses(batch)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
            self.optimizer.step()
            self.steps += 1
            if (step + 1) % int(evaluate_every) == 0 or step == 0:
                report = self.evaluate(test_set)
                row = {"step": self.steps, **metrics, **report}
                self.history.append(row)
                log(f"  step {self.steps}: bt={metrics['bt']:.4f} "
                    f"spread={metrics['a_spread']:.3f} "
                    f"heldout_acc={report.get('accuracy')} "
                    f"n={report.get('n')}")
                if best is None or (report.get("accuracy") or 0.0) \
                        >= best.get("accuracy", 0.0):
                    best = row
        return {"final": self.history[-1] if self.history else {},
                "best": best or {}, "steps": self.steps}

    @torch.no_grad()
    def score(self, history: np.ndarray, chunks: np.ndarray,
              dropout: bool = False) -> np.ndarray:
        """A_phi for K chunks against one history. -> [K] float.

        `dropout` LEAVES THE NET IN TRAIN MODE, which is the only way an
        MC-dropout estimate is an estimate of anything. Without this flag
        a caller that puts the net in train mode and calls `score` in a
        loop gets K IDENTICAL draws, because this method used to force
        eval() on the way in -- an uncertainty term that is silently
        always zero, which is exactly the shape of defect this repo keeps
        paying for.
        """

        spec = self.spec
        was_training = self.net.training
        self.net.train(bool(dropout))
        fitted = ComparisonSet._fit_history(np.asarray(history, np.uint8), spec)
        stacked = np.stack([fitted] * len(chunks))
        one = onehot_chunk(
            np.stack([ComparisonSet._fit_chunk(np.asarray(c, np.int64), spec)
                      for c in chunks]), spec.cardinalities)
        values = self.net(torch.from_numpy(stacked).to(self.device),
                          torch.from_numpy(one).to(self.device))
        self.net.train(was_training)
        return values.detach().cpu().numpy()

    def score_mc(self, history: np.ndarray, chunks: np.ndarray,
                 samples: int = 4) -> tuple:
        """(mean A_phi, mean per-candidate SD) over `samples` dropout passes.

        The local half of lambda(h). Where the distilled preference
        disagrees with itself, the steering weights are shrunk toward
        uniform -- and uniform over a sample from mu IS mu, so the
        fallback is the unsteered policy rather than anything invented.
        """

        samples = max(1, int(samples))
        if samples == 1 or float(self.spec.dropout) <= 0.0:
            return self.score(history, chunks), 0.0
        draws = np.stack([self.score(history, chunks, dropout=True)
                          for _ in range(samples)])
        return draws.mean(axis=0), float(draws.std(axis=0).mean())

    @torch.no_grad()
    def evaluate(self, dataset: ComparisonSet, tie_floor: float = 0.1) -> dict:
        """Held-out agreement with the judge, and the spread it achieved."""

        if not len(dataset):
            return {"n": 0}
        self.net.eval()
        rows = dataset.comparisons
        deltas, targets = [], []
        for start in range(0, len(rows), 64):
            picks = rows[start:start + 64]
            batch = dataset.batch(picks, self.spec, self.device)
            a_i = self.net(batch["history"], batch["chunk_i"])
            a_j = self.net(batch["history"], batch["chunk_j"])
            deltas.extend((a_i - a_j).detach().cpu().numpy().tolist())
            targets.extend([c.m for c in picks])
        self.net.train()
        deltas = np.asarray(deltas, dtype=np.float64)
        targets = np.asarray(targets, dtype=np.float64)
        decisive = np.abs(targets) > float(tie_floor)
        report: dict = {"n": int(len(rows)), "n_decisive": int(decisive.sum())}
        if decisive.any():
            agree = np.sign(deltas[decisive]) == np.sign(targets[decisive])
            report["accuracy"] = round(float(agree.mean()), 4)
            report["accuracy_ci_low"] = round(float(
                agree.mean() - 1.96 * math.sqrt(
                    max(agree.mean() * (1 - agree.mean()), 1e-9)
                    / max(1, decisive.sum()))), 4)
        if len(deltas) > 2:
            report["spearman"] = round(float(_spearman(deltas, targets)), 4)
        report["delta_spread"] = round(float(np.std(deltas)), 4)
        return report

    # -- persistence --------------------------------------------------
    def save(self, path: Path, extra: dict | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"spec": asdict(self.spec), "net": self.net.state_dict(),
                    "steps": self.steps, "history": self.history,
                    "extra": dict(extra or {})}, path)
        return path

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> "AdvantageDistiller":
        blob = torch.load(Path(path), map_location=device, weights_only=False)
        spec = AdvantageSpec(**{**blob["spec"],
                                "cardinalities": tuple(blob["spec"]["cardinalities"])})
        distiller = cls(spec, device=device)
        distiller.net.load_state_dict(blob["net"])
        distiller.steps = int(blob.get("steps", 0))
        distiller.history = list(blob.get("history", []))
        distiller.net.eval()
        return distiller


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    def rank(x):
        order = np.argsort(x)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(len(x), dtype=np.float64)
        return ranks

    ra, rb = rank(a), rank(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denominator = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return float((ra * rb).sum() / denominator) if denominator > 0 else 0.0


# ---------------------------------------------------------------------
# The steering prior
# ---------------------------------------------------------------------

def prior_weights(advantages: np.ndarray, lam: float, tau: float) -> np.ndarray:
    """Resampling weights for q_G(u|h) ~ mu(u|h) * exp(lambda * A/tau).

    THE mu FACTOR IS LOAD-BEARING AND IT IS IMPLICIT HERE ON PURPOSE.
    The candidates handed to this function are DRAWN FROM mu, so
    resampling them with weights proportional to exp(lambda*A/tau) is
    exactly sampling-importance-resampling from mu * exp(lambda*A/tau) --
    the mu factor comes from where the candidates came from, and cannot
    be dropped by a later edit without deleting the sampler itself. A
    chunk mu would never propose therefore has weight zero by
    construction, which is what stops a distilled preference from being
    optimised into a region where it has no evidence.

    `lam` 0 returns the uniform weights, i.e. plain resampling from mu,
    i.e. mu. That identity is the control arm and it is golden-tested.
    """

    advantages = np.asarray(advantages, dtype=np.float64)
    if advantages.size == 0:
        return advantages
    if lam == 0.0:
        return np.full(advantages.shape, 1.0 / advantages.size)
    logits = float(lam) * advantages / max(float(tau), 1e-6)
    logits -= logits.max()
    weights = np.exp(logits)
    total = weights.sum()
    return weights / total if total > 0 else np.full(advantages.shape,
                                                     1.0 / advantages.size)


def anneal(lam0: float, progress: float, floor: float = 0.0) -> float:
    """Linear anneal of lambda toward `floor` as native returns arrive.

    The prior is a statement about where to LOOK, made when the native
    critic has no evidence. As the critic acquires some, the statement
    has to get out of the way, or a distilled preference outlives the
    ignorance that justified it. `progress` in [0,1].
    """

    progress = min(max(float(progress), 0.0), 1.0)
    return float(floor + (lam0 - floor) * (1.0 - progress))


# ---------------------------------------------------------------------
# The control gate
# ---------------------------------------------------------------------

def control_gate(distiller: AdvantageDistiller, dataset: ComparisonSet,
                 truths: dict) -> dict:
    """Does A_phi agree with the KNOWN answers, family by family?

    THE ONE THAT DECIDES WHETHER THIS TOUCHES THE POLICY is
    `stand_vs_approach`. This program's law, measured twice, is that a
    visual signal at range is an ORIENTATION signal and an agent
    satisfies it by AIMING rather than travelling -- the prominence
    potential moved its own construct and not the objective while
    exploration halved, and the displacement ratchet was maximised by
    falling. A distilled preference that scores the branch which STAYED
    PUT above the branch that WALKED toward the reference has reproduced
    that failure exactly, and the only cheap moment to find out is here,
    before it is allowed to choose an action.

    Note what this is NOT: it is not a measure of the judge. The judge is
    measured by `rl.calibrate` on the same pairs. This asks whether the
    NET kept whatever the judge had.
    """

    rows = [c for c in dataset.comparisons
            if (c.fork, c.i, c.j) in truths]
    report: dict = {"n": len(rows)}
    if not rows:
        return {**report, "passed": False, "reason": "no_calibration_pairs"}
    by_family: dict[str, list] = {}
    for start in range(0, len(rows), 64):
        picks = rows[start:start + 64]
        batch = dataset.batch(picks, distiller.spec, distiller.device)
        with torch.no_grad():
            distiller.net.eval()
            delta = (distiller.net(batch["history"], batch["chunk_i"])
                     - distiller.net(batch["history"], batch["chunk_j"])
                     ).detach().cpu().numpy()
            distiller.net.train()
        for row, value in zip(picks, delta):
            truth = truths[(row.fork, row.i, row.j)]
            by_family.setdefault(truth["family"], []).append(
                float(np.sign(value) == np.sign(truth["truth"])))
    for family, values in sorted(by_family.items()):
        n = len(values)
        p = float(np.mean(values))
        se = math.sqrt(max(p * (1 - p), 1e-9) / max(n, 1))
        report[family] = {"n": n, "accuracy": round(p, 4),
                          "ci_low": round(p - 1.96 * se, 4)}
    control = report.get("stand_vs_approach", {})
    # THE BAR IS THE INTERVAL, NOT THE POINT ESTIMATE, and this was
    # TIGHTENED AFTER SEEING THE FIRST NUMBERS -- disclosed here because
    # a criterion moved after the fact is worth nothing unless the
    # direction is stated. It only ever makes the gate harder to pass.
    # The first version asked for accuracy > 0.5 at n >= 5, and on the
    # 2026-08-13 fit that read TRUE at 0.65 with an interval of
    # [0.44, 0.86] -- on pairs A_phi had been TRAINED on. A point
    # estimate above a half, measured on the training half, with an
    # interval containing a half, is not evidence that anything was
    # learned. It is the shape of every result this file records as a
    # failure.
    report["passed"] = bool(control.get("n", 0) >= 5
                            and control.get("ci_low", 0.0) > 0.5)
    report["gate"] = "stand_vs_approach"
    report["criterion"] = "95% CI lower bound above 0.5, n >= 5, HELD OUT"
    report["reason"] = (
        "A_phi prefers the branch that walked over the branch that stood, "
        "by a margin whose interval excludes chance"
        if report["passed"] else
        "A_phi does not prefer walking over standing by a margin that "
        "excludes chance, or there are too few pairs to say; steering is "
        "NOT authorised")
    return report


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def load_labels(labels_dir: Path) -> tuple:
    """labels.jsonl -> (comparisons, truths keyed by (fork, i, j))."""

    path = Path(labels_dir) / "labels.jsonl"
    if not path.exists():
        raise SystemExit(f"no labels at {path}")
    comparisons, truths = [], {}
    for line in path.read_text(encoding="ascii").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (int(row["fork"]), int(row["i"]), int(row["j"]))
        if float(row.get("truth", 0.0)) != 0.0:
            truths[key] = {"truth": float(row["truth"]),
                           "family": str(row.get("family", "?"))}
        if not row.get("usable"):
            continue
        comparisons.append(Comparison(key[0], key[1], key[2],
                                      float(row["m"]),
                                      str(row.get("family", "fork"))))
    return comparisons, truths


def fit(forks: Path, labels: Path, out: Path, steps: int, held_out: float,
        spec_overrides: dict, device: str = "cpu", seed: int = 0,
        log=print) -> dict:
    from rl.fork import ForkReader

    reader = ForkReader(forks)
    comparisons, truths = load_labels(labels)
    if not comparisons:
        raise SystemExit(
            f"{labels} holds no USABLE comparisons; a judge that refused "
            f"every pair is a result, and it belongs in findings.md rather "
            f"than in a net")
    index = reader.index.get("settings") or {}
    spec = AdvantageSpec(
        obs_size=int(index.get("obs_size", 96)),
        context_frames=int(index.get("context_frames", 3)),
        horizon=int(index.get("horizon", 20)),
        seed=int(seed), **spec_overrides)
    dataset = ComparisonSet(reader, comparisons)
    train_set, test_set = dataset.split(held_out, seed=seed)
    log(f"{len(dataset)} comparisons over {len(dataset.forks())} forks "
        f"({len(truths)} with a known answer); "
        f"{len(train_set)} train / {len(test_set)} held out BY FORK")
    distiller = AdvantageDistiller(spec, device=device)
    result = distiller.train(train_set, test_set, steps=steps,
                             batch_size=min(64, max(8, len(train_set))),
                             evaluate_every=max(50, steps // 20), log=log)
    report = {
        "module": "advantage-fit",
        "forks": str(forks), "labels": str(labels),
        "comparisons": len(dataset), "forks_used": len(dataset.forks()),
        "train": len(train_set), "held_out": len(test_set),
        "spec": asdict(spec),
        "held_out_report": distiller.evaluate(test_set),
        "training": result,
        # THE GATE THAT COUNTS IS THE HELD-OUT ONE. The all-pairs version
        # is reported beside it because at this budget the held-out half
        # can be too thin to say anything -- but it is measured on pairs
        # A_phi was FITTED on, so it can only ever be an upper bound, and
        # naming it `control_gate` (as this did) invites it to be quoted
        # as the result. The authorising number is `control_gate`; the
        # leaky one is labelled as leaky.
        "control_gate": control_gate(distiller, test_set, truths),
        "control_gate_all_pairs_LEAKY": control_gate(distiller, dataset,
                                                     truths),
    }
    distiller.save(out, extra=report)
    (Path(out).with_suffix(".json")).write_text(
        json.dumps(report, indent=1), encoding="ascii")
    log(f"A_phi -> {out}; held-out accuracy "
        f"{report['held_out_report'].get('accuracy')}; control gate "
        f"{report['control_gate'].get('passed')}")
    return report


def main(argv: list[str]) -> int:
    import sys

    if not argv or argv[0] != "fit":
        print(__doc__)
        return 2

    def arg(name: str, default):
        if name in argv:
            return type(default)(argv[argv.index(name) + 1])
        return default

    repo = Path(__file__).resolve().parents[3]
    report = fit(
        Path(arg("--forks", str(repo / "runs/v3/forks/dev"))),
        Path(arg("--labels", str(repo / "runs/v3/labels/dev"))),
        Path(arg("--out", str(repo / "runs/v3/advantage/dev.pt"))),
        steps=arg("--steps", 3000),
        held_out=arg("--held-out", 0.25),
        spec_overrides={"judge_tau": arg("--judge-tau", 1.0),
                        "center_weight": arg("--center-weight", 0.05),
                        "dropout": arg("--dropout", 0.1),
                        "lr": arg("--lr", 3e-4)},
        device=arg("--device", "cpu"),
        seed=arg("--seed", 0))
    print(json.dumps({k: v for k, v in report.items() if k != "training"},
                     indent=1))
    return 0


if __name__ == "__main__":
    import sys

    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main(sys.argv[1:]))


__all__ = [
    "AdvantageDistiller",
    "AdvantageNet",
    "AdvantageSpec",
    "Comparison",
    "ComparisonSet",
    "anneal",
    "control_gate",
    "fit",
    "load_labels",
    "onehot_chunk",
    "prior_weights",
]
