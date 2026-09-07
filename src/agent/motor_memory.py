"""Remember the observed effects of controller experiments in visual contexts.

The caller supplies measured progress relative to an equally long no-button
baseline. This memory never treats button presses, camera motion, or a proposed
outcome as a successful experiment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MotorProgram:
    id: int
    head: int
    value: int
    mode: str
    steps: int = 18
    stationary: bool = False
    axis: int = 0

    def apply(self, action: np.ndarray, phase: int) -> None:
        """Overlay a bounded press/release program on the caller's steering."""
        phase = int(phase)
        active = 0 <= phase < self.steps
        if active and self.stationary:
            action[self.axis] = 0
        if self.mode == "hold":
            pressed = active and phase < min(9, self.steps - 3)
        else:
            pressed = active and phase < min(9, self.steps - 3) and phase % 3 == 0
        action[self.head] = self.value if pressed else 0


class MotorMemory:
    """A local contextual bandit over finite controller programs.

    Nearby visual contexts share weighted effect means and uncertainty. Trials
    begin with equal priors; observed negative effects remain negative across
    future goals. Only binary button heads are explored here: multivalued view
    controls need a different outcome measure from destination closing speed.
    """

    def __init__(self, space, path: str | Path | None = None, *, seed: int = 0,
                 steps: int = 18, capacity: int = 512) -> None:
        if steps < 6 or capacity < 1:
            raise ValueError("motor experiments need at least six steps and one context")
        self.path = Path(path) if path is not None else None
        self.capacity = int(capacity)
        self.rng = np.random.default_rng(seed)
        self.names = [h.name for h in space.heads]
        self.programs: list[MotorProgram] = []
        for head, spec in enumerate(space.heads):
            if head != space.axis and spec.kind != "axis" and spec.size == 2:
                for mode in ("tap", "hold"):
                    self.programs.append(MotorProgram(len(self.programs), head, 1, mode, int(steps), axis=int(space.axis)))
        for moving in list(self.programs):
            self.programs.append(MotorProgram(len(self.programs), moving.head, moving.value, moving.mode,
                                              moving.steps, stationary=True, axis=int(space.axis)))
        self.contexts = np.empty((0, 0), dtype=np.float32)
        self.weight = np.zeros((0, len(self.programs)), dtype=np.float32)
        self.total = self.weight.copy()
        self.square = self.weight.copy()
        self.updates = 0
        if self.path is not None and self.path.exists():
            self._load()

    @staticmethod
    def _feature(feature) -> np.ndarray | None:
        if hasattr(feature, "detach"):
            feature = feature.detach().float().cpu().numpy()
        x = np.asarray(feature, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(x))
        if not x.size or not np.isfinite(x).all() or norm < 1e-8:
            return None
        return x / norm

    def _effects(self, feature) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(self.programs)
        means, evidence = np.zeros(n), np.zeros(n)
        uncertainty = np.ones(n)
        x = self._feature(feature)
        if x is None or not len(self.contexts):
            return means, evidence, uncertainty
        if x.size != self.contexts.shape[1]:
            raise ValueError("motor memory visual feature dimension changed")
        similarity = self.contexts @ x
        near = np.flatnonzero(similarity >= 0.88)
        if not len(near):
            return means, evidence, uncertainty
        near = near[np.argsort(similarity[near])[-16:]]
        kernel = np.exp((np.minimum(similarity[near], 1.0) - 1.0) / 0.025)
        evidence = kernel @ self.weight[near]
        sums = kernel @ self.total[near]
        squares = kernel @ self.square[near]
        empirical = sums / np.maximum(evidence, 1e-8)
        variance = np.maximum(0.0, squares / np.maximum(evidence, 1e-8) - empirical ** 2)
        means = sums / (evidence + 1.0)  # one neutral prior observation
        uncertainty = np.sqrt((variance + 1.0) / (evidence + 1.0))
        return means, evidence, uncertainty

    def estimate(self, feature, program: MotorProgram | int) -> tuple[float, float, float]:
        """Return mean effect, local evidence weight, and standard uncertainty."""
        p = self._program_id(program)
        return tuple(float(a[p]) for a in self._effects(feature))

    def select(self, feature, *, exclude=(), stationary: bool | None = None) -> MotorProgram | None:
        """Choose an optimistic experiment; exclude programs already tried here."""
        if self._feature(feature) is None:
            return None
        excluded = {self._program_id(p) for p in exclude}
        candidates = [p.id for p in self.programs if p.id not in excluded
                      and (stationary is None or p.stationary == stationary)]
        if not candidates:
            return None
        means, evidence, uncertainty = self._effects(feature)
        optimism = 0.65 * np.sqrt(np.log(2.0 + float(evidence.sum())))
        score = means + optimism * uncertainty
        # Random ties give controls equal cold-start opportunity across lives.
        score += self.rng.uniform(0.0, 1e-5, size=len(score))
        selected = max(candidates, key=lambda p: score[p])
        return self.programs[selected]

    def _program_id(self, program: MotorProgram | int) -> int:
        p = program.id if isinstance(program, MotorProgram) else int(program)
        if not 0 <= p < len(self.programs):
            raise ValueError("unknown motor program")
        if isinstance(program, MotorProgram) and program != self.programs[p]:
            raise ValueError("motor program belongs to a different controller")
        return p

    def update(self, feature, program: MotorProgram | int, progress: float,
               weight: float = 1.0) -> bool:
        """Record a completed experiment's measured, baseline-subtracted effect.

        Progress is normalized by the caller's ordinary movement scale. Weight
        describes observation reliability in [0, 1], not how desirable the
        result is. An invalid/unobserved outcome must have weight zero. A scene
        cut alone is not a numeric distance change; the caller must evaluate it
        separately after identifying its visible consequence.
        """
        x = self._feature(feature)
        if x is None or not np.isfinite(progress) or not np.isfinite(weight) or weight <= 0:
            return False
        p = self._program_id(program)
        w = min(float(weight), 1.0)
        effect = float(np.clip(progress, -3.0, 3.0))
        if len(self.contexts) and x.size != self.contexts.shape[1]:
            raise ValueError("motor memory visual feature dimension changed")
        similarities = self.contexts @ x if len(self.contexts) else np.empty(0)
        if len(similarities) and similarities.max() >= 0.985:
            idx = int(np.argmax(similarities))
        elif len(self.contexts) < self.capacity:
            idx = len(self.contexts)
            self.contexts = np.vstack([self.contexts, x]) if idx else x[None].copy()
            empty = np.zeros((1, len(self.programs)), dtype=np.float32)
            self.weight = np.vstack([self.weight, empty])
            self.total = np.vstack([self.total, empty])
            self.square = np.vstack([self.square, empty])
        else:
            effects = np.abs(self.total) / np.maximum(self.weight, 1.0)
            retention = np.sqrt(self.weight.sum(axis=1)) * (1.0 + 2.0 * effects.max(axis=1))
            idx = int(np.argmin(retention))
            self.contexts[idx] = x
            self.weight[idx] = self.total[idx] = self.square[idx] = 0
        self.weight[idx, p] += w
        self.total[idx, p] += w * effect
        self.square[idx, p] += w * effect * effect
        self.updates += 1
        return True

    def _signature(self) -> np.ndarray:
        return np.asarray([(p.head, p.value, p.mode == "hold", p.steps, p.stationary, p.axis) for p in self.programs],
                          dtype=np.int64).reshape(-1, 6)

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        with temporary.open("wb") as f:
            np.savez_compressed(f, signature=self._signature(), contexts=self.contexts,
                                weight=self.weight, total=self.total, square=self.square,
                                updates=np.asarray(self.updates))
        temporary.replace(self.path)

    def _load(self) -> None:
        with np.load(self.path, allow_pickle=False) as data:
            signature, current = data["signature"], self._signature()
            legacy = (signature.ndim == 2 and signature.shape == (len(self.programs) // 2, 4)
                      and np.array_equal(signature, current[:len(signature), :4]))
            if not legacy and not np.array_equal(signature, current):
                raise ValueError("saved motor memory controller programs changed")
            contexts, weight, total, square = (np.array(data[k], dtype=np.float32)
                                               for k in ("contexts", "weight", "total", "square"))
            expected = (len(contexts), len(signature))
            if contexts.ndim != 2 or any(a.shape != expected for a in (weight, total, square)):
                raise ValueError("invalid motor memory array shapes")
            if any(not np.isfinite(a).all() for a in (contexts, weight, total, square)) or np.any(weight < 0):
                raise ValueError("invalid motor memory evidence")
            if legacy:
                weight, total, square = (np.pad(a, ((0, 0), (0, len(self.programs) - len(signature))))
                                         for a in (weight, total, square))
            self.contexts, self.weight, self.total, self.square = contexts, weight, total, square
            self.updates = int(data["updates"])

    def report(self) -> list[dict]:
        """Per program, the evidence-weighted mean effect over every context: what the mind reads about controls."""
        out = []
        for p in self.programs:
            n = float(self.weight[:, p.id].sum()) if len(self.weight) else 0.0
            if n <= 0:
                continue
            out.append(dict(control=self.names[p.head], mode=p.mode, while_moving=not p.stationary,
                            effect=round(float(self.total[:, p.id].sum()) / n, 2), trials=round(n, 1)))
        return out

    def summary(self) -> dict:
        return {"contexts": len(self.contexts), "programs": len(self.programs), "updates": self.updates,
                "evidence": round(float(self.weight.sum()), 2),
                "positive": int(np.count_nonzero(self.total > 0)),
                "negative": int(np.count_nonzero(self.total < 0))}
