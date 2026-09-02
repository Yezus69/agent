"""TV mode: the agent sees a screen and holds a controller, nothing else.

``TVFleet`` wraps any fleet and throws away every measurement the platform
happens to expose. What remains is what a person on a couch has: the frame,
a place code computed from the frame (``place.py``), and whatever the coach
teaches itself to read off the screen (``detectors.py``: a HUD counter, a
death screen). Restore (savestates) is a separate question - a tier of the
platform, not information - and passes through unchanged when present.

Blind stepping is gone in TV mode: without a frame there is no place, so
discovery runs sighted. Cell keys depend on the codebook, so the codebook is
persisted with the run and reloaded on relaunch.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from agent.gamespec import GameSpec, MeasureSchema

TV_MEASURE = MeasureSchema(scene_field="scene", place_fields=(), place_res=(), height_field=None,
                           progress_fields=(), death_field="dead", pause_field="paused",
                           scene_names={0: "game"}, first_playable_scene=0)


class TVFleet:
    """A fleet whose measures come from pixels only."""

    PLACE_THRESHOLD = 0.85     # real-game frames: ~1.7 telemetry bins (~500 units) per code on SM64; 0.95 = one code per frame

    def __init__(self, fleet, place_coder=None, *, codebook_path: str | Path | None = None, log=print,
                 place_threshold: float | None = None) -> None:
        self._fleet = fleet
        self.log = log
        if codebook_path is not None:
            Path(codebook_path).parent.mkdir(parents=True, exist_ok=True)
        if place_coder is None:
            from agent.place import PlaceCodebook, PlaceCoder, PlaceEmbedder
            th = self.PLACE_THRESHOLD if place_threshold is None else float(place_threshold)
            place_coder = PlaceCoder(PlaceEmbedder(), PlaceCodebook(threshold=th, path=codebook_path))
        self.coder = place_coder
        inner = fleet.spec
        self.spec = GameSpec(inner.name + "_tv", inner.actions, TV_MEASURE, inner.frames_per_decision, inner.policy_hw,
                             inner.tier, "pixels only: place codes and coach-written detectors")
        self.n = fleet.n
        self.steps = 0
        self.boot_measure = self._tv([fleet.boot_measure], np.stack([fleet.current(0)[0]]))[0] \
            if getattr(fleet, "boot_measure", None) is not None else {"valid": True, "scene": 0, "dead": False, "paused": False}

    def __getattr__(self, name):
        if name == "step_blind":
            raise AttributeError("TV mode has no blind stepping: a place needs a frame")
        return getattr(self._fleet, name)

    # -- measures --------------------------------------------------------
    def _tv(self, inner_measures: list[dict], frames: np.ndarray) -> list[dict]:
        codes = self.coder.batch(frames)
        out = []
        for m, code in zip(inner_measures, codes):
            out.append({"valid": bool(m.get("valid", True)), "scene": 0, "place": int(code),
                        "dead": False, "paused": False})
        return out

    def _with(self, res):
        res.measures = self._tv(res.measures, res.frames)
        return res

    def step(self, actions, frames_per_decision=None):
        self.steps += 1
        return self._with(self._fleet.step(actions, frames_per_decision))

    def observe(self):
        return self._with(self._fleet.observe())

    def measures(self) -> list[dict]:
        return self.observe().measures

    def current(self, i: int):
        frame, m = self._fleet.current(i)
        return frame, self._tv([m], frame[None])[0]

    def observe_rich(self, i: int) -> dict:
        return self.current(i)[1]

    def close(self) -> None:
        cb = getattr(self.coder, "codebook", None)
        if cb is not None and getattr(cb, "path", None):
            cb.save()
        self._fleet.close()


__all__ = ["TVFleet", "TV_MEASURE"]
