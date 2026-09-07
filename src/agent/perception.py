"""Bounded, timestamped visual evidence for reconciling a delayed observer.

Background motion carries world landmarks. A controlled body's location must be
recovered from its own image evidence instead: seed its tracker in the frame the
observer actually saw, then replay every intervening frame. This history keeps
those frames and their original observations independent of reused input buffers.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from dataclasses import dataclass, fields, replace

import numpy as np

from agent.ground import Motion


def _snapshot(value: np.ndarray | None) -> np.ndarray | None:
    if value is None:
        return None
    a = np.asarray(value)
    # A bytes owner prevents a consumer from re-enabling writes with setflags.
    return np.frombuffer(a.tobytes(order="C"), dtype=a.dtype).reshape(a.shape)


class _FrozenMotion(Motion):
    """A Motion with the usual carry/ok API and immutable captured evidence."""

    def __init__(self, source: Motion) -> None:
        for field in fields(Motion):
            value = getattr(source, field.name)
            object.__setattr__(self, field.name, _snapshot(value) if field.name == "H" else value)

    def __setattr__(self, name, value) -> None:
        raise AttributeError("visual motion snapshots are immutable")

    def __delattr__(self, name) -> None:
        raise AttributeError("visual motion snapshots are immutable")


@dataclass(frozen=True, slots=True)
class FrameObservation:
    step: int
    rgb: np.ndarray
    gray: np.ndarray
    motion: Motion
    box: np.ndarray | None
    feet: np.ndarray | None
    known: bool
    fresh: bool
    fixed: bool


def _body_snapshot(body) -> dict:
    return dict(box=_snapshot(body.box), feet=_snapshot(body.feet),
                known=bool(body.known), fresh=bool(body.fresh), fixed=bool(body.fixed))


class VisualHistory:
    """At most ``capacity`` working-resolution frames, indexed by decision step.

    Call ``append`` once per observation, using the tracker's working RGB/gray
    images (normally 320 pixels wide), rather than the full-resolution VLM frame.
    ``since`` returns exact transitions only; missing frames and scene cuts make
    an old observation unusable instead of silently carrying it into a new scene.
    """

    def __init__(self, capacity: int = 96) -> None:
        if int(capacity) != capacity or capacity < 1:
            raise ValueError("visual history capacity must be a positive integer")
        self.capacity = int(capacity)
        self._frames: OrderedDict[int, FrameObservation] = OrderedDict()

    def __len__(self) -> int:
        return len(self._frames)

    def append(self, step: int, rgb: np.ndarray, gray: np.ndarray, motion: Motion, body) -> None:
        if self._frames and step <= next(reversed(self._frames)):
            raise ValueError("visual observations must have increasing steps")
        record = FrameObservation(step=step, rgb=_snapshot(rgb), gray=_snapshot(gray),
                                  motion=_FrozenMotion(motion), **_body_snapshot(body))
        self._frames[step] = record
        if len(self._frames) > self.capacity:
            self._frames.popitem(last=False)

    def get(self, step: int) -> FrameObservation | None:
        return self._frames.get(step)

    def since(self, step: int, now: int) -> list[FrameObservation] | None:
        """Frames ``step + 1 .. now`` in order, or None without continuous evidence.

        The source frame must still exist, even at zero latency. A cut entering
        the source frame is harmless; a cut after it invalidates reconciliation.
        """
        if step > now or step not in self._frames or now not in self._frames:
            return None
        result = []
        for k in range(step + 1, now + 1):
            frame = self._frames.get(k)
            if frame is None or frame.motion.cut:
                return None
            result.append(frame)
        return result

    def retrack(self, step: int, body) -> FrameObservation | None:
        """Replace only the body's observation after replaying a corrected track.

        Pixel and motion evidence are shared unchanged. Existing references keep
        their original immutable body snapshots; an expired step is not revived.
        """
        frame = self._frames.get(step)
        if frame is None:
            return None
        updated = replace(frame, **_body_snapshot(body))
        self._frames[step] = updated
        return updated

    def clear(self) -> None:
        self._frames.clear()


class BodyObserver:
    """Locate the body without navigation language or a previous track to copy.

    Positional boxes were confused with yxyx and navigation requests shifted
    otherwise accurate body measurements. Named extents in a separate, short
    image-only request keep the tracker grounded in the observation it saw.
    """

    PROMPT = (
        "Locate the controlled character from its actual visible pixels. "
        "Return ONLY a JSON object with four separately NAMED extents of the character: "
        '{"left_x":0,"top_y":0,"right_x":0,"bottom_y":0,"feet_visible":true}. '
        "Values use normalized 0-1000 image coordinates. Include the full head and all feet. "
        "If the controlled character is hidden or absent, return null for all four extents. "
        "Set feet_visible=false if its feet are outside the picture or cannot be seen; do not infer unseen feet."
    )

    def __init__(self, llm) -> None:
        self.llm = llm

    def look(self, frame: np.ndarray) -> dict:
        reply, box, error, feet_visible = "", None, None, None
        try:
            reply = self.llm.chat(
                [{"role": "user", "content": self.PROMPT}], [frame],
                max_tokens=140, temperature=0.0,
                extra={"chat_template_kwargs": {"enable_thinking": False}},
            )
            start, end = reply.find("{"), reply.rfind("}")
            obj = json.loads(reply[start:end + 1])
            feet_visible = obj.get("feet_visible") if isinstance(obj.get("feet_visible"), bool) else None
            values = [obj.get(key) for key in ("left_x", "top_y", "right_x", "bottom_y")]
            if all(value is None for value in values):
                pass
            elif any(value is None or isinstance(value, bool) for value in values):
                raise ValueError("incomplete body extents")
            else:
                extents = np.asarray(values, dtype=np.float64)
                # Some endpoints answer fractions despite the requested native grid.
                if extents.max() > 1.5:
                    extents /= 1000.0
                if not np.isfinite(extents).all() or (extents < 0).any() or (extents > 1).any():
                    raise ValueError("body extents outside image")
                if (extents[2:] - extents[:2] < 0.01).any():
                    raise ValueError("body extents have no area")
                box = extents.tolist()
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
        # Small or occluded feet can be missed even in a useful full-body view.
        # Near the lower edge, explicit absence means the box cannot supply a ground anchor.
        feet_clipped = box is not None and feet_visible is False and box[3] >= 0.9
        feet = None if box is None or feet_clipped else [(box[0] + box[2]) / 2, box[3]]
        return dict(avatar=box, avatar_point=feet,
                    body_status="occluded" if box is None or feet_clipped else "corrected",
                    feet_visible=feet_visible, feet_clipped=feet_clipped,
                    body_reply=reply, body_error=error)


class TargetObserver:
    """Measure a named target by locating it, then inspecting a magnified crop.

    The coarse box only selects where to look. Only the second observation can
    supply a target position; neither measurement asserts a walkable approach.
    """

    def __init__(self, llm) -> None:
        self.llm = llm
        self.references = OrderedDict()
        self.contexts = OrderedDict()
        self.reference_lock = threading.Lock()

    @staticmethod
    def _reference_key(reference, target: str):
        rgb = np.ascontiguousarray(reference, dtype=np.uint8)
        digest = hashlib.blake2b(digest_size=20)
        digest.update(str(rgb.shape).encode())
        digest.update(rgb.data)
        digest.update(target.encode())
        return rgb, digest.digest()

    def _reference(self, reference, target: str):
        """Cache a target measured in its own earlier image, independent of the current view."""
        rgb, key = self._reference_key(reference, target)
        with self.reference_lock:
            if key in self.references:
                crop, evidence = self.references[key]
                self.references.move_to_end(key)
                return rgb if crop is None else crop, dict(evidence, cached=True)
            crop = None
            evidence = dict(mode="full", box=None, reply="", error=None)
            try:
                evidence["reply"] = self._query(rgb, target)
                box = self._extents(evidence["reply"])
                evidence["box"] = None if box is None else box.tolist()
                if box is not None:
                    h, w = rgb.shape[:2]
                    lo = np.floor(box[:2] * [w, h]).astype(int)
                    hi = np.ceil(box[2:] * [w, h]).astype(int)
                    crop = rgb[lo[1]:hi[1], lo[0]:hi[0]].copy()
                    if not crop.size:
                        crop = None
                        raise ValueError("empty source target crop")
                    evidence["mode"] = "crop"
            except Exception as exc:  # noqa: BLE001
                evidence["error"] = str(exc)
            self.references[key] = (crop, evidence)
            if len(self.references) > 32:
                self.references.popitem(last=False)
            return rgb if crop is None else crop, dict(evidence, cached=False)

    def context(self, frame, target_text: str, reference) -> dict:
        """Locate an earlier target's surroundings as a context cue, not evidence of the target."""
        target = str(target_text).strip()[:300]
        evidence = dict(remembered_target=target, source_context=None)
        result = dict(box=None, point=None, visibility="absent", description=None, evidence=evidence)
        if reference is None or not target:
            return result
        rgb, key = self._reference_key(reference, target)
        with self.reference_lock:
            cached = key in self.contexts
            if cached:
                description, source = self.contexts[key]
                self.contexts.move_to_end(key)
            else:
                prompt = (
                    f"This is your own earlier image of the remembered target: {target}. "
                    "Describe one stable larger structure or surface that visibly contains or surrounds that target. "
                    "Give a short concrete visual description of its material, color and shape, not the exact target itself. "
                    "Do not give game names, place names, routes, directions, the controlled character or interface. "
                    "If no such surrounding structure is visible, return null. "
                    'Otherwise JSON only: {"context":"short description"}.'
                )
                description, source = None, dict(prompt=prompt, reply="", error=None)
                try:
                    source["reply"] = self.llm.chat(
                        [{"role": "user", "content": prompt}], [rgb], max_tokens=140, temperature=0.0,
                        extra={"chat_template_kwargs": {"enable_thinking": False}},
                    )
                    reply = source["reply"].strip().strip("`").removeprefix("json").strip()
                    value = None if reply == "null" else json.loads(reply[reply.find("{"):reply.rfind("}") + 1]).get("context")
                    if isinstance(value, str) and value.strip() and value.strip().casefold() != target.casefold():
                        description = value.strip()[:300]
                except Exception as exc:  # noqa: BLE001
                    source["error"] = str(exc)
                self.contexts[key] = (description, source)
                if len(self.contexts) > 32:
                    self.contexts.popitem(last=False)
        evidence["source_context"] = dict(source, cached=cached)
        if description is not None:
            result = self.look(frame, description, reference=None)
            result["description"] = description
            result["evidence"].update(evidence)
        return result

    @staticmethod
    def _extents(reply: str) -> np.ndarray | None:
        if reply.strip().strip("`").removeprefix("json").strip() == "null":
            return None
        obj = json.loads(reply[reply.find("{"):reply.rfind("}") + 1])
        values = [obj[key] for key in ("left_x", "top_y", "right_x", "bottom_y")]
        if all(value is None for value in values):
            return None
        if any(value is None or isinstance(value, bool) for value in values):
            raise ValueError("incomplete target extents")
        box = np.asarray(values, dtype=np.float64)
        if box.max() > 1.5:
            box /= 1000.0
        if not np.isfinite(box).all() or (box < 0).any() or (box > 1).any():
            raise ValueError("target extents outside image")
        if (box[2:] - box[:2] < 0.002).any():
            raise ValueError("target extents have no area")
        return box

    def _query(self, frame, target: str, reference=None) -> str:
        prompt = (
            f"Locate this target in the image: {target}. "
            "Ignore colored markers and number labels. Give its tight visible extents as four "
            "separately NAMED fields in normalized 0-1000 image coordinates. "
            "If absent return null for every coordinate. JSON only: "
            '{"left_x":0,"top_y":0,"right_x":0,"bottom_y":0}.'
        )
        images = [frame]
        if reference is not None:
            prompt = (
                f"Image 1 is the CURRENT view. Image 2 is your own earlier view of this target: {target}. "
                "Find the same kind of target in Image 1 by comparing its visible shape, color and parts with Image 2. "
                "Similar surrounding materials alone do not establish a match. "
                "If the target is absent in Image 1, return all null. "
                "Give tight extents ONLY in Image 1, as separately NAMED normalized 0-1000 coordinates. "
                'JSON only: {"left_x":0,"top_y":0,"right_x":0,"bottom_y":0}.'
            )
            images.append(reference)
        return self.llm.chat(
            [{"role": "user", "content": prompt}], images,
            max_tokens=140, temperature=0.0,
            extra={"chat_template_kwargs": {"enable_thinking": False}},
        )

    def look(self, frame: np.ndarray, target_text: str, reference=None, proposal=None) -> dict:
        """An earlier reference supplies appearance; an optional current point only selects an inspection crop."""
        from PIL import Image

        target = str(target_text).strip()[:300]
        evidence = dict(target=target, reference_used=reference is not None, coarse_reply="", refined_reply="", error=None)
        result = dict(box=None, point=None, visibility="unresolved", evidence=evidence)
        try:
            if not target:
                raise ValueError("no target description")
            rgb = np.asarray(frame, dtype=np.uint8)
            h, w = rgb.shape[:2]
            if reference is not None:
                reference, evidence["reference_source"] = self._reference(reference, target)
            evidence["coarse_reply"] = self._query(rgb, target, reference)
            coarse = self._extents(evidence["coarse_reply"])
            evidence["coarse_box"] = None if coarse is None else coarse.tolist()
            if coarse is None:
                # A small target can be missed in the full view. Inspect the planner's
                # proposed location before giving up, without accepting its identity claim.
                point = None if proposal is None else np.asarray(proposal, dtype=float)
                if (point is None or point.shape != (2,) or not np.isfinite(point).all()
                        or (point < 0).any() or (point > 1).any()):
                    result["visibility"] = "absent"
                    return result
                coarse = np.r_[point, point]
                evidence["inspection_proposal"] = point.tolist()
            pixels = coarse * [w, h, w, h]
            margin = max(float(np.max(pixels[2:] - pixels[:2])) / 2, 0.2 * min(w, h))
            x0, y0 = np.maximum(0, np.floor(pixels[:2] - margin)).astype(int)
            x1, y1 = np.minimum([w, h], np.ceil(pixels[2:] + margin)).astype(int)
            if x1 <= x0 or y1 <= y0:
                raise ValueError("empty target crop")
            evidence["crop_box"] = [int(x0), int(y0), int(x1), int(y1)]
            crop = Image.fromarray(rgb[y0:y1, x0:x1])
            scale = max(1.0, 640.0 / max(crop.size))
            crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.LANCZOS)
            # Earlier imagery helps choose where to inspect. Measure the inspected
            # target from this image alone so earlier coordinates cannot leak into it.
            evidence["refined_reply"] = self._query(np.asarray(crop), target)
            refined = self._extents(evidence["refined_reply"])
            evidence["refined_box"] = None if refined is None else refined.tolist()
            if refined is None:
                result["visibility"] = "absent"
                return result
            box = (refined * [x1 - x0, y1 - y0, x1 - x0, y1 - y0]
                   + [x0, y0, x0, y0]) / [w, h, w, h]
            if evidence["coarse_box"] is not None and np.any(
                    np.minimum(box[2:], coarse[2:]) <= np.maximum(box[:2], coarse[:2])):
                raise ValueError("coarse and magnified observations locate disjoint targets")
            result.update(box=box.tolist(), point=((box[:2] + box[2:]) / 2).tolist(), visibility="visible")
        except Exception as exc:  # noqa: BLE001
            evidence["error"] = str(exc)
        return result


__all__ = ["BodyObserver", "TargetObserver", "FrameObservation", "VisualHistory"]
