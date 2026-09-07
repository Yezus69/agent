"""Visual memory of choices and their consequences, made only from the learner's own play.

A proposed choice is not an experience. ``start`` retains its source picture; ``finish`` commits it
only after the controller tried it and a visible consequence exists. Retrieval geometrically matches
past pictures to the current one, so a remembered failed target can be pointed out in the new view.
Transition history survives the short motor goals between crossings. Nothing here names a game,
reads an adapter, or interprets a scene change as success.
"""

from __future__ import annotations

import json
import threading
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np


def _picture(frame):
    image = np.asarray(frame, dtype=np.uint8)
    h, w = image.shape[:2]
    return cv2.resize(image, (320, max(1, round(h * 320 / w))), interpolation=cv2.INTER_AREA)


def _point(value):
    try:
        p = np.asarray(value, dtype=float)
        return p.tolist() if p.shape == (2,) and np.isfinite(p).all() else None
    except (TypeError, ValueError):
        return None


class _View:
    def __init__(self, image):
        self.image = image
        self.gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        color = cv2.resize(image, (12, 8), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        self.color = color
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [18, 4], [0, 180, 0, 256]).ravel()
        hist /= max(1, hist.sum())
        # Colour distribution tolerates a camera turn; the coarse picture separates similar rooms.
        self.signature = np.r_[color.ravel() / np.sqrt(color.size), np.sqrt(hist)]
        self.signature /= max(1e-6, np.linalg.norm(self.signature))
        self.points = self.descriptors = None

    def features(self):
        if self.points is None:
            detector = cv2.SIFT_create(nfeatures=700, contrastThreshold=0.025)
            keys, self.descriptors = detector.detectAndCompute(self.gray, None)
            self.points = np.array([k.pt for k in keys], np.float32).reshape(-1, 2)
        return self.points, self.descriptors


def _match(source, current):
    """Return a verified source-to-current homography and its supported source points, or None.

    Appearance ranks retrieval candidates; it never establishes a return or a target identity by itself.
    Spatially spread feature agreement is necessary even when two scenes have the same colours.
    """
    a, da = source.features()
    b, db = current.features()
    if da is None or db is None or len(a) < 10 or len(b) < 10:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
    # Repeating floor tiles must not supply several votes for the same corner.
    unique = {}
    for item in good:
        if item.trainIdx not in unique or item.distance < unique[item.trainIdx].distance:
            unique[item.trainIdx] = item
    good = list(unique.values())
    if len(good) < 10:
        return None
    p = a[[m.queryIdx for m in good]]
    q = b[[m.trainIdx for m in good]]
    H, mask = cv2.findHomography(p, q, cv2.RANSAC, 2.5)
    if H is None or mask is None or not np.isfinite(H).all():
        return None
    inliers = mask.ravel().astype(bool)
    support = p[inliers]
    if len(support) < 10 or inliers.mean() < 0.45:
        return None
    h, w = source.gray.shape
    central = (support[:, 0] > 0.08 * w) & (support[:, 0] < 0.92 * w) \
        & (support[:, 1] > 0.18 * h) & (support[:, 1] < 0.88 * h)
    if int(central.sum()) < 8:
        return None                         # matching interface corners do not establish world identity
    area = cv2.contourArea(cv2.convexHull(support)) / (w * h)
    if area < 0.035:
        return None
    corners = np.array([[[0, 0], [w, 0], [w, h], [0, h]]], np.float32)
    warped = cv2.perspectiveTransform(corners, H)[0]
    scale = abs(cv2.contourArea(warped)) / (w * h)
    if not np.isfinite(warped).all() or not 0.2 < scale < 5.0 or not cv2.isContourConvex(warped):
        return None
    confidence = min(1.0, len(support) / 45) * min(1.0, area / 0.15)
    return H, support, float(confidence)


class Experience:
    """Bounded, persistent causal episodes shared by the fast body and the slow mind.

    ``recall`` returns ``(context, images)``; images is empty or one RGB contact sheet. ``finish``
    returns None for a black/loading picture and keeps the token pending for a later visible frame.
    Callers should use outcome="transition" for a load, without claiming the objective succeeded.
    """

    def __init__(self, out_dir, capacity=256):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.capacity = max(16, int(capacity))
        self.records = []
        self.pending = {}
        self.views = {}
        self._landmark_descriptors = {}
        self.serial = 0
        self.lock = threading.RLock()
        notes = self.out / "messages.json"
        self.messages = json.loads(notes.read_text(encoding="utf-8")) if notes.exists() else []
        consequences = self.out / "consequences.json"
        self.consequences = json.loads(consequences.read_text(encoding="utf-8")) if consequences.exists() else []
        index = self.out / "episodes.json"
        if index.exists():
            self.records = json.loads(index.read_text(encoding="utf-8"))
            self.serial = max((r["id"] for r in self.records), default=0)
            for record in self.records:
                for side in ("before", "after"):
                    path = self.out / f"{record['id']:06d}_{side}.jpg"
                    raw = cv2.imread(str(path))
                    if raw is not None:
                        self.views[(record["id"], side)] = _View(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
        region_file = self.out / "regions.json"
        saved = json.loads(region_file.read_text(encoding="utf-8")) if region_file.exists() else {}
        self.depths = {int(k): int(v) for k, v in saved.get("depths", {0: 0}).items()}
        self.active = {int(k): int(v) for k, v in saved.get("active", {}).items()}
        self.bound = set()             # a new live actor must identify itself from its actual first frame
        if not saved:
            for record in self.records:
                self._assign_region(record)

    def _assign_region(self, record):
        actor = record.setdefault("actor", 0)
        source = record.setdefault("before_region", self.active.get(actor, 0))
        destination = source
        if record["outcome"] == "transition":
            visit = record.get("returned_to", {})
            previous = next((r for r in self.records if r["id"] == visit.get("episode")), None)
            destination = previous.get(visit["screen"] + "_region") if previous is not None else None
            if destination is None:
                destination = max(self.depths) + 1
                self.depths[destination] = self.depths[source] + 1
        record["after_region"] = destination
        self.active[actor] = destination

    def start(self, frame, choice):
        """Retain the actual frame in which a subsequently executed target was selected."""
        with self.lock:
            view, actor = _View(_picture(frame)), int(choice.get("actor", 0))
            if actor not in self.bound:
                matches = self._rank(view, sides=("before", "after"))
                previous = next((r for r in self.records if matches and r["id"] == matches[0][1][0]), None)
                self.active[actor] = previous[matches[0][1][1] + "_region"] if previous is not None else 0
                self.bound.add(actor)
            elif self.depths[self.active.get(actor, 0)] > 0:
                # A landing can initially look unfamiliar (including a reset animation). Continued
                # visual recognition can close that loop; a mistaken new region must not stay deeper.
                matches = self._rank(view, sides=("before", "after"))
                current = self.active.get(actor, 0)
                votes = {}
                records = {r["id"]: r for r in self.records}
                for _, key, found in matches:
                    region = records[key[0]][key[1] + "_region"]
                    if found[2] >= 0.5 and self.depths[region] < self.depths[current]:
                        votes.setdefault(region, set()).add(key[0])
                known = next((region for region, episodes in votes.items() if len(episodes) >= 2), None)
                if known is not None:
                    incoming = [r for r in self.records if r["outcome"] == "transition"
                                and r["after_region"] == current and r["before_region"] != current]
                    if len(incoming) == 1 and "returned_to" not in incoming[0]:
                        # Only an unverified first landing is provisional. Two matching pictures
                        # relocalize this actor; they do not merge an established room's history.
                        for record in self.records:
                            for field in ("before_region", "after_region"):
                                if record[field] == current:
                                    record[field] = known
                        for _, pending in self.pending.values():
                            if pending["before_region"] == current:
                                pending["before_region"] = known
                        self.active = {who: known if region == current else region for who, region in self.active.items()}
                        self.depths.pop(current)
                    self.active[actor] = known
            self.serial += 1
            self.pending[self.serial] = (view, {
                "actor": actor, "before_region": self.active[actor],
                "objective": str(choice.get("objective", ""))[:160],
                "goal": str(choice.get("goal", ""))[:160],
                "point": _point(choice.get("point")),
                "objective_point": _point(choice.get("objective_point")),
                "evidence": str(choice.get("evidence", ""))[:160],
                "chooser": str(choice.get("chooser", "mind")),
            })
            return self.serial

    def discard(self, token):
        """A cancelled, unexecuted choice must not become an observed failure."""
        with self.lock:
            self.pending.pop(token, None)

    def annotate(self, token, controls):
        """Attach controls actually tested during this attempt, never proposed or imagined presses."""
        with self.lock:
            record = self.pending[token][1] if token in self.pending else next((r for r in self.records if r["id"] == token), None)
            if record is None:
                return False
            record["controls"] = [{k: c[k] for k in ("head", "value", "mode", "stationary", "executed") if k in c}
                                  for c in controls[:32]]
            if token not in self.pending:
                self.save()
            return True

    def annotate_judgement(self, token, judgement):
        """Attach the mind's verdict on a scene change (progress, setback, neutral) to its committed record."""
        with self.lock:
            record = next((r for r in self.records if r["id"] == int(token)), None)
            if record is None:
                return False
            record["judgement"] = {k: judgement.get(k) for k in ("kind", "valence", "respawn", "name") if k in judgement}
            self.save()
            return True

    def remember_message(self, frame, text):
        """Retain text read from an actual screen and that source picture, independently of motor goals."""
        text = " ".join(str(text or "").split())[:1200]
        key = "".join(c for c in text.casefold() if c.isalnum())
        if len(key) < 3:
            return None
        with self.lock:
            found = next((m for m in self.messages if m["key"] == key), None)
            if found is not None:
                return dict(found)
            serial = max((m["id"] for m in self.messages), default=0) + 1
            note = dict(id=serial, text=text, key=key, image=f"message_{serial:06d}.jpg")
            cv2.imwrite(str(self.out / note["image"]), cv2.cvtColor(np.asarray(frame, dtype=np.uint8), cv2.COLOR_RGB2BGR))
            self.messages.append(note)
            if len(self.messages) > 16:
                (self.out / self.messages.pop(0)["image"]).unlink(missing_ok=True)
            self.save()
            return dict(note)

    def consequence(self, actor, tokens, steps, frames):
        """Retain a witnessed ground/slow/slow sequence without assigning a culprit or floor label."""
        with self.lock:
            tokens = list(dict.fromkeys(int(t) for t in tokens))
            choices = {r["id"]: r for r in self.records}
            choices.update({token: choice for token, (_, choice) in self.pending.items()})
            if (not tokens or len(tokens) > 8 or len(steps) != 3 or len(frames) != 3
                    or not steps[0] < steps[1] < steps[2]
                    or any(t not in choices or choices[t].get("actor", 0) != int(actor) for t in tokens)):
                return False
            serial = max((c["id"] for c in self.consequences), default=0) + 1
            pictures = []
            for state, step, frame in zip(("ground", "slow", "slow"), steps, frames):
                name = f"consequence_{serial:06d}_{len(pictures)}.jpg"
                cv2.imwrite(str(self.out / name), cv2.cvtColor(_picture(frame), cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
                pictures.append(dict(state=state, step=int(step), image=name))
            event = dict(id=serial, actor=int(actor), episodes=tokens, observations=pictures,
                         attempts=[dict(episode=t, **{k: choices[t].get(k) for k in
                                   ("objective", "goal", "controls", "outcome")}) for t in tokens],
                         attribution="The body was observed on ground, then in a slow medium twice after this "
                                     "executed sequence. Temporal association, not proof of which action caused it. "
                                     "No destination or floor surface has been classified by this observation.")
            self.consequences.append(event)
            if len(self.consequences) > 16:
                for picture in self.consequences.pop(0)["observations"]:
                    (self.out / picture["image"]).unlink(missing_ok=True)
            self.save()
            return True

    def _rank(self, current, sides=("before",), exclude=None, shortlist=18, only=None):
        candidates = [(float(view.signature @ current.signature), key, view)
                      for key, view in self.views.items() if key[1] in sides and key[0] != exclude
                      and (only is None or key[0] in only)]
        candidates.sort(key=lambda item: item[0], reverse=True)
        matched = []
        for similarity, key, view in candidates[:shortlist]:
            if similarity < 0.70:
                continue
            found = _match(view, current)
            if found is not None:
                matched.append((found[2] + 0.25 * similarity, key, found))
        matched.sort(key=lambda item: item[0], reverse=True)
        return matched

    def finish(self, token, frame, outcome, decisions=0):
        """Commit an attempt; a delayed load can revise its ordinary arrival into a transition.

        Revision retains the original choice and departure picture. A second ordinary outcome cannot
        overwrite an already observed consequence, and return matching never compares a record to itself.
        """
        after = _View(_picture(frame))
        if float(after.gray.mean()) < 5 or float(after.gray.std()) < 3:
            return None
        with self.lock:
            proposed = self.pending.pop(token, None)
            existing = next((r for r in self.records if r["id"] == token), None)
            if proposed is None:
                source = self.views.get((token, "before"))
                if outcome != "transition" or existing is None or source is None:
                    return None
                proposed = (source, {k: existing[k] for k in
                                     ("objective", "goal", "point", "objective_point", "evidence", "controls",
                                      "actor", "before_region") if k in existing})
            before, choice = proposed
            record = dict(id=int(token), **choice, outcome=str(outcome), decisions=int(decisions))
            if outcome == "transition":
                matches = self._rank(after, sides=("before", "after"), exclude=token)
                if matches:
                    _, key, found = matches[0]
                    record["returned_to"] = dict(episode=key[0], screen=key[1], confidence=round(found[2], 2))
            self._assign_region(record)
            if existing is None:
                self.records.append(record)
            else:
                self.records[self.records.index(existing)] = record
            for side, view in (("before", before), ("after", after)):
                self.views[(token, side)] = view
                cv2.imwrite(str(self.out / f"{token:06d}_{side}.jpg"),
                            cv2.cvtColor(view.image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
            while len(self.records) > self.capacity:
                # Keep the newest quarter intact. Crossings and failures survive ordinary short arrivals.
                older = self.records[:-max(4, self.capacity // 4)]
                def value(r):
                    return 3 if r["outcome"] == "transition" else 2 if r["outcome"] in ("blocked", "sunk", "not_entered") else 1
                victim = min(older, key=lambda r: (value(r), r["id"]))
                self.records.remove(victim)
                for side in ("before", "after"):
                    self.views.pop((victim["id"], side), None)
                    (self.out / f"{victim['id']:06d}_{side}.jpg").unlink(missing_ok=True)
            self.save()
            return dict(record)

    def save(self):
        with self.lock:
            for name, data in (("episodes", self.records), ("messages", self.messages),
                               ("consequences", self.consequences),
                               ("regions", dict(depths=self.depths, active=self.active))):
                temporary = self.out / f"{name}.tmp"
                temporary.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
                temporary.replace(self.out / f"{name}.json")

    def summary(self):
        with self.lock:
            return dict(episodes=len(self.records), pending=len(self.pending), messages=len(self.messages),
                        consequences=len(self.consequences),
                        regions=len(self.depths), active_regions=dict(self.active),
                        transitions=sum(r["outcome"] == "transition" for r in self.records),
                        verified_returns=sum("returned_to" in r for r in self.records))

    @staticmethod
    def _mapped(point, source, current, match):
        point = _point(point)
        if point is None or (np.asarray(point) < 0).any() or (np.asarray(point) > 1).any():
            return None
        H, support, _ = match
        h, w = source.gray.shape
        p = np.asarray(point) * [w, h]
        # Do not extrapolate an object location far beyond the matching part of the old picture.
        if np.linalg.norm(support - p, axis=1).min() > 0.23 * w:
            return None
        q = H @ np.r_[p, 1.0]
        if abs(q[2]) < 1e-6:
            return None
        q = q[:2] / q[2] / [current.gray.shape[1], current.gray.shape[0]]
        return np.round(q, 3).tolist() if (q >= 0).all() and (q <= 1).all() else None

    def departure_image(self, episode):
        """The learner's own source view, for checking a remembered target's appearance."""
        with self.lock:
            source = self.views.get((int(episode), "before"))
            return None if source is None else source.image.copy()

    def landmark(self, episode, patches, eyes, *, body_box=None, hud=None):
        """Propose a broad visual landmark from a retained target's frozen patch appearance.

        ``patches`` is the current unit feature grid already computed by ``eyes.patches``.
        Source inference happens only on a cache miss. Similarity and within-frame contrast
        rank a place to inspect; they do not establish object identity or a walkable approach.
        """
        if patches is None or eyes is None:
            return None
        grid = np.asarray(patches, dtype=np.float32)
        if grid.ndim != 3 or min(grid.shape) == 0 or not np.isfinite(grid).all():
            return None
        episode = int(episode)
        with self.lock:
            record = next((r for r in self.records if r["id"] == episode), None)
            source = self.views.get((episode, "before"))
            if record is None or source is None:
                return None
            point = record.get("objective_point") or record.get("point")
            if _point(point) is None or (np.asarray(point) < 0).any() or (np.asarray(point) > 1).any():
                return None
            key = (id(eyes), id(source), tuple(point))
            cached = self._landmark_descriptors.get(episode)
        if cached is None or cached[0] != key:
            device = getattr(eyes, "device", None)
            guard = eyes.torch.cuda.device(device) if str(device).startswith("cuda") else nullcontext()
            with guard:
                source_grid = eyes.patches(source.image[None])[0]
            sh, sw = source_grid.shape[:2]
            row, col = min(sh - 1, int(point[1] * sh)), min(sw - 1, int(point[0] * sw))
            descriptor = np.asarray(source_grid[row, col], dtype=np.float32).copy()
            descriptor /= max(1e-8, float(np.linalg.norm(descriptor)))
            with self.lock:
                self._landmark_descriptors[episode] = (key, descriptor)
                retained = {r["id"] for r in self.records}
                self._landmark_descriptors = {k: v for k, v in self._landmark_descriptors.items() if k in retained}
        else:
            descriptor = cached[1]
        if descriptor.shape != (grid.shape[-1],):
            return None
        gh, gw = grid.shape[:2]
        valid = np.linalg.norm(grid, axis=-1) > 1e-6
        if hud is not None:
            mask = np.asarray(hud, dtype=np.float32)
            if mask.max(initial=0) > 1:
                mask = mask / 255.0
            valid &= cv2.resize(mask, (gw, gh), interpolation=cv2.INTER_AREA) < 0.25
        if body_box is not None:
            left, top, right, bottom = np.asarray(body_box, dtype=float)
            yy, xx = np.mgrid[:gh, :gw]
            valid &= ~((xx / gw < right) & ((xx + 1) / gw > left)
                       & (yy / gh < bottom) & ((yy + 1) / gh > top))
        if not valid.any():
            return None
        scores = grid @ descriptor
        values = scores[valid]
        background = float(np.median(values))
        spread = max(1e-6, 1.4826 * float(np.median(np.abs(values - background))))
        row, col = np.unravel_index(np.where(valid, scores, -np.inf).argmax(), scores.shape)
        peak = float(scores[row, col])
        if peak <= background + 1e-6:
            return None
        salient = (valid & (scores >= background + 2 * spread)).astype(np.uint8)
        _, labels = cv2.connectedComponents(salient)
        support = int(np.sum(labels == labels[row, col])) if labels[row, col] else 1
        return dict(episode=episode, source_point=list(point), point=[(col + 0.5) / gw, (row + 0.5) / gh],
                    similarity=round(peak, 4), background_similarity=round(background, 4),
                    contrast_z=round((peak - background) / spread, 3), support=support,
                    evidence="Frozen patch appearance near this executed departure target resembles this area. "
                             "This is a broad place to inspect, not verified target identity or walkable ground.")

    def recall(self, frame, limit=3, actor=0):
        """Retrieve witnessed consequences, with geometrically verified targets in the current image."""
        current = _View(_picture(frame))
        with self.lock:
            matched = self._rank(current)
            records = {r["id"]: r for r in self.records}
            recalled, selected = [], []
            for _, key, found in matched:
                record, source = records[key[0]], self.views[key]
                if record.get("chooser", "mind") != "mind" and record["outcome"] != "transition":
                    continue                # the critic's short hops are not the mind's attempts at a thing
                target = self._mapped(record["point"], source, current, found)
                objective = self._mapped(record["objective_point"], source, current, found)
                entry = dict(episode=key[0], objective=record["objective"], goal=record["goal"],
                             outcome=record["outcome"], decisions=record["decisions"],
                             target_now=target, objective_now=objective, controls=record.get("controls", []))
                if "returned_to" in record:
                    entry["returned_to"] = record["returned_to"]
                # Group repeated attempts at the same visible target instead of crowding out alternatives.
                point = objective if objective is not None else target
                group = next((r for r in recalled if point is not None and r.get("target_identity") is not None
                              and np.linalg.norm(np.asarray(point) - r["target_identity"]) < 0.09), None)
                if group is not None:
                    group["attempts"] += 1
                    group["outcomes"][record["outcome"]] = group["outcomes"].get(record["outcome"], 0) + 1
                    continue
                if len(recalled) >= max(1, int(limit)):
                    continue
                entry.update(target_identity=point, attempts=1, outcomes={record["outcome"]: 1})
                recalled.append(entry)
                selected.append(record)
            crossings = [dict(episode=r["id"], goal=r["goal"], objective=r["objective"],
                              source_depth=self.depths[r["before_region"]], destination_depth=self.depths[r["after_region"]],
                              consequence="returned to a previously witnessed view" if "returned_to" in r
                              else "scene changed; destination has no verified earlier visual match",
                              **({"returned_to": r["returned_to"]} if "returned_to" in r else {}),
                              **({"judgement": r["judgement"]} if "judgement" in r else {}))
                         for r in self.records if r["outcome"] == "transition"][-6:]
            backward = {r["id"] for r in self.records if r["outcome"] == "transition"
                        and self.depths[r["after_region"]] < self.depths[r["before_region"]]}
            backtracks = []
            for _, key, found in self._rank(current, only=backward):
                r, source = records[key[0]], self.views[key]
                target = self._mapped(r["point"], source, current, found)
                objective = self._mapped(r["objective_point"], source, current, found)
                if target is not None or objective is not None:
                    backtracks.append(dict(episode=r["id"], target_now=target, objective_now=objective,
                                           source_depth=self.depths[r["before_region"]],
                                           destination_depth=self.depths[r["after_region"]],
                                           evidence="this executed crossing led back to a previously explored outer region"))
            failed = {r["id"] for r in self.records if r["outcome"] in ("not_entered", "blocked")
                      and r.get("decisions", 0) > 0 and r.get("chooser", "mind") == "mind"}
            exhausted = []
            aspect = np.array([1.0, current.gray.shape[0] / current.gray.shape[1]])
            # Retrieve failures independently: recent ordinary arrivals must not hide repeated failed trials.
            for _, key, found in self._rank(current, sides=("before",), only=failed):
                record, source = records[key[0]], self.views[key]
                point = self._mapped(record["objective_point"], source, current, found)
                if point is None:
                    point = self._mapped(record["point"], source, current, found)
                if point is None:
                    continue
                group = next((g for g in exhausted if all(
                    np.linalg.norm((np.asarray(point) - old) * aspect) < 0.10 for old in g["points"])), None)
                if group is None:
                    group = dict(points=[], episodes=[], outcomes={})
                    exhausted.append(group)
                if record["id"] not in group["episodes"]:
                    group["points"].append(np.asarray(point))
                    group["episodes"].append(record["id"])
                    outcome = record["outcome"]
                    group["outcomes"][outcome] = group["outcomes"].get(outcome, 0) + 1
            exhausted_targets = [
                dict(point=np.round(np.mean(g["points"], axis=0), 3).tolist(),
                     episodes=sorted(g["episodes"]), attempts=len(g["episodes"]), outcomes=g["outcomes"],
                     reason="Repeated executed attempts at this matched location were blocked or did not enter; "
                            "try a different visible target or a changed approach before repeating them.")
                for g in exhausted if len(g["episodes"]) >= 2
            ]
            exhausted_targets.sort(key=lambda g: (-g["attempts"], -max(g["episodes"])))
            region = self.active.get(int(actor), 0)
            revisited = {r["after_region"] for r in self.records if r["outcome"] == "transition" and "returned_to" in r}
            # Keep a region-level intention above short approaches. Returning to an outer region
            # must not replace an unfinished exploration with whatever scenery happens to be near.
            edges = [r for r in self.records if r["outcome"] == "transition"
                     and r["before_region"] != r["after_region"]]
            paths, queue = {region: []}, [region]
            for place in queue:
                for edge in edges:
                    dest = edge["after_region"]
                    if edge["before_region"] == place and dest not in paths:
                        paths[dest] = paths[place] + [edge]
                        queue.append(dest)
            deeper = [place for place in paths if place in revisited and self.depths[place] > self.depths[region]]
            frontier = paths[max(deeper, key=lambda place: self.depths[place])][0] if deeper else None
            exploration_goal = None if frontier is None else dict(
                episode=frontier["id"], next_crossing=frontier["objective"],
                reason="Continue exploring the later discovered space through this previously executed crossing. "
                       "First find its departure target in the current world; search the view if it is hidden.")
            forward = {r["id"] for r in self.records if r["outcome"] == "transition"
                       and self.depths[r["after_region"]] > self.depths[r["before_region"]]
                       and r["after_region"] in revisited}
            forward_crossings = []
            # A remembered destination is useful only from its witnessed departure view.
            # Its arrival picture cannot locate the old departure's target in this screen.
            for score, key, found in self._rank(current, sides=("before",), only=forward):
                r, source = records[key[0]], self.views[key]
                target = self._mapped(r["point"], source, current, found)
                objective = self._mapped(r["objective_point"], source, current, found)
                if target is None and objective is None:
                    continue
                destination_active = int(actor) in self.bound and r["after_region"] == region
                forward_crossings.append(dict(episode=r["id"], goal=r["goal"], objective=r["objective"],
                                              target_now=target, objective_now=objective,
                                              controls=r.get("controls", []), confidence=round(found[2], 3),
                                              source_depth=self.depths[r["before_region"]],
                                              destination_depth=self.depths[r["after_region"]],
                                              destination_active=destination_active, match_score=float(score),
                                              evidence="this executed crossing reached a later discovered region from this matched source view"))
            # Rebooted actors have not yet identified their region: saved active state is not
            # current evidence. Even after binding, source geometry outranks region bookkeeping;
            # prefer a different destination without declaring a matching crossing impossible.
            forward_crossings.sort(key=lambda r: (r["destination_active"], -r["match_score"]))
            for entry in forward_crossings:
                entry.pop("match_score")
            context = dict(relevant_attempts=recalled, recent_crossings=crossings, experiences=len(self.records),
                           region=dict(id=region, depth=self.depths[region]), backtracks=backtracks[:4],
                           exploration_goal=exploration_goal,
                           forward_crossings=forward_crossings[:4],
                           exhausted_targets=exhausted_targets[:4],
                           clues=[dict(message=m["id"], text=m["text"]) for m in self.messages[-4:]])
            matched_ids = {key[0] for _, key, _ in matched}
            consequences = [c for c in self.consequences
                            if c["actor"] == int(actor) or matched_ids.intersection(c["episodes"])]
            context["recent_consequences"] = consequences[-3:]
            if recalled or crossings:
                context["meaning"] = ("These are your own executed choices and their observed consequences. Coordinates are "
                                      "verified matches in the CURRENT screen. The memory sheet shows earlier before/after "
                                      "screens, not new candidate IDs. Repeating a crossing into a known view is a return, "
                                      "not evidence of progress. A failed attempt suggests changing the approach or trying "
                                      "another visible object; it does not prove an object impossible. An arrived ground "
                                      "point does not prove the lasting objective completed.")
            # The most recent crossing is causal context even when its landing looks unlike any old
            # departure. Its paired pictures let the mind inspect a return, a fall, or a genuinely new view.
            latest = next((r for r in reversed(self.records) if r["outcome"] == "transition"), None)
            evidence = [frontier] if frontier is not None else selected[:1]
            if latest is not None and (not evidence or evidence[0]["id"] != latest["id"]):
                evidence.append(latest)
            elif len(selected) > 1:
                evidence.append(selected[1])
            sheets = [self._sheet(evidence[:1] if consequences else evidence)] if evidence else []
            if consequences:
                event = consequences[-1]
                photos = [cv2.imread(str(self.out / p["image"])) for p in event["observations"]]
                if all(p is not None for p in photos):
                    row = cv2.cvtColor(np.concatenate(photos, axis=1), cv2.COLOR_BGR2RGB)
                    row = cv2.resize(row, (640, round(row.shape[0] * 640 / row.shape[1])))
                    row = cv2.copyMakeBorder(row, 23, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
                    label = f"Sequence {event['episodes']}: ground -> slow -> slow; cause not isolated"
                    cv2.putText(row, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (255, 255, 255), 1)
                    sheets.append(row)
            return context, ([np.concatenate(sheets, axis=0)] if sheets else [])

    def _sheet(self, selected):
        rows = []
        for record in selected:
            before = self.views[(record["id"], "before")].image.copy()
            after = self.views.get((record["id"], "after"))
            after = before.copy() if after is None else after.image.copy()
            if after.shape != before.shape:
                after = cv2.resize(after, (before.shape[1], before.shape[0]))
            h, w = before.shape[:2]
            for point, color in ((record["point"], (255, 255, 0)), (record["objective_point"], (255, 0, 255))):
                if point is not None:
                    x, y = np.rint(np.asarray(point) * [w, h]).astype(int)
                    cv2.drawMarker(before, (x, y), color, cv2.MARKER_CROSS, 18, 2)
            row = np.concatenate([before, after], axis=1)
            row = cv2.copyMakeBorder(row, 23, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
            outcome = record["outcome"] + (" / RETURNED TO KNOWN VIEW" if "returned_to" in record else "")
            label = f"Memory {record['id']}: chosen target (left) -> {outcome} (right), {record['decisions']} decisions"
            cv2.putText(row, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 1, cv2.LINE_AA)
            rows.append(row)
        return np.concatenate(rows, axis=0)


__all__ = ["Experience"]
