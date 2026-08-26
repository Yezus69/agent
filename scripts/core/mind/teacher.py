"""Optional VLM driver that supplies experience to the learning agent.

Each environment keeps an asynchronous visual driving session whose fresh
directive may override the executed action. Those transitions enter ordinary
replay, with behavior cloning only as an auxiliary signal; evaluation can
remain student-only.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

from mind.mission import tokens as _mission_tokens

GO_DIRS = {"right": 0, "forward-right": 1, "forward": 2, "forward-left": 3,
           "left": 4, "back-left": 5, "back": 6, "back-right": 7}
_GO = re.compile(r"GO:\s*([a-z\-]+)", re.IGNORECASE)
_TGT = re.compile(r"TARGET:\s*(.+?)\s*(?:REACHED:|$)",
                  re.IGNORECASE | re.DOTALL)
_REACHED = re.compile(r"REACHED:\s*YES", re.IGNORECASE)
_JUMP = re.compile(r"JUMP:\s*YES", re.IGNORECASE)
_GRAB = re.compile(r"GRAB:\s*YES", re.IGNORECASE)
_STEP = re.compile(r"STEP:\s*(\d+)", re.IGNORECASE)


def go_stick(direction: str) -> int:
    """Screen-relative direction -> full-magnitude stick category (the
    auto camera sits behind Mario: screen-forward is stick N)."""

    return 1 + GO_DIRS[direction] * 3 + 2


def drive_view(frame: np.ndarray, strip: list) -> np.ndarray:
    """NOW on top, the last ~8 s as three small PAST views below."""

    if not strip:
        return frame
    h, w = frame.shape[:2]
    canvas = np.zeros((h + 62, w, 3), dtype=np.uint8)
    canvas[:h] = frame
    x = 1
    for thumb in strip[-3:]:
        t = np.asarray(Image.fromarray(thumb).resize((104, 60),
                                                     Image.BILINEAR))
        canvas[h + 1:h + 61, x:x + 104] = t
        x += 105
    return canvas


def parse_drive(reply: str) -> dict | None:
    """One-line drive reply -> {'go','jump','grab','target','reached'}.

    Fuzzy direction salvage ('forwards' etc.) keeps TARGET/JUMP riding
    along instead of discarding the reply.
    """

    m = _GO.search(reply or "")
    if m is None:
        return None
    go = m.group(1).lower().strip("-")
    if go != "stop" and go not in GO_DIRS:
        if go.rstrip("s") in GO_DIRS:            # 'forwards' etc.
            go = go.rstrip("s")
        elif go[:4] == "stop":
            go = "stop"
        else:
            cands = [k for k in GO_DIRS if k.startswith(go[:4])]
            if len(cands) != 1:
                return None
            go = cands[0]
    tm = _TGT.search(reply)
    sm = _STEP.search(reply)
    return {
        "go": go,
        "jump": bool(_JUMP.search(reply)),
        "grab": bool(_GRAB.search(reply)),
        "target": (tm.group(1).strip().strip(".")[:60] if tm else ""),
        "reached": bool(_REACHED.search(reply)),
        "step": int(sm.group(1)) if sm else 0,
    }


class _EnvDrive:
    """One driven env's shared state (lock-guarded)."""

    __slots__ = ("lock", "epoch", "frame", "frame_at", "strip", "strip_at",
                 "note", "stick", "stick_at", "jump_left", "grab_left",
                 "follow_left", "target", "in_flight", "moved_acc",
                 "moved_n", "last_gray", "prev_go", "block_go", "block_n",
                 "commands", "arrivals", "arrival_names", "name_counts",
                 "mirrored", "step_max")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.epoch = 0
        self.frame = None
        self.frame_at = 0.0
        self.strip: deque = deque(maxlen=3)
        self.strip_at = 0.0
        self.note = ""
        self.stick: int | None = None
        self.stick_at = 0.0
        self.jump_left = 0
        self.grab_left = 0
        self.follow_left = 0
        self.target = ""
        self.in_flight = False
        self.moved_acc = 0.0
        self.moved_n = 0
        self.last_gray = None
        self.prev_go: str | None = None
        self.block_go: str | None = None
        self.block_n = 0
        self.commands = 0
        self.arrivals = 0
        self.arrival_names: deque = deque()   # (name,) consumable by trainer
        self.name_counts: dict = {}           # target name -> arrivals
        self.mirrored: set = set()            # names already mirrored
        self.step_max = 0                     # driver's own STEP claims


class Teacher:
    """Gemma's hands on the wheel, one conversation per driven env."""

    def __init__(self, cfg, n_envs: int, prompts_path: str, out: Path,
                 log=print, session_factory=None, planner=None,
                 plan_text: str | None = None) -> None:
        self.cfg = cfg
        self.n_envs = int(n_envs)
        self.log = log
        self.ttl = float(getattr(cfg, "teacher_ttl_s", 5.0))
        prompts = json.loads(Path(prompts_path).read_text(encoding="utf-8"))
        self._plan_request = prompts["plan_request"]
        self._drive_template = prompts["drive"]
        self.lessons: list[str] = []
        self.calls = 0
        self.parse_fails = 0
        self.errors = 0
        self._envs = [_EnvDrive() for _ in range(self.n_envs)]
        self._stop = threading.Event()

        if session_factory is None or planner is None:
            from vlm import ChatSession, LlamaVLM
            base = cfg.vlm_url
            vlm = LlamaVLM(base_url=base, thinking=False, timeout=45.0)
            if planner is None:
                planner = lambda: (vlm.generate(           # noqa: E731
                    [], self._plan_request, 400) or "")
            if session_factory is None:
                def session_factory(slot, preamble):
                    return ChatSession(base, slot_id=slot, preamble=preamble,
                                       budget_tokens=6500, timeout=25.0)

        # Reuse a prior run's plan verbatim when one exists: mission
        # grounding transfers exactly only when the step text is
        # identical, so a resume must not gamble bound milestones on a
        # fresh temperature-1 sample. Otherwise ask the driver for a
        # route — behind a retry, because one failed HTTP call at launch
        # must never kill a fleet that took minutes to boot. An
        # unplanned teacher still drives from the screen.
        if plan_text is not None and plan_text.strip():
            plan = plan_text.strip()
            log(f"teacher: reusing the stored plan ({len(plan)} chars)")
        else:
            plan = ""
            for attempt in range(3):
                try:
                    plan = (planner() or "").strip()
                    break
                except Exception as error:
                    self.errors += 1
                    log(f"teacher: plan request failed "
                        f"({attempt + 1}/3): {error!r}")
                    time.sleep(5.0 * (attempt + 1))
            log(f"teacher: self-briefed plan ({len(plan)} chars)")
        (Path(out) / "plan.txt").write_text(plan, encoding="utf-8")
        self._plan_tokens = _mission_tokens(plan)
        drive = self._drive_template.replace("{plan}", plan)
        self.sessions = [session_factory(i, drive)
                         for i in range(self.n_envs)]
        self._threads = [threading.Thread(target=self._drive_loop,
                                          args=(i,), daemon=True)
                         for i in range(self.n_envs)]
        for thread in self._threads:
            thread.start()

    # -- trainer-facing -------------------------------------------------
    def begin_leg(self, env: int, note: str) -> None:
        """New leg: bump the epoch (stale replies must not steer), clear
        the directive, and queue the STATUS note for the next send."""

        slot = self._envs[env]
        with slot.lock:
            slot.epoch += 1
            slot.stick = None
            slot.jump_left = 0
            slot.grab_left = 0
            slot.follow_left = 0
            slot.note = note
            slot.frame = None
            slot.strip.clear()
            slot.last_gray = None
            slot.moved_acc, slot.moved_n = 0.0, 0
            # Discard late state from the previous leg before the next one can
            # steer or ground it at a new position.
            slot.arrival_names.clear()
            slot.target = ""
            slot.prev_go = None
            slot.block_go, slot.block_n = None, 0

    def note(self, env: int, text: str) -> None:
        slot = self._envs[env]
        with slot.lock:
            slot.note = (slot.note + " " + text).strip()[:300]

    def submit_frame(self, env: int, frame: np.ndarray, now: float | None
                     = None) -> None:
        """Latest native frame (copied by the caller). Maintains the PAST
        strip (2.5 s stride) and the per-command MOVED accumulator."""

        now = time.monotonic() if now is None else float(now)
        slot = self._envs[env]
        gray = np.asarray(
            Image.fromarray(frame).convert("L").resize((32, 24)),
            dtype=np.float32) / 255.0
        with slot.lock:
            slot.frame = frame
            slot.frame_at = now
            if slot.last_gray is not None:
                slot.moved_acc += float(np.abs(gray - slot.last_gray).mean())
                slot.moved_n += 1
            slot.last_gray = gray
            if now - slot.strip_at >= 2.5 or not slot.strip:
                slot.strip.append(frame)
                slot.strip_at = now

    def controls(self, env: int, now: float | None = None) -> dict:
        """One decision's override: {'stick': cat|None, 'A': 0/1|None,
        'B': 0/1|None}.

        While a directive is fresh, the teacher controls stick, jump, and grab
        together so the recorded demonstration matches its decision. After a
        reported arrival, follow-through holds the last heading for about 2.5
        seconds; a newer command cancels it.
        """

        now = time.monotonic() if now is None else float(now)
        slot = self._envs[env]
        out: dict = {"stick": None, "A": None, "B": None}
        with slot.lock:
            fresh = (slot.stick is not None
                     and now - slot.stick_at <= self.ttl)
            following = slot.follow_left > 0
            if not (fresh or following):
                # A jump or grab chain must not outlive its directive.
                slot.jump_left = 0
                slot.grab_left = 0
                return out
            if following:
                slot.follow_left -= 1
            out["stick"] = slot.stick
            out["A"] = 0
            out["B"] = 0
            if slot.jump_left > 0:
                out["A"] = slot.jump_left % 2
                slot.jump_left -= 1
            if slot.grab_left > 0:
                out["B"] = 1
                slot.grab_left -= 1
        return out

    def scene_entered(self, env: int) -> None:
        """A crossing happened: the env's recent targets DID lead
        somewhere, so their no-entry tallies start over."""

        slot = self._envs[env]
        with slot.lock:
            slot.name_counts.clear()

    def consume_arrival(self, env: int) -> str | None:
        """The oldest unconsumed named arrival, or None. The trainer
        grounds each one into the place graph and the goal bank."""

        slot = self._envs[env]
        with slot.lock:
            return (slot.arrival_names.popleft()
                    if slot.arrival_names else None)

    def current_target(self, env: int) -> str:
        slot = self._envs[env]
        with slot.lock:
            return slot.target

    def step_report(self, env: int) -> int:
        """The driver's highest STEP claim so far (advisory)."""

        slot = self._envs[env]
        with slot.lock:
            return slot.step_max

    def lesson(self, env: int, text: str) -> None:
        """Record a lesson that survives session resets."""

        slot = self._envs[env]
        with slot.lock:
            target = slot.target
        self.lessons.append(f"{text} (target was '{target}')"
                            if target else text)
        del self.lessons[:-40]

    def report(self) -> dict:
        return {"calls": self.calls, "parse_fails": self.parse_fails,
                "errors": self.errors,
                "commands": sum(e.commands for e in self._envs),
                "arrivals": sum(e.arrivals for e in self._envs),
                "lessons": len(self.lessons)}

    def stop(self) -> None:
        self._stop.set()

    # -- drive loop (one thread per environment) ------------------------
    def _drive_loop(self, env: int) -> None:
        while not self._stop.is_set():
            try:
                if not self._drive_once(env):
                    time.sleep(0.1)
            except Exception as error:
                self.errors += 1
                self.log(f"teacher env {env} ERROR: {error!r}")
                time.sleep(2.0)

    def _drive_once(self, env: int) -> bool:
        slot = self._envs[env]
        with slot.lock:
            if slot.frame is None or slot.in_flight:
                return False
            frame = slot.frame
            frame_at = slot.frame_at
            strip = list(slot.strip)
            epoch = slot.epoch
            note = slot.note
            slot.note = ""
            moved_acc, moved_n = slot.moved_acc, slot.moved_n
            slot.moved_acc, slot.moved_n = 0.0, 0
            prev_go = slot.prev_go
            slot.in_flight = True
        try:
            status = note or "continuing"
            rate = moved_acc / moved_n if moved_n >= 4 else None
            if rate is not None:
                word = ("none" if rate < 0.010 else
                        "barely" if rate < 0.028 else
                        "some" if rate < 0.075 else "a lot")
                status += f" [MOVED: {word} since your last command]"
            # BLOCKED escalation (2 strikes in one direction = a wall)
            if rate is not None and prev_go:
                if rate < 0.028 and slot.block_go == prev_go:
                    slot.block_n += 1
                elif rate < 0.028:
                    slot.block_go, slot.block_n = prev_go, 1
                else:
                    slot.block_go, slot.block_n = None, 0
                if slot.block_n >= 2:
                    status = (f"BLOCKED: your last {slot.block_n} "
                              f"'{prev_go}' commands moved Mario almost "
                              "nowhere. If you are pushing into a door, "
                              "doorway, or course entrance, KEEP pushing "
                              "INTO it -- entrances open from sustained "
                              "contact and the screen will change. "
                              "Otherwise that way is a wall or an "
                              "unclimbable slope from HERE: do NOT repeat "
                              "it, pick a DIFFERENT direction and look "
                              "for a path, ramp, or ledge AROUND the "
                              "obstacle. ") + status
            sess = self.sessions[env]
            if not sess.messages or sess.over_budget():
                sess.reset("; ".join(self.lessons[-10:]))
            try:
                reply = sess.send(drive_view(frame, strip),
                                  f"STATUS: {status}", 48) or ""
            except Exception:
                # A transport error must not eat the queued note: 'Mario
                # DIED.' / STUCK must reach the driver on the next send.
                with slot.lock:
                    slot.note = (note + " " + slot.note).strip()[:300]
                raise
            self.calls += 1
            command = parse_drive(reply)
            if command is None:
                self.parse_fails += 1
                if note:
                    # the note must reach the driver: re-queue it for
                    # the next send instead of losing 'Mario DIED.'
                    with slot.lock:
                        slot.note = (note + " " + slot.note).strip()[:300]
                return True
            stick = 0 if command["go"] == "stop" else go_stick(command["go"])
            with slot.lock:
                if slot.epoch != epoch:
                    return True          # the leg died mid-call
                previous_stick = slot.stick
                slot.stick = stick
                # Freshness runs from the FRAME the command describes,
                # not the reply's arrival: a direction inferred from an
                # old camera pose must not steer a full TTL later.
                slot.stick_at = frame_at
                slot.prev_go = command["go"]
                slot.follow_left = 0     # a newer command owns the wheel
                if command["jump"]:
                    slot.jump_left = 5   # three spaced jumps
                if command["grab"]:
                    slot.grab_left = 3
                slot.target = command["target"] or slot.target
                slot.commands += 1
                if command["step"] > slot.step_max:
                    slot.step_max = command["step"]
                if command["reached"]:
                    slot.arrivals += 1
                    name = (slot.target or "").strip().lower()
                    if name:
                        # Send confirmed place names to the trainer for
                        # persistent graph and goal-bank grounding.
                        slot.arrival_names.append(name)
                        count = slot.name_counts.get(name, 0) + 1
                        slot.name_counts[name] = count
                        # Repeated arrivals without an entry trigger a
                        # recurring route correction for that name: a
                        # once-ever nudge was observed to fade from a
                        # session hours deep in a dead end. Crossings
                        # clear the tallies, so a working target is
                        # never nagged.
                        if count >= 3 and count % 3 == 0:
                            slot.mirrored.add(name)
                            slot.note = (
                                f"You reported REACHED on '{name}' "
                                f"{count} times but never entered "
                                "anywhere new. If it leads somewhere, "
                                "walk INTO it and KEEP PUSHING forward "
                                "several seconds; if it does not, stop "
                                "targeting it and pick a different "
                                "route. " + slot.note)[:300]
                        # An OFF-PLAN target reached over and over that
                        # never leads anywhere is scenery or locked. Make
                        # that a LESSON so the verdict survives session
                        # resets — the observed alternative was an hour
                        # lost to one attractive dead end. Names the plan
                        # itself speaks of stay fair game: a hard portal
                        # takes many arrivals before an entry succeeds.
                        if count == 6 and not (
                                _mission_tokens(name) & self._plan_tokens):
                            self.lessons.append(
                                f"'{name}' was reached {count} times and "
                                "never led anywhere: it is scenery or "
                                "locked, NEVER target it again")
                            del self.lessons[:-40]
                    # Keep the arrival heading briefly to cross the boundary.
                    # Back-date freshness so only `follow_left` controls the
                    # duration and the next command can take over.
                    if previous_stick:
                        slot.stick = previous_stick
                        slot.stick_at = time.monotonic() - self.ttl - 1.0
                        slot.follow_left = 25
            return True
        finally:
            with slot.lock:
                slot.in_flight = False


__all__ = ["GO_DIRS", "Teacher", "drive_view", "go_stick", "parse_drive"]
