"""THE AGENT: System 2 and System 1 live, in one loop, one pressure.

Gemma watches every environment continuously and issues INTENT: the
thing to walk toward next (named, with memory of what was just
reached, so intents chain) and its box. The policy pursues the current
intent at decision rate -- pixels plus the box as a geometry channel --
and is trained LIVE by advantage actor-critic on one dense pressure:

    THE NAMED THING GROWS AND CENTERS.

The potential telescopes (aiming back and forth pays zero; approach
pays monotonically), arrival pays a bonus and returns control to
System 2 for the next intent, and reward exists only while a referent
is live. The laws this build carries from the record: an entropy floor
from the first gradient step (self-imitation collapse, measured
2026-08-15); arrival must re-bind to something NEW (the arrival farm,
2026-08-12); boxes are trusted close-range only, and the pursuit loop
IS the close-range regime (prominence law, 2026-08-11).

Everything game-specific is in the prompts. Starts come from the
exploration archive. The film is the loop itself: every frame stamped
with the current intent.

Usage:
  python scripts/core/ge/agent.py --run runs/ge/main --out runs/ge/agent1 \
      [--envs 4] [--minutes 10] [--film] [--init runs/ge/main/bc/bc-t4.pt]
Stop: <out>/STOP.
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "core"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

from rl.adapter import GameState, load_adapter
from rl.config import Config
from rl.goalsetter import BOX_TEMPLATE, consensus_box, parse_box
from rl.ring2 import Ring2Sample
from sm64rl.env.env_pool import ControllerState
from sm64rl.env.eval_process_factory import (
    EvalSavestateEnvironmentPool, EvalSavestateSm64ProcessFactory)
from sm64rl.env.process_factory import BootLineageLedger
from sm64rl.env.telemetry import parse_telem_v1

from ge.archive import Archive
from ge.babble import Babble
from ge.bc import HEAD_SIZES, PolicyNet
from ge.explore import (HEADS, NEUTRAL, NEUTRAL_IDX, Tap,
                        action_from_indices, obs_small)

HEAD_ORDER = ["stick", "A", "B", "Z", "Start", "C"]

NAME_NEXT = (
    "This is a screenshot from a video game. The player recently "
    "reached: {history}. Name ONE distinct visible thing the player "
    "should walk toward NEXT to make progress. STRONGLY prefer things "
    "that lead somewhere -- doors, doorways, openings, stairs, ramps, "
    "bridges, gates -- over scenery like trees, paths or hills. Never "
    "choose water. It must not be something already reached. Reply "
    "with the short name only. If nothing new is visible, reply NONE."
)

COACH = (
    "These {k} frames from a video game span the last several seconds, "
    "oldest first. The player's current objective: {objective}. Already "
    "reached: {history}. Judge the player's recent movement. If it is "
    "making progress toward the objective, reply exactly OK. If it is "
    "stuck, circling, swimming aimlessly, or the objective is a bad "
    "one, reply on one line: DIRECTIVE: <one short instruction> "
    "TARGET: <one thing visible in the newest frame to walk toward>."
)


def log(message: str) -> None:
    print(f"[agent {time.strftime('%H:%M:%S')}] {message}", flush=True)


class Net(nn.Module):
    """BC trunk, 4-channel input (pixels + intent-box mask), plus value."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(128, 192, 4, 2, 1), nn.SiLU(),
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(192 * 36, 512),
                                nn.SiLU())
        self.heads = nn.ModuleDict({
            name: nn.Linear(512, size) for name, size in HEAD_SIZES.items()})
        self.value = nn.Linear(512, 1)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x / 127.5 - 1.0))

    def forward(self, x: torch.Tensor):
        z = self.features(x)
        return ({n: h(z) for n, h in self.heads.items()},
                self.value(z).squeeze(-1))

    def init_from_bc(self, bc_path: str, device) -> None:
        donor = PolicyNet()
        donor.load_state_dict(torch.load(
            bc_path, map_location=device, weights_only=False)["model"])
        with torch.no_grad():
            self.conv[0].weight[:, :3] = donor.conv[0].weight
            self.conv[0].weight[:, 3:].zero_()
            self.conv[0].bias.copy_(donor.conv[0].bias)
            for i in (2, 4, 6):
                self.conv[i].load_state_dict(donor.conv[i].state_dict())
            self.fc[1].load_state_dict(donor.fc[1].state_dict())
            for name in self.heads:
                self.heads[name].load_state_dict(
                    donor.heads[name].state_dict())


class Intent:
    __slots__ = ("name", "box", "born", "boxed_at", "arrived", "misses",
                 "next_try")

    def __init__(self, name: str, box) -> None:
        self.name = name
        self.box = box                # (x0, y0, x1, y1) fractions, or None
        self.born = time.time()
        self.boxed_at = time.time()
        self.arrived = False
        self.misses = 0
        self.next_try = 0.0           # miss backoff: failures buy patience

    def fresh(self, horizon: float = 2.0) -> bool:
        return (self.box is not None
                and time.time() - self.boxed_at <= horizon)


class Slot:
    """Shared state between the loop and the intent thread, per env."""

    __slots__ = ("frame", "stamp", "intent", "want_bind", "history",
                 "strip", "pending_name", "last_coach", "coach_text",
                 "coach_until", "arrival_credit", "lock")

    def __init__(self) -> None:
        self.frame = None             # latest native frame (np.ndarray)
        self.stamp = 0.0
        self.intent: Intent | None = None
        self.want_bind = True
        self.history: list[str] = []
        self.strip: list = []         # small recent frames for the coach
        self.pending_name: str | None = None   # coach-ordered target
        self.last_coach = 0.0
        self.coach_text = ""
        self.coach_until = 0.0
        self.arrival_credit: str | None = None  # set by System 2 at box time
        self.lock = threading.Lock()


class System2(threading.Thread):
    """Gemma, live: round-robin over envs, naming and boxing intent."""

    def __init__(self, slots: list[Slot], events, log=log) -> None:
        super().__init__(daemon=True)
        from vlm import LlamaVLM
        self.vlm = LlamaVLM(thinking=False)
        self.slots = slots
        self.events = events          # append-only jsonl writer
        self.log = log
        self.calls = 0
        self.rebox_hits = 0
        self.rebox_tries = 0
        self._rr = 0                  # rotating scan origin: a fixed
        self.stop_flag = False        # order starves the tail envs

    COACH_EVERY = 25.0

    def _event(self, **row) -> None:
        self.events.write(json.dumps({"t": time.time(), **row}) + "\n")
        self.events.flush()

    ARRIVE_AREA = 0.10

    def _box_once(self, frame, name: str, salt: str):
        """One draw: measured 8/8 repeatable when the referent is
        visible, and a NONE is truthful (the referent is gone), so
        retries only double the cost of the truth."""

        box = parse_box(self.vlm._generate(
            [frame], BOX_TEMPLATE.format(statement=name), 24, salt=salt))
        self.calls += 1
        if box is not None and (box[2]-box[0]) * (box[3]-box[1]) <= 0.92:
            return box
        return None

    def _maybe_arrive(self, slot, i: int, name: str, box) -> bool:
        """Arrival is judged HERE, where the box is definitionally
        fresh -- the main loop's sparse fresh moments were missing it."""

        area = (box[2] - box[0]) * (box[3] - box[1])
        if area < self.ARRIVE_AREA:
            return False
        with slot.lock:
            slot.history.append(name)
            slot.intent = None
            slot.want_bind = True
            slot.pending_name = None
            slot.arrival_credit = name
        self._event(env=i, event="arrival", name=name)
        return True

    def run(self) -> None:
        while not self.stop_flag:
            # ONE task per cycle. FRESH BOXES ARE THE BLOODSTREAM: a
            # starving pursuit outranks everything (the first smoke let
            # the coach starve freshness to 4.5%). Then binds, then a
            # coach check, then mild re-box housekeeping.
            now = time.time()
            task = None
            stalest, age = None, 0.35
            for i, s in enumerate(self.slots):
                with s.lock:
                    if (s.frame is not None and s.intent is not None
                            and not s.intent.arrived
                            and now >= s.intent.next_try):
                        a = now - s.intent.boxed_at
                        if a > age:
                            stalest, age = i, a
            if stalest is not None and age > 1.2:
                task = ("rebox", stalest)
            self._rr = (self._rr + 1) % len(self.slots)
            order = [(self._rr + k) % len(self.slots)
                     for k in range(len(self.slots))]
            if task is None:
                for i in order:
                    s = self.slots[i]
                    with s.lock:
                        if s.frame is not None and (s.want_bind
                                                    or s.pending_name):
                            task = ("bind", i)
                            break
            if task is None:
                for i in order:
                    s = self.slots[i]
                    with s.lock:
                        if (s.frame is not None and len(s.strip) >= 3
                                and now - s.last_coach > self.COACH_EVERY):
                            task = ("coach", i)
                            s.last_coach = now
                            break
            if task is None and stalest is not None:
                task = ("rebox", stalest)
            if task is None:
                time.sleep(0.03)
                continue
            kind, i = task
            slot = self.slots[i]
            with slot.lock:
                frame = None if slot.frame is None else slot.frame.copy()
                strip = list(slot.strip)
                history = list(slot.history[-3:])
                live = slot.intent
                pending = slot.pending_name
            if frame is None:
                continue
            try:
                salt = f"{i}-{time.time_ns()}"
                if kind == "coach":
                    objective = live.name if live else "none yet"
                    hist = ", ".join(history) if history else "nothing yet"
                    reply = (self.vlm._generate(
                        strip + [frame],
                        COACH.format(k=len(strip) + 1, objective=objective,
                                     history=hist),
                        48, salt=f"c-{salt}") or "").strip()
                    self.calls += 1
                    if reply.upper().startswith("OK"):
                        continue
                    m = re.search(r"TARGET:\s*(.+)", reply)
                    directive = re.search(r"DIRECTIVE:\s*([^\n]+?)"
                                          r"(?:TARGET:|$)", reply)
                    if m:
                        target = m.group(1).strip().strip(".")[:60]
                        text = (directive.group(1).strip()
                                if directive else "")[:80]
                        with slot.lock:
                            slot.pending_name = target
                            slot.coach_text = text or f"go to {target}"
                            slot.coach_until = time.time() + 4.0
                        self._event(env=i, event="coach", directive=text,
                                    target=target)
                elif kind == "bind":
                    if pending:
                        name = pending
                    else:
                        hist = (", ".join(history) if history
                                else "nothing yet")
                        reply = self.vlm._generate(
                            [frame], NAME_NEXT.format(history=hist), 24,
                            salt=f"n-{salt}")
                        self.calls += 1
                        name = re.sub(
                            r"^[\s\d\.\-\*\)]+", "",
                            (reply or "").strip().splitlines()[0]
                            if (reply or "").strip() else "").strip()
                        if not name or name.upper().startswith("NONE") \
                                or len(name) > 60 or name in history:
                            continue
                    box = self._box_once(frame, name, f"b-{salt}")
                    if box is None:
                        with slot.lock:
                            if slot.pending_name == name:
                                slot.pending_name = None
                        continue
                    if self._maybe_arrive(slot, i, name, box):
                        continue      # already there: next intent
                    with slot.lock:
                        slot.intent = Intent(name, box)
                        slot.want_bind = False
                        slot.pending_name = None
                    self._event(env=i, event="bind", name=name,
                                box=[round(v, 3) for v in box])
                elif kind == "rebox" and live is not None:
                    box = self._box_once(frame, live.name, f"r-{salt}")
                    self.rebox_tries += 1
                    if box is not None:
                        self.rebox_hits += 1
                    if box is not None and not live.arrived \
                            and self._maybe_arrive(slot, i, live.name, box):
                        continue
                    with slot.lock:
                        if slot.intent is live:
                            if box is not None:
                                live.box = box
                                live.boxed_at = time.time()
                                live.misses = 0
                            else:
                                live.misses += 1
                                live.next_try = (time.time()
                                                 + 1.0 * live.misses)
                                if live.misses >= 2:
                                    slot.intent = None
                                    slot.want_bind = True
                                    self._event(env=i, event="lost",
                                                name=live.name)
            except Exception as error:
                self.log(f"system2: {error}")
                time.sleep(1.0)


def phi(box) -> float:
    """The potential: bigger and more central is better. Telescoped by
    the caller, so only CHANGE is ever paid."""

    if box is None:
        return 0.0
    area = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    center = max(0.0, 1.0 - 2.0 * float(np.hypot(cx - 0.5, cy - 0.5)))
    return 4.0 * float(np.sqrt(min(area, 0.25))) + center


def servo_stick(box) -> int:
    """The stick category that aims at the box's azimuth: octant from
    horizontal offset, full deflection. Pure controller geometry -- the
    same visible-referent servo that is this repo's only live-passed
    steering channel -- used as an act-time prior that seeds pursuit
    competence; the learner's own samples interleave and refine it."""

    cx = 0.5 * (box[0] + box[2])
    off = cx - 0.5
    if off < -0.35:
        d = 6            # W
    elif off < -0.12:
        d = 5            # NW
    elif off <= 0.12:
        d = 4            # N: straight ahead
    elif off <= 0.35:
        d = 3            # NE
    else:
        d = 2            # E
    # direction order in the spec: E NE N NW W SW S SE -> indices 0..7
    spec_index = {2: 0, 3: 1, 4: 2, 5: 3, 6: 4}[d]
    return 1 + spec_index * 3 + 2    # max magnitude


def box_mask(box, size: int = 96) -> np.ndarray:
    mask = np.zeros((size, size, 1), dtype=np.uint8)
    if box is not None:
        x0, y0, x1, y1 = (int(max(0, min(size - 1, v * size))) for v in box)
        mask[y0:y1 + 1, x0:x1 + 1] = 255
    return mask


def main(argv: list[str]) -> int:
    def arg(name: str, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    run = Path(arg("--run"))
    out = Path(arg("--out"))
    n_envs = int(arg("--envs", 4))
    minutes = float(arg("--minutes", 10))
    leg_len = int(arg("--leg", 600))
    init = arg("--init")
    seed = int(arg("--seed", 3))
    film = "--film" in argv
    arrive_area = float(arg("--arrive-area", 0.10))
    out.mkdir(parents=True, exist_ok=True)
    stop_file = out / "STOP"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)

    archive = Archive.load(run / "archive", require_cells=False)
    anchors = [a for a in archive.anchors if len(a.pos_eval) == 3]
    log(f"{len(anchors)} start anchors")

    net = Net().to(device)
    if init:
        net.init_from_bc(init, device)
        log(f"trunk initialised from {init}")
    optim = torch.optim.Adam(net.parameters(), lr=5e-5)
    # the KL anchor: a frozen copy of the initialisation. An entropy
    # bonus stops binding once softmax saturates (its gradient vanishes
    # exactly when it is needed); KL to a living reference never does.
    ref = Net().to(device)
    ref.load_state_dict(net.state_dict())
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    config = Config()
    adapter = load_adapter(config.game)
    root = out / "env" / time.strftime("%Y%m%d-%H%M%S")
    root.mkdir(parents=True, exist_ok=True)
    factory = EvalSavestateSm64ProcessFactory(
        REPO, connect_timeout_seconds=float(config.connect_timeout_s))
    ledger = BootLineageLedger(root / "boot-lineages.jsonl")
    tap = Tap()
    pool = EvalSavestateEnvironmentPool.for_size(
        root / "instances", size=n_envs, process_factory=factory,
        lineage_factory=ledger.mint,
        receive_timeout_seconds=float(config.transport_watchdog_s),
        sealed_telemetry_callback=tap)
    scripts = [adapter.new_reset_script(config) for _ in range(n_envs)]
    for i, s in enumerate(scripts):
        s.seed = seed * 131 + i
        s.reset()
    # the pursuit policy does not steer the camera: a spinning view
    # takes the referent out of frame within a second and every re-box
    # fails (measured: 48 of 59 pursuits LOST). The auto-camera keeps a
    # stable chase view; C is pinned like Start, geometry untouched.
    babbles = [Babble(HEADS, NEUTRAL_IDX, {"Start", "C"},
                      np.random.default_rng(seed * 733 + i), hold_max=20)
               for i in range(n_envs)]

    events = open(out / "intents.jsonl", "a", encoding="utf-8")
    metrics = open(out / "metrics.jsonl", "a", encoding="ascii")
    slots = [Slot() for _ in range(n_envs)]
    system2 = System2(slots, events)

    phase = ["RESET"] * n_envs
    states = [GameState.invalid(n_counters=1, n_channels=3)
              for _ in range(n_envs)]
    settle = [False] * n_envs
    obs = [None] * n_envs
    leg_t = [0] * n_envs
    phi_prev = [0.0] * n_envs
    phi_time = [0.0] * n_envs         # when phi_prev was last FRESH
    leg_started = [0.0] * n_envs
    eps_babble = [False] * n_envs
    fresh_hits = [0, 0]               # (fresh decisions, play decisions)
    fresh_env = [[0, 0] for _ in range(n_envs)]

    # A2C storage: per-env ordered sequences, flushed as n-step returns
    N_STEP = 16
    GAMMA = 0.95
    seq: list[list] = [[] for _ in range(n_envs)]   # (obs4, act, r)
    train_batch: list[tuple] = []                    # (obs4, act, G)
    arrivals = 0
    binds_seen = 0
    legs = 0
    deaths = 0
    reward_window: list[float] = []
    updates = 0
    losses = []
    ent_window: list[float] = []

    film_dir = out / "film"
    if film:
        film_dir.mkdir(exist_ok=True)
    film_n = [0]

    def restart_leg(i: int) -> None:
        nonlocal legs
        legs += 1
        a = anchors[int(rng.integers(len(anchors)))]
        pool.restore_slot(i, archive.payload(a))
        phase[i] = "PLAY"
        settle[i] = True
        leg_t[i] = 0
        phi_prev[i] = 0.0
        phi_time[i] = 0.0
        leg_started[i] = time.time()
        eps_babble[i] = rng.random() < 0.1
        if eps_babble[i]:
            babbles[i].start_burst(15)
        with slots[i].lock:
            slots[i].intent = None
            slots[i].want_bind = True
            slots[i].history = []
            slots[i].strip = []
            slots[i].pending_name = None

    log(f"fleet up: {n_envs} envs; System 2 armed")
    pool.start()
    system2.start()
    started = time.time()
    last_report = time.time()
    try:
        while time.time() - started < minutes * 60:
            if stop_file.exists():
                log("stop file")
                break
            # -- act ----------------------------------------------------
            act_input = []
            act_index = []
            actions: list = [None] * n_envs
            for i in range(n_envs):
                if phase[i] == "RESET":
                    actions[i] = scripts[i].act(states[i])
                elif settle[i] or obs[i] is None:
                    actions[i] = NEUTRAL
                elif eps_babble[i]:
                    row = babbles[i].next()
                    actions[i] = action_from_indices(row)
                else:
                    with slots[i].lock:
                        intent = slots[i].intent
                    mask = box_mask(intent.box if intent is not None
                                    and intent.fresh() else None)
                    act_input.append(np.concatenate([obs[i], mask], axis=2))
                    act_index.append(i)
            acts_taken = {}
            if act_index:
                x = torch.from_numpy(np.stack(act_input)).permute(
                    0, 3, 1, 2).float().to(device)
                with torch.no_grad():
                    logits, value = net(x)
                for bi, i in enumerate(act_index):
                    row = {}
                    for name in logits:
                        row[name] = int(torch.distributions.Categorical(
                            logits=logits[name][bi]).sample())
                    row["Start"] = 0
                    row["C"] = 0
                    own = True
                    with slots[i].lock:
                        s_int = slots[i].intent
                    if (s_int is not None and s_int.fresh()
                            and rng.random() < 0.5):
                        row["stick"] = servo_stick(s_int.box)
                        own = False   # scaffolding acted, not the policy
                    elif (s_int is None or time.time() - s_int.boxed_at
                            > 4.0) and rng.random() < 0.75:
                        # DELIBERATION AS BEHAVIOR: no live intent means
                        # stand and look while System 2 decides. Sprinting
                        # while "searching" outran every bind (measured:
                        # the world changes ~450 units per call).
                        row["stick"] = 0
                        own = False
                    actions[i] = action_from_indices(row)
                    acts_taken[i] = (act_input[bi],
                                     [row[h] for h in HEAD_ORDER],
                                     float(value[bi]), own)
            controls = [ControllerState.from_factored_action(a.as_dict())
                        for a in actions]
            results = pool.step(controls)
            telem = tap.drain()

            # -- observe, reward, store --------------------------------
            for i, result in enumerate(results):
                has_frame = (result.loss_mask == 1.0
                             and result.pixels is not None)
                parsed = telem.get(i)
                if not has_frame or parsed is None:
                    continue
                states[i] = adapter.read(Ring2Sample.from_telem_v1(parsed))
                if phase[i] == "RESET":
                    if scripts[i].done and not scripts[i].failed:
                        restart_leg(i)
                    elif scripts[i].failed:
                        scripts[i].reset()
                    continue
                if settle[i]:
                    settle[i] = False
                    obs[i] = obs_small(result.pixels)
                    with slots[i].lock:
                        slots[i].frame = result.pixels
                        slots[i].stamp = time.time()
                    continue
                obs[i] = obs_small(result.pixels)
                now_t = time.time()
                with slots[i].lock:
                    slots[i].frame = result.pixels
                    slots[i].stamp = now_t
                    intent = slots[i].intent
                    if leg_t[i] % 25 == 0:
                        small = Image.fromarray(result.pixels).resize(
                            (128, 96), Image.BILINEAR)
                        slots[i].strip.append(np.asarray(small))
                        del slots[i].strip[:-3]
                leg_t[i] += 1
                # reward: the named thing grows and centers -- but ONLY
                # on FRESH geometry. A stale box is not a location, and
                # paying on it was the film's 5-second lie.
                reward = 0.0
                done = False
                is_fresh = intent is not None and intent.fresh()
                fresh_hits[1] += 1
                fresh_env[i][1] += 1
                if is_fresh:
                    fresh_hits[0] += 1
                    fresh_env[i][0] += 1
                    p = phi(intent.box)
                    if phi_time[i] > 0.0 and now_t - phi_time[i] <= 3.0:
                        reward = float(np.clip(p - phi_prev[i], -0.5, 0.5))
                    phi_prev[i] = p
                    phi_time[i] = now_t
                with slots[i].lock:
                    credit = slots[i].arrival_credit
                    slots[i].arrival_credit = None
                if credit:
                    arrivals += 1
                    reward += 2.0
                    phi_prev[i] = 0.0
                    phi_time[i] = 0.0
                if not states[i].alive:
                    reward -= 0.5
                    deaths += 1
                    done = True
                elif leg_t[i] >= leg_len:
                    done = True
                if i in acts_taken:
                    o4, act_row, value, own = acts_taken[i]
                    seq[i].append((o4, act_row, reward, own))
                    reward_window.append(reward)
                    if done or len(seq[i]) >= N_STEP:
                        # n-step returns, bootstrapped from the value of
                        # the newest state unless the leg genuinely ended
                        boot = 0.0
                        if not done and obs[i] is not None:
                            with slots[i].lock:
                                b_int = slots[i].intent
                            b4 = np.concatenate(
                                [obs[i], box_mask(
                                    b_int.box if b_int else None)], axis=2)
                            with torch.no_grad():
                                _, bv = net(torch.from_numpy(
                                    b4[None]).permute(0, 3, 1, 2)
                                    .float().to(device))
                            # a diverging value must not feed itself
                            # through the bootstrap (measured: value
                            # ran to -22 on returns bounded by 2.6)
                            boot = float(np.clip(float(bv[0]), -5.0, 5.0))
                        G = boot
                        for (o4s, acts_s, r_s, own_s) in reversed(seq[i]):
                            G = float(np.clip(r_s + GAMMA * G, -5.0, 5.0))
                            # rewards flow through every step; the
                            # GRADIENT only touches the policy's OWN
                            # choices -- training log-probs on servo or
                            # stand-look overrides taught the net to BE
                            # the overrides, and entropy died of it
                            # three runs straight
                            if own_s:
                                train_batch.append((o4s, acts_s, G))
                        seq[i] = []
                if film and i == 0 and phase[i] == "PLAY":
                    image = Image.fromarray(result.pixels).convert("RGB")
                    draw = ImageDraw.Draw(image)
                    if intent is not None:
                        if intent.fresh():
                            w, h = image.size
                            b = intent.box
                            draw.rectangle([b[0]*w, b[1]*h, b[2]*w, b[3]*h],
                                           outline="#ff3333", width=3)
                        draw.text((6, 6), f"intent: {intent.name[:36]}",
                                  fill="#ffff33")
                    else:
                        draw.text((6, 6), "searching...", fill="#aaaaaa")
                    with slots[i].lock:
                        ctext = (slots[i].coach_text
                                 if now_t < slots[i].coach_until else "")
                    if ctext:
                        draw.text((6, 20), f"coach: {ctext[:44]}",
                                  fill="#66ccff")
                    if now_t - leg_started[i] < 1.2:
                        draw.text((120, 110), "NEW LEG", fill="#ff9933")
                    film_n[0] += 1
                    image.save(film_dir / f"f{film_n[0]:06d}.jpg",
                               quality=90)
                if done:
                    restart_leg(i)

            # -- learn: A2C on flushed n-step returns -------------------
            if len(train_batch) >= 64:
                flat, train_batch = train_batch, []
                x = torch.from_numpy(np.stack(
                    [f[0] for f in flat])).permute(0, 3, 1, 2) \
                    .float().to(device)
                acts = torch.from_numpy(np.array(
                    [f[1] for f in flat], dtype=np.int64)).to(device)
                rets = torch.tensor([f[2] for f in flat],
                                    dtype=torch.float32, device=device)
                logits, values = net(x)
                with torch.no_grad():
                    ref_logits, _ = ref(x)
                # RAW clipped advantages -- std-normalization amplified
                # zero-signal batches into pure sharpening pressure and
                # collapsed entropy twice (0.47 -> 0.09 in four minutes).
                # A silent batch must produce a silent gradient.
                adv = torch.clamp((rets - values).detach(), -3.0, 3.0)
                # CENTERED, never std-scaled: a lagging pessimistic value
                # made every silent step read better-than-expected
                # (+0.87 measured), self-reinforcing sampled habits.
                # Centering zeroes the silent majority; std-scaling is
                # the noise amplifier buried two runs ago.
                adv = adv - adv.mean()
                pg = 0.0
                ent = 0.0
                kl = 0.0
                for hi, name in enumerate(HEAD_ORDER):
                    if name == "Start":
                        continue
                    dist = torch.distributions.Categorical(
                        logits=logits[name])
                    rdist = torch.distributions.Categorical(
                        logits=ref_logits[name])
                    pg = pg - (dist.log_prob(acts[:, hi]) * adv).mean()
                    ent = ent + dist.entropy().mean()
                    # per-sample clamp: KL(ref||pi) explodes to inf the
                    # moment pi zeroes anything ref supports, and one
                    # inf batch NaN'd a run. Clamp keeps the anchor's
                    # gradient for every sane sample.
                    kl = kl + torch.distributions.kl_divergence(
                        rdist, dist).clamp(max=8.0).mean()
                vloss = F.smooth_l1_loss(values, rets)
                loss = pg + 0.25 * vloss - 0.08 * ent + 0.05 * kl
                ent_window.append(float(ent.item()) / 5.0)
                del ent_window[:-50]
                optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                optim.step()
                updates += 1
                losses.append(float(loss.item()))

            now = time.time()
            if now - last_report > 30:
                last_report = now
                rmean = (float(np.mean(reward_window[-2000:]))
                         if reward_window else 0.0)
                row = {"wall_s": round(now - started, 1), "legs": legs,
                       "arrivals": arrivals, "deaths": deaths,
                       "reward_mean": round(rmean, 4),
                       "s2_calls": system2.calls, "updates": updates,
                       "fresh_frac": (round(fresh_hits[0]
                                            / max(1, fresh_hits[1]), 3)),
                       "fresh_by_env": [round(a / max(1, b), 2)
                                        for a, b in fresh_env],
                       "rebox_rate": (round(system2.rebox_hits
                                            / max(1, system2.rebox_tries),
                                            3)),
                       "ent": (round(float(np.mean(ent_window)), 3)
                               if ent_window else None),
                       "loss": (round(float(np.mean(losses[-50:])), 3)
                                if losses else None)}
                metrics.write(json.dumps(row) + "\n")
                metrics.flush()
                log(" ".join(f"{k}={v}" for k, v in row.items()))
                torch.save({"model": net.state_dict()},
                           out / "policy-latest.pt")
    finally:
        system2.stop_flag = True
        events.close()
        metrics.close()
        try:
            pool.close()
        except Exception as error:
            log(f"pool close: {error}")
    log(f"done: legs={legs} arrivals={arrivals} s2_calls={system2.calls} "
        f"updates={updates}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
