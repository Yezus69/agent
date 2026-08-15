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
    "should walk toward NEXT to make progress -- a landmark, door, "
    "opening, object, ramp or path. It must not be something already "
    "reached. Reply with the short name only. If nothing new is "
    "visible, reply NONE."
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
    __slots__ = ("name", "box", "born", "arrived", "misses")

    def __init__(self, name: str, box) -> None:
        self.name = name
        self.box = box                # (x0, y0, x1, y1) fractions, or None
        self.born = time.time()
        self.arrived = False
        self.misses = 0


class Slot:
    """Shared state between the loop and the intent thread, per env."""

    __slots__ = ("frame", "stamp", "intent", "want_bind", "history", "lock")

    def __init__(self) -> None:
        self.frame = None             # latest native frame (np.ndarray)
        self.stamp = 0.0
        self.intent: Intent | None = None
        self.want_bind = True
        self.history: list[str] = []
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
        self.stop_flag = False

    def run(self) -> None:
        i = -1
        while not self.stop_flag:
            i = (i + 1) % len(self.slots)
            slot = self.slots[i]
            with slot.lock:
                frame = None if slot.frame is None else slot.frame.copy()
                want = slot.want_bind
                history = list(slot.history[-3:])
                live = slot.intent
            if frame is None:
                time.sleep(0.02)
                continue
            # FAST PATH: a live pursuit needs a fresh box, not a new
            # name -- one call, so the potential stays near-dense
            if live is not None and not live.arrived and not want:
                try:
                    box = parse_box(self.vlm._generate(
                        [frame], BOX_TEMPLATE.format(statement=live.name),
                        24, salt=f"r-{i}-{time.time_ns()}"))
                    self.calls += 1
                    with slot.lock:
                        if slot.intent is live:
                            if box is not None and \
                                    (box[2]-box[0]) * (box[3]-box[1]) <= 0.85:
                                live.box = box
                                live.misses = 0
                            else:
                                live.misses += 1
                                if live.misses >= 3:
                                    slot.intent = None
                                    slot.want_bind = True
                                    self.events.write(json.dumps(
                                        {"t": time.time(), "env": i,
                                         "event": "lost",
                                         "name": live.name}) + "\n")
                                    self.events.flush()
                except Exception as error:
                    self.log(f"system2: {error}")
                    time.sleep(1.0)
                continue
            if not want:
                time.sleep(0.02)
                continue
            try:
                salt = f"{i}-{time.time_ns()}"
                hist = ", ".join(history) if history else "nothing yet"
                reply = self.vlm._generate(
                    [frame], NAME_NEXT.format(history=hist), 24,
                    salt=f"n-{salt}")
                self.calls += 1
                name = re.sub(r"^[\s\d\.\-\*\)]+", "",
                              (reply or "").strip().splitlines()[0]
                              if (reply or "").strip() else "").strip()
                if not name or name.upper().startswith("NONE") \
                        or len(name) > 60 or name in history:
                    with slot.lock:
                        slot.want_bind = True
                    continue
                boxes = [parse_box(self.vlm._generate(
                    [frame], BOX_TEMPLATE.format(statement=name), 24,
                    salt=f"b-{salt}-{v}")) for v in range(2)]
                self.calls += 2
                box = consensus_box(boxes)
                if box is None or (box[2]-box[0]) * (box[3]-box[1]) > 0.85:
                    continue          # unlocalised or whole-frame: retry
                with slot.lock:
                    slot.intent = Intent(name, box)
                    slot.want_bind = False
                self.events.write(json.dumps(
                    {"t": time.time(), "env": i, "event": "bind",
                     "name": name, "box": [round(v, 3) for v in box]}) + "\n")
                self.events.flush()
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
    leg_len = int(arg("--leg", 300))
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
    optim = torch.optim.Adam(net.parameters(), lr=1e-4)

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
    babbles = [Babble(HEADS, NEUTRAL_IDX, {"Start"},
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
    eps_babble = [False] * n_envs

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
        eps_babble[i] = rng.random() < 0.1
        if eps_babble[i]:
            babbles[i].start_burst(15)
        with slots[i].lock:
            slots[i].intent = None
            slots[i].want_bind = True
            slots[i].history = []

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
                    mask = box_mask(intent.box if intent else None)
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
                    actions[i] = action_from_indices(row)
                    acts_taken[i] = (act_input[bi],
                                     [row[h] for h in HEAD_ORDER],
                                     float(value[bi]))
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
                with slots[i].lock:
                    slots[i].frame = result.pixels
                    slots[i].stamp = time.time()
                    intent = slots[i].intent
                leg_t[i] += 1
                # reward: the named thing grows and centers
                reward = 0.0
                done = False
                if intent is not None and intent.box is not None:
                    p = phi(intent.box)
                    if phi_prev[i] > 0.0:
                        reward = float(np.clip(p - phi_prev[i], -0.5, 0.5))
                    phi_prev[i] = p
                    area = (intent.box[2] - intent.box[0]) \
                        * (intent.box[3] - intent.box[1])
                    if area >= arrive_area and not intent.arrived:
                        intent.arrived = True
                        arrivals += 1
                        reward += 2.0
                        events.write(json.dumps(
                            {"t": time.time(), "env": i, "event": "arrival",
                             "name": intent.name}) + "\n")
                        events.flush()
                        with slots[i].lock:
                            slots[i].history.append(intent.name)
                            slots[i].intent = None
                            slots[i].want_bind = True
                        phi_prev[i] = 0.0
                if not states[i].alive:
                    reward -= 0.5
                    deaths += 1
                    done = True
                elif leg_t[i] >= leg_len:
                    done = True
                if i in acts_taken:
                    o4, act_row, value = acts_taken[i]
                    seq[i].append((o4, act_row, reward))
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
                            boot = float(bv[0])
                        G = boot
                        for (o4s, acts_s, r_s) in reversed(seq[i]):
                            G = r_s + GAMMA * G
                            train_batch.append((o4s, acts_s, G))
                        seq[i] = []
                if film and i == 0 and phase[i] == "PLAY":
                    image = Image.fromarray(result.pixels).convert("RGB")
                    if intent is not None and intent.box is not None:
                        draw = ImageDraw.Draw(image)
                        w, h = image.size
                        b = intent.box
                        draw.rectangle([b[0]*w, b[1]*h, b[2]*w, b[3]*h],
                                       outline="#ff3333", width=3)
                        draw.text((6, 6), intent.name[:40], fill="#ffff33")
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
                adv = (rets - values).detach()
                pg = 0.0
                ent = 0.0
                for hi, name in enumerate(HEAD_ORDER):
                    if name == "Start":
                        continue
                    dist = torch.distributions.Categorical(
                        logits=logits[name])
                    pg = pg - (dist.log_prob(acts[:, hi]) * adv).mean()
                    ent = ent + dist.entropy().mean()
                vloss = F.mse_loss(values, rets)
                loss = pg + 0.5 * vloss - 0.02 * ent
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
