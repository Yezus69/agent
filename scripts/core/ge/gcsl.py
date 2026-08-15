"""The learner: goal-conditioned RL by hindsight self-imitation (GCSL).

The agent the mission defines -- an active decision-maker learning from
interaction to maximize cumulative reward -- built lean on the pieces
this session validated, and nothing else:

- EPISODES start from archive anchors (restore) and are given a GOAL
  IMAGE: another anchor's frame, drawn from a distance band that widens
  as the agent's success rate rises. A curriculum of wanting.
- REWARD is the agent's own arrival test, pixels only: the same
  tolerant cell match that built the archive (pooled-gray distance
  <= tau). The environment's sparseness stops mattering because the
  agent pays itself for reaching what it can see.
- Every rollout is RELABELLED in hindsight: a failure at goal A that
  reached B is a success at reaching B. Iterated goal-conditioned
  imitation on that data is Goal-Conditioned Supervised Learning --
  reward maximization by self-imitation, no farmable shaping term
  anywhere.
- The policy consumes pixels and the goal image, nothing else.

Usage:
  python scripts/core/ge/gcsl.py --run runs/ge/main --out runs/ge/gcsl1 \
      [--envs 6] [--minutes 60] [--horizon 120] [--init <bc.pt>]
Stop: <out>/STOP. Checkpoints + success-rate curve in <out>.
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "core"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from rl.adapter import GameState, load_adapter
from rl.config import Config
from rl.ring2 import Ring2Sample
from sm64rl.env.env_pool import ControllerState
from sm64rl.env.eval_process_factory import (
    EvalSavestateEnvironmentPool, EvalSavestateSm64ProcessFactory)
from sm64rl.env.process_factory import BootLineageLedger
from sm64rl.env.telemetry import parse_telem_v1

from ge.archive import Archive
from ge.bc import HEAD_ORDER, HEAD_SIZES, PolicyNet
from ge.cells import CellParams, _pool
from ge.explore import HEADS, NEUTRAL, Tap, action_from_indices, obs_small


def log(message: str) -> None:
    print(f"[gcsl {time.strftime('%H:%M:%S')}] {message}", flush=True)


class GoalPolicyNet(nn.Module):
    """The BC trunk, re-headed for a 6-channel (obs, goal) input."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(6, 32, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(128, 192, 4, 2, 1), nn.SiLU(),
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(192 * 36, 512),
                                nn.SiLU())
        self.heads = nn.ModuleDict({
            name: nn.Linear(512, size) for name, size in HEAD_SIZES.items()})

    def forward(self, obs: torch.Tensor, goal: torch.Tensor) -> dict:
        x = torch.cat([obs, goal], dim=1) / 127.5 - 1.0
        z = self.fc(self.conv(x))
        return {name: head(z) for name, head in self.heads.items()}

    def act(self, obs: torch.Tensor, goal: torch.Tensor,
            temperature: float = 1.0) -> dict:
        with torch.no_grad():
            logits = self.forward(obs, goal)
        return {name: torch.distributions.Categorical(
            logits=logit / temperature).sample()
            for name, logit in logits.items()}

    def init_from_bc(self, bc_path: str, device) -> None:
        blob = torch.load(bc_path, map_location=device, weights_only=False)
        donor = PolicyNet()
        donor.load_state_dict(blob["model"])
        with torch.no_grad():
            # first conv: copy the 3-channel filters onto both halves
            w = donor.conv[0].weight
            self.conv[0].weight[:, :3] = w
            self.conv[0].weight[:, 3:] = w
            self.conv[0].bias.copy_(donor.conv[0].bias)
            for i in (2, 4, 6):
                self.conv[i].load_state_dict(donor.conv[i].state_dict())
            self.fc[1].load_state_dict(donor.fc[1].state_dict())
            for name in self.heads:
                self.heads[name].load_state_dict(
                    donor.heads[name].state_dict())


def vec_of(obs: np.ndarray, params: CellParams) -> np.ndarray:
    gray = obs.astype(np.float32).mean(axis=2)
    return _pool(gray, params.height, params.width).ravel() / 255.0


def main(argv: list[str]) -> int:
    def arg(name: str, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    run = Path(arg("--run"))
    out = Path(arg("--out"))
    n_envs = int(arg("--envs", 6))
    minutes = float(arg("--minutes", 60))
    horizon = int(arg("--horizon", 120))
    init = arg("--init")
    seed = int(arg("--seed", 11))
    tau_arrive = float(arg("--tau-arrive", 1.35))
    out.mkdir(parents=True, exist_ok=True)
    stop_file = out / "STOP"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    params = CellParams(16, 12, 8)

    archive = Archive.load(run / "archive", require_cells=False)
    anchors = [a for a in archive.anchors if len(a.pos_eval) == 3]
    frames96 = {}
    for a in anchors:
        jpg = (run / "archive" / a.frame_file).read_bytes()
        frames96[a.anchor_id] = np.asarray(
            Image.open(io.BytesIO(jpg)).convert("RGB").resize(
                (96, 96), Image.BILINEAR), dtype=np.uint8)
    vecs = {aid: vec_of(f, params) for aid, f in frames96.items()}
    log(f"{len(anchors)} anchors as starts/goals")

    policy = GoalPolicyNet().to(device)
    if init:
        policy.init_from_bc(init, device)
        log(f"initialised from {init}")
    optim = torch.optim.Adam(policy.parameters(), lr=1e-4)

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
    for i, script in enumerate(scripts):
        script.seed = seed * 131 + i
        script.reset()

    # curriculum band over VIEW distance between start and goal anchors:
    # widen when the recent success rate is high, tighten when low
    band = [1.5, 4.0]
    recent: list[int] = []

    class Ep:
        __slots__ = ("phase", "state", "settle", "start_id", "goal_id",
                     "goal_img", "obs", "traj", "t")

        def __init__(self) -> None:
            self.phase = "RESET"
            self.state = GameState.invalid(n_counters=1, n_channels=3)
            self.settle = False
            self.start_id = -1
            self.goal_id = -1
            self.goal_img = None
            self.obs = None
            self.traj: list[tuple] = []   # (obs96, action_row)
            self.t = 0

    eps = [Ep() for _ in range(n_envs)]
    buffer: list[tuple] = []   # (obs, goal_img, action_row)
    BUF_CAP = 120_000
    episodes = 0
    arrivals = 0
    train_steps = 0
    started = time.time()
    metrics = open(out / "metrics.jsonl", "a", encoding="ascii")

    def begin(ep: Ep, index: int) -> None:
        nonlocal episodes
        start = anchors[int(rng.integers(len(anchors)))]
        sv = vecs[start.anchor_id]
        gaps = np.array([np.linalg.norm(vecs[a.anchor_id] - sv)
                         for a in anchors])
        ok = np.where((gaps >= band[0]) & (gaps <= band[1]))[0]
        goal = anchors[int(rng.choice(ok))] if len(ok) else \
            anchors[int(rng.integers(len(anchors)))]
        pool.restore_slot(index, archive.payload(start))
        ep.phase = "PLAY"
        ep.settle = True
        ep.start_id = start.anchor_id
        ep.goal_id = goal.anchor_id
        ep.goal_img = frames96[goal.anchor_id]
        ep.traj = []
        ep.t = 0
        episodes += 1

    def finish(ep: Ep, index: int, arrived: bool) -> None:
        nonlocal arrivals
        if arrived:
            arrivals += 1
        recent.append(1 if arrived else 0)
        if len(recent) > 40:
            recent.pop(0)
        # hindsight: the goal actually reached was every future frame
        n = len(ep.traj)
        if n >= 2:
            for _ in range(min(4, n - 1)):
                t0 = int(rng.integers(0, n - 1))
                t1 = int(rng.integers(t0 + 1, n))
                buffer.append((ep.traj[t0][0], ep.traj[t1][0],
                               ep.traj[t0 + 1][1] if t0 + 1 < n
                               else ep.traj[t0][1]))
            if arrived:
                for t0 in range(max(0, n - 40), n - 1):
                    buffer.append((ep.traj[t0][0], ep.goal_img,
                                   ep.traj[t0 + 1][1]))
        del buffer[:-BUF_CAP]
        begin(ep, index)

    def train(steps: int, batch: int = 128) -> float:
        nonlocal train_steps
        if len(buffer) < batch:
            return float("nan")
        losses = []
        for _ in range(steps):
            idx = rng.integers(0, len(buffer), size=batch)
            obs = torch.from_numpy(np.stack(
                [buffer[i][0] for i in idx])).permute(0, 3, 1, 2) \
                .float().to(device)
            goal = torch.from_numpy(np.stack(
                [buffer[i][1] for i in idx])).permute(0, 3, 1, 2) \
                .float().to(device)
            act = torch.from_numpy(np.stack(
                [buffer[i][2] for i in idx]).astype(np.int64)).to(device)
            logits = policy(obs, goal)
            loss = 0.0
            for hi, name in enumerate(HEAD_ORDER):
                if name == "Start":
                    continue
                loss = loss + F.cross_entropy(logits[name], act[:, hi])
            optim.zero_grad()
            loss.backward()
            optim.step()
            losses.append(float(loss.item()))
            train_steps += 1
        return float(np.mean(losses))

    log(f"fleet up: {n_envs} envs, horizon {horizon}, device {device}")
    pool.start()
    last_report = time.time()
    try:
        while time.time() - started < minutes * 60:
            if stop_file.exists():
                log("stop file")
                break
            actions = []
            act_rows = [None] * n_envs
            ready = [i for i, ep in enumerate(eps)
                     if ep.phase == "PLAY" and not ep.settle
                     and ep.obs is not None]
            if ready:
                obs_t = torch.from_numpy(np.stack(
                    [eps[i].obs for i in ready])).permute(0, 3, 1, 2) \
                    .float().to(device)
                goal_t = torch.from_numpy(np.stack(
                    [eps[i].goal_img for i in ready])).permute(0, 3, 1, 2) \
                    .float().to(device)
                picks = policy.act(obs_t, goal_t)
            for i, ep in enumerate(eps):
                if ep.phase == "RESET":
                    actions.append(scripts[i].act(ep.state))
                elif ep.settle or ep.obs is None:
                    actions.append(NEUTRAL)
                else:
                    bi = ready.index(i)
                    row = {name: int(picks[name][bi]) for name in picks}
                    row["Start"] = 0
                    act_rows[i] = [row[h] for h in HEADS]
                    actions.append(action_from_indices(row))
            controls = [ControllerState.from_factored_action(a.as_dict())
                        for a in actions]
            results = pool.step(controls)
            telem = tap.drain()
            for i, (ep, result) in enumerate(zip(eps, results)):
                has_frame = (result.loss_mask == 1.0
                             and result.pixels is not None)
                parsed = telem.get(i)
                if not has_frame or parsed is None:
                    continue
                ep.state = adapter.read(Ring2Sample.from_telem_v1(parsed))
                if ep.phase == "RESET":
                    if scripts[i].done and not scripts[i].failed:
                        begin(ep, i)
                    elif scripts[i].failed:
                        scripts[i].reset()
                    continue
                if ep.settle:
                    ep.settle = False
                    ep.obs = obs_small(result.pixels)
                    continue
                ep.obs = obs_small(result.pixels)
                if act_rows[i] is not None:
                    ep.traj.append((ep.obs, act_rows[i]))
                    ep.t += 1
                # ARRIVAL: the agent's own eyes, the archive's own test
                gap = float(np.linalg.norm(
                    vec_of(ep.obs, params) - vecs[ep.goal_id]))
                if gap <= tau_arrive:
                    finish(ep, i, arrived=True)
                elif ep.t >= horizon or not ep.state.alive:
                    finish(ep, i, arrived=False)
            # interleave training with collection
            if len(buffer) >= 2000:
                train(2)
            now = time.time()
            if now - last_report > 30:
                last_report = now
                rate = (sum(recent) / len(recent)) if recent else 0.0
                if rate > 0.5 and band[1] < 10.0:
                    band[1] += 0.5
                elif rate < 0.15 and band[1] > 2.5:
                    band[1] -= 0.5
                row = {"wall_s": round(now - started, 1),
                       "episodes": episodes, "arrivals": arrivals,
                       "recent_success": round(rate, 3),
                       "band_hi": band[1], "buffer": len(buffer),
                       "train_steps": train_steps}
                metrics.write(json.dumps(row) + "\n")
                metrics.flush()
                log(" ".join(f"{k}={v}" for k, v in row.items()))
                torch.save({"model": policy.state_dict(),
                            "heads": HEAD_SIZES, "train_steps": train_steps},
                           out / "policy-latest.pt")
    finally:
        metrics.close()
        try:
            pool.close()
        except Exception as error:
            log(f"pool close: {error}")
    log(f"done: {episodes} episodes, {arrivals} arrivals, "
        f"{train_steps} train steps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
