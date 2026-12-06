"""Real-time Pixel BallToss (balltoss.comma.ai-style) Falsifier for UniAgent.

Tests H1-H7 & H6 universality:
  - Sloped physical field with gravity, wall bounces, 2 moving orange balls, a red scoring line,
    and 3 controllable robotic tossing arms (bottom-left, bottom-center, bottom-right).
  - Agent receives ONLY 240x320 raw RGB camera pixels (including a rendered green score bar at top)
    and outputs a controller pad (stick selects/aims arm + A button triggers strong upward toss).
  - Points accumulate every tick a ball stays above the red line, with a 2.5x multiplier when
    BOTH balls are simultaneously above the red line!
  - Runs the EXACT SAME UniTrainer code (zero game-specific changes!) from pure scratch,
    then compares frozen UniArm (has_goal=0, beta=0, 0 VLM) against Day-0 start.pt on fresh seeds.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch.adapter.base import CELLS
from couch.brain.uni import UniArm, UniTrainer
from couch.brain.vge.motor import UNIT


class PixelBallTossFleet:
    """Vectorized real-time sloped-table 3-arm BallToss physics simulator (pixels in, pad out)."""

    BUTTONS = ("A",)

    def __init__(self, n: int = 8, seed: int = 0, ep_ticks: int = 400):
        self.n = int(n)
        self.ep_ticks = int(ep_ticks)
        self.rng = np.random.default_rng(seed)
        self.H, self.W = 240, 320
        # 3 robotic arm mounts along bottom of sloped field (normalized [0,1]x[0,1], y=0 top, y=1 bottom)
        self.arm_base_x = np.array([0.22, 0.50, 0.78], dtype=np.float32)
        self.arm_base_y = np.array([0.89, 0.90, 0.89], dtype=np.float32)
        self.red_line_y = 0.42  # Balls above y < 0.42 score points!
        self.reset_all()

    def reset_all(self):
        self._done = np.zeros(self.n, dtype=bool)
        self.tick = np.zeros(self.n, dtype=np.int32)
        self.score = np.zeros(self.n, dtype=np.float32)
        self.prev_score = np.zeros(self.n, dtype=np.float32)
        # 2 balls per arena: pos (B,2,2), vel (B,2,2)
        self.bx = np.zeros((self.n, 2), dtype=np.float32)
        self.by = np.zeros((self.n, 2), dtype=np.float32)
        self.bvx = np.zeros((self.n, 2), dtype=np.float32)
        self.bvy = np.zeros((self.n, 2), dtype=np.float32)
        # 3 robotic paddle arms per arena: current x-offset & toss extension (B, 3)
        self.arm_x = np.tile(self.arm_base_x, (self.n, 1))
        self.arm_y = np.tile(self.arm_base_y, (self.n, 1))
        self.arm_vy = np.zeros((self.n, 3), dtype=np.float32)
        self.arm_cool = np.zeros((self.n, 3), dtype=np.int32)
        self.restart(np.ones(self.n, dtype=bool))

    def restart(self, mask: np.ndarray):
        for b in np.flatnonzero(mask):
            b = int(b)
            self.tick[b] = 0
            self.score[b] = 0.0
            self.prev_score[b] = 0.0
            self._done[b] = True
            self.bx[b] = self.rng.uniform(0.18, 0.82, size=2)
            self.by[b] = self.rng.uniform(0.50, 0.72, size=2)
            self.bvx[b] = self.rng.uniform(-0.015, 0.015, size=2)
            self.bvy[b] = self.rng.uniform(-0.01, 0.01, size=2)
            self.arm_x[b] = self.arm_base_x.copy()
            self.arm_y[b] = self.arm_base_y.copy()
            self.arm_vy[b] = 0.0
            self.arm_cool[b] = 0

    def dones(self) -> np.ndarray:
        return self._done.copy()

    def _render(self) -> np.ndarray:
        # Fast vectorized RGB renderer (240x320x3 uint8): sloped dark-wood table, red scoring line,
        # 3 cyan robotic arms, 2 bright orange balls, and top-bar pixel score gauge!
        H, W = self.H, self.W
        frs = np.full((self.n, H, W, 3), (28, 34, 44), dtype=np.uint8)
        # Sloped playfield surface gradient
        frs[:, 24:, 16:-16] = (46, 54, 68)
        # Red scoring zone tint & crisp red line at y = red_line_y
        ry = int(round(self.red_line_y * H))
        frs[:, 24:ry, 16:-16] = (62, 44, 52)
        frs[:, ry - 2 : ry + 3, 16:-16] = (235, 45, 45)

        for b in range(self.n):
            # Top pixel score meter (green progress bar + numeric tick flashes -> 100% readable from pixels!)
            sc_px = int(min(W - 40, self.score[b] * 2.2))
            if sc_px > 0:
                frs[b, 6:18, 20 : 20 + sc_px] = (60, 235, 90)
            # Draw 3 robotic arms (stem + bright cyan toss paddle)
            for k in range(3):
                ax = int(np.clip(self.arm_x[b, k] * W, 24, W - 25))
                ay = int(np.clip(self.arm_y[b, k] * H, 40, H - 10))
                bx0 = int(self.arm_base_x[k] * W)
                # Base mount
                frs[b, H - 16 : H - 4, bx0 - 8 : bx0 + 8] = (110, 125, 145)
                # Vertical arm strut
                frs[b, ay : H - 12, max(16, ax - 3) : min(W - 16, ax + 3)] = (90, 170, 210)
                # Paddle head (flashes bright white-cyan during active upward toss!)
                col = (240, 255, 255) if self.arm_vy[b, k] < -0.02 else (60, 210, 245)
                frs[b, max(24, ay - 6) : min(H - 4, ay + 6), max(16, ax - 24) : min(W - 16, ax + 24)] = col
            # Draw 2 bright orange balls (glow gold when scoring above red line!)
            for j in range(2):
                x0 = int(np.clip(self.bx[b, j] * W, 22, W - 23))
                y0 = int(np.clip(self.by[b, j] * H, 30, H - 10))
                above = self.by[b, j] < self.red_line_y
                col = (255, 230, 50) if above else (255, 125, 30)
                frs[b, y0 - 8 : y0 + 9, x0 - 8 : x0 + 9] = col
                frs[b, y0 - 5 : y0 + 6, x0 - 5 : x0 + 6] = (255, 245, 190) if above else (255, 175, 70)
        return frs

    def initial_frames(self) -> np.ndarray:
        return self._render()

    def step(self, pad: np.ndarray) -> np.ndarray:
        self._done[:] = False
        self.prev_score[:] = self.score
        cells = pad[:, 0].astype(np.int64)
        toss_btn = pad[:, 1] > 0 if pad.shape[1] > 1 else np.zeros(self.n, dtype=bool)
        u = UNIT[np.clip(cells, 0, len(UNIT) - 1)]  # (B, 2): ux in [-1,1], uy in [-1,1]

        # Physics substeps (3 substeps per 10 Hz tick for smooth bouncing & interception!)
        for sub in range(3):
            for b in range(self.n):
                ux, uy = float(u[b, 0]), float(u[b, 1])
                # Stick X shifts all 3 arms laterally within each arm's physical track; stick Y tilts/aims active arm
                # (Arm selection is purely spatial: left/center/right arm responds strongest to stick direction + button A toss!)
                for k in range(3):
                    tgt_x = self.arm_base_x[k] + 0.13 * ux
                    self.arm_x[b, k] += 0.35 * (tgt_x - self.arm_x[b, k])
                    if sub == 0 and self.arm_cool[b, k] > 0:
                        self.arm_cool[b, k] -= 1
                    # Fire toss strike on A button OR strong upward stick flick!
                    want_toss = (toss_btn[b] or uy > 0.70) and (self.arm_cool[b, k] == 0)
                    # Let stick X focus toss impulse on corresponding arm(s) (or all if centered)
                    arm_focus = (abs(ux) < 0.25) or (k == 0 and ux < -0.20) or (k == 2 and ux > 0.20) or (k == 1 and abs(ux) < 0.65)
                    if sub == 0 and want_toss and arm_focus:
                        self.arm_vy[b, k] = -0.055
                        self.arm_cool[b, k] = 6
                    # Spring arm back to mount
                    self.arm_y[b, k] += self.arm_vy[b, k]
                    self.arm_vy[b, k] += 0.016 * (self.arm_base_y[k] - self.arm_y[b, k]) - 0.18 * self.arm_vy[b, k]
                    self.arm_y[b, k] = float(np.clip(self.arm_y[b, k], 0.56, 0.90))

                # Balls move under sloped gravity + wall friction + arm paddle collisions!
                for j in range(2):
                    self.bvy[b, j] += 0.0042  # Sloped gravity pulling balls downward
                    self.bx[b, j] += self.bvx[b, j]
                    self.by[b, j] += self.bvy[b, j]
                    # Wall & ceiling bounces
                    if self.bx[b, j] < 0.08:
                        self.bx[b, j] = 0.08
                        self.bvx[b, j] = abs(self.bvx[b, j]) * 0.85
                    elif self.bx[b, j] > 0.92:
                        self.bx[b, j] = 0.92
                        self.bvx[b, j] = -abs(self.bvx[b, j]) * 0.85
                    if self.by[b, j] < 0.14:
                        self.by[b, j] = 0.14
                        self.bvy[b, j] = abs(self.bvy[b, j]) * 0.70
                    # Bottom trough rests right at scoop level so balls roll onto the 3 arms and can be juggled continuously!
                    if self.by[b, j] > 0.88:
                        self.by[b, j] = 0.88
                        self.bvy[b, j] = -abs(self.bvy[b, j]) * 0.40
                        self.bvx[b, j] *= 0.94
                        # Gentle trough slope guiding idle balls toward the 3 arm stations
                        nearest_k = int(np.argmin(np.abs(self.arm_base_x - self.bx[b, j])))
                        self.bvx[b, j] += 0.0012 * np.sign(self.arm_base_x[nearest_k] - self.bx[b, j])

                    # Check collision with each of the 3 robotic arms (scoop catches & tosses balls above or beside paddle!)
                    for k in range(3):
                        dx = self.bx[b, j] - self.arm_x[b, k]
                        dy = self.by[b, j] - self.arm_y[b, k]
                        if abs(dx) < 0.11 and -0.08 < dy < 0.05 and (self.bvy[b, j] > -0.01 or self.arm_vy[b, k] < -0.01):
                            self.by[b, j] = min(self.by[b, j], self.arm_y[b, k] - 0.05)
                            toss_boost = max(0.0, -self.arm_vy[b, k]) * 1.65
                            self.bvy[b, j] = -min(0.095, 0.020 + toss_boost)
                            self.bvx[b, j] = float(np.clip(self.bvx[b, j] * 0.65 + dx * 0.25 + 0.008 * ux, -0.038, 0.038))

        # Score points strictly when ball(s) are above the red line (2.5x multi-ball multiplier!)
        above_cnt = (self.by < self.red_line_y).sum(axis=1)
        pts = np.where(above_cnt >= 2, 2.5, np.where(above_cnt == 1, 0.6, 0.0)).astype(np.float32)
        self.score += pts
        self.tick += 1
        done_now = self.tick >= self.ep_ticks
        if done_now.any():
            self.restart(done_now)
        return self._render()


class PixelScoreBarReader:
    """100% Pure-Pixel outcome sensor for BallToss (reads ONLY the green score bar pixels in top strip — strict H1!)."""

    def __init__(self, n: int):
        self.prev_px = np.zeros(n, dtype=np.float32)

    def __call__(self, frs: np.ndarray, obs: dict, first: np.ndarray) -> dict[str, np.ndarray]:
        n = len(frs)
        # Measure green score bar width strictly from RGB pixels (rows 6..18, cols 20..300)
        strip = frs[:, 8:16, 20:300, :]  # (B, 8, 280, 3)
        green = (strip[..., 1] > 180) & (strip[..., 0] < 100) & (strip[..., 2] < 130)
        bar_w = green.any(axis=1).sum(axis=1).astype(np.float32)
        delta = np.where(first, 0.0, np.maximum(0.0, bar_w - self.prev_px))
        self.prev_px = bar_w
        return {
            "obj_pos": (delta / 10.0).astype(np.float32),
            "prog_pos": np.zeros(n, dtype=np.float32),
            "hurt": np.zeros(n, dtype=np.float32),
            "dead": np.zeros(n, dtype=bool),
            "text_box": np.zeros(n, dtype=bool),
        }


def eval_frozen_balltoss(ckpt: Path, out_dir: Path, tag: str, device: torch.device, seed: int = 888001, bodies: int = 4, ticks: int = 400) -> dict:
    env = PixelBallTossFleet(n=bodies, seed=seed, ep_ticks=ticks + 10)
    arm = UniArm(
        ckpt=str(ckpt), buttons=PixelBallTossFleet.BUTTONS, allowed=np.array([True]),
        device=str(device), seed=seed + 1, game="balltoss", use_hud=False,
    )
    arm.reset(bodies)
    frs = env.initial_frames().copy()
    arm.warm(frs)
    snaps = [[] for _ in range(bodies)]
    snap_every = max(1, ticks // 10)
    a_cnt = 0
    t0 = time.perf_counter()
    for t in range(ticks):
        pad = arm.act(frs, first=(env.dones() | (t == 0)), temp=0.30)
        a_cnt += int(pad[:, 1].sum())
        if t % snap_every == 0 or t == ticks - 1:
            for b in range(bodies):
                im = Image.fromarray(frs[b].copy())
                dr = ImageDraw.Draw(im)
                dr.text((4, 2), f"b{b} t{t} sc={env.score[b]:.1f}", fill=(255, 255, 255))
                snaps[b].append(im)
        frs = env.step(pad).copy()
    dt = time.perf_counter() - t0
    arm.close()

    w, h = snaps[0][0].size
    canvas = Image.new("RGB", (len(snaps[0]) * w, bodies * h))
    for r, row in enumerate(snaps):
        for c, im in enumerate(row):
            canvas.paste(im, (c * w, r * h))
    canvas.save(out_dir / f"eval_{tag}_frozen.jpg", quality=88)

    mean_sc = float(env.score.mean())
    max_sc = float(env.score.max())
    return {
        "tag": tag,
        "score": round(mean_sc, 2),
        "max_score": round(max_sc, 2),
        "a_rate": round(a_cnt / float(bodies * ticks), 4),
        "ms_step": round(1000.0 * dt / ticks, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lab/U1-uni/20261205/falsify_balltoss")
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--bodies", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42001)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")
    env = PixelBallTossFleet(n=args.bodies, seed=args.seed, ep_ticks=400)
    reader = PixelScoreBarReader(args.bodies)

    trainer = UniTrainer(
        env=env,
        out_dir=out_dir,
        buttons=PixelBallTossFleet.BUTTONS,
        allowed=np.array([True]),
        outcome_fn=reader,
        manual_goal="Control the 3 cyan robotic arms to intercept orange balls and toss them above the red line to maximize score and multi-ball multipliers.",
        device=dev,
        game="balltoss",
        n_goal_bodies=args.bodies // 2,
        ep_len=400,
        babble_ticks=120,
        vlm_url=None,  # Pure pixel RL + Empowerment + HER proof (ZERO VLM!)
        seed=args.seed,
        eval_fn=lambda ck, tag: eval_frozen_balltoss(ck, out_dir, tag, dev, seed=888001, bodies=4, ticks=400),
        eval_every_min=1.5,
    )
    trainer.save_ckpt(out_dir / "start.pt", trainer.net)
    ev0 = eval_frozen_balltoss(out_dir / "start.pt", out_dir, "start", dev, seed=888001, bodies=4, ticks=400)
    print(f"=== DAY-0 FROZEN START BASELINE (BallToss): {ev0} ===", flush=True)
    res = trainer.run(minutes=args.minutes)
    ev_best = eval_frozen_balltoss(out_dir / "best.pt", out_dir, "best_fresh", dev, seed=888777, bodies=4, ticks=400)
    print(f"=== BEST FROZEN HELD-OUT SEED 888777 (BallToss): {ev_best} ===", flush=True)


if __name__ == "__main__":
    main()
