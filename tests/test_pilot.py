"""Does the pilot learn to steer toward screen goals by hindsight from the body's own walks? (mock, pixels only)

The mock is egocentric: the body stays at the centre of the picture and the world slides under it, so the frame-to-
frame homography is a translation by the body's displacement and a place the feet reach k decisions later appears,
in the current frame, at the centre plus that displacement. A scripted walker (the servo's role) makes the data;
the pilot is judged by whether its stick closes the distance to fresh goals it never saw.
"""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agent.mock_env import MOAT_X, VIEW, MockFleet  # noqa: E402
from agent.pilot import Hindsight, HindsightConfig, Pilot, PilotActor  # noqa: E402
from agent.replay import ARM_SERVO, Replay  # noqa: E402


def _device():
    if not torch.cuda.is_available():
        return torch.device("cpu")
    for i in range(torch.cuda.device_count()):
        if "4090" in torch.cuda.get_device_name(i):
            return torch.device(f"cuda:{i}")
    return torch.device("cuda:0")


DEV = _device()
GH, GW = 18, 32
EMB_DIM = GH * GW * 3
FEET = np.array([0.5, 0.5], np.float32)
DIRS = np.array([(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)], float)
DIRS[1:] /= np.linalg.norm(DIRS[1:], axis=1, keepdims=True)


def pixel_embed(frames: np.ndarray) -> np.ndarray:
    N, H, W, _ = frames.shape
    fh, fw = H // GH, W // GW
    g = frames[:, :GH * fh, :GW * fw].astype(np.float32).reshape(N, GH, fh, GW, fw, 3).mean(axis=(2, 4)).reshape(N, -1)
    g = g - g.mean(axis=1, keepdims=True)
    return (g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-6)).astype(np.float32)


def thumbs(frames: np.ndarray) -> np.ndarray:
    return np.stack([cv2.resize(f, (80, 45), interpolation=cv2.INTER_AREA) for f in frames])


def to_screen(offset_xz: np.ndarray, hw) -> np.ndarray:
    """A world displacement -> a normalised screen displacement in the mock's egocentric picture."""
    h, w = hw
    return offset_xz / (2 * VIEW) * [1.0, w / h]


def homography(delta_xz: np.ndarray, hw) -> np.ndarray:
    """The background moves opposite to the body: a pure translation in normalised coordinates."""
    t = -to_screen(delta_xz, hw)
    return np.array([[1, 0, t[0]], [0, 1, t[1]], [0, 0, 1]], np.float32)


def test_pilot_learns_screen_goal_steering_from_its_own_walks():
    N = 8
    fleet = MockFleet(N, seed=0)
    space = fleet.spec.actions
    rng = np.random.default_rng(0)
    rp = Replay(N, EMB_DIM, space.n_heads, ring_steps=2000, window_len=48, reservoir_windows=100, valued_windows=10)
    res = fleet.observe()
    hw = res.frames.shape[1:3]
    for s in fleet.states:                              # start on the safe side of the moat
        s.x, s.z = rng.uniform(-1200, 400), rng.uniform(-1200, 1200)
    res = fleet.observe()
    pos = np.array([[s.x, s.z] for s in fleet.states])
    waypoint = pos + rng.uniform(-500, 500, size=(N, 2))
    states = {}
    for step in range(1500):
        # the walker: toward the waypoint, quantised to the pad's eight directions, with wandering and pauses
        d = waypoint - pos
        acts = np.zeros((N, space.n_heads), np.int64)
        for i in range(N):
            if np.linalg.norm(d[i]) < 60 or rng.random() < 0.02:
                waypoint[i] = np.clip(pos[i] + rng.uniform(-500, 500, size=2), [-1500, -1500], [500, 1500])
            u = rng.random()
            acts[i, 0] = int(rng.integers(1, 9)) if u < 0.15 else 0 if u < 0.25 else int(1 + np.argmax(DIRS[1:] @ (d[i] / (np.linalg.norm(d[i]) + 1e-6))))
            acts[i, 1] = int(rng.random() < 0.05)
        rows = rp.add(pixel_embed(res.frames), thumbs(res.frames), acts, np.tile(FEET, (N, 1)),
                      np.stack([homography(np.zeros(2), hw)] * N) if step == 0 else H, np.full((N, 2), np.nan),
                      np.full(N, ARM_SERVO))
        for i in range(N):
            states[int(rows[i])] = pickle.dumps(fleet.states[i])           # evaluation only, never the learner's
        res = fleet.step(acts)
        new = np.array([[s.x, s.z] for s in fleet.states])
        H = np.stack([homography(new[i] - pos[i], hw) for i in range(N)])
        pos = new
        if (step + 1) % rp.L == 0:
            for i in range(N):
                rp.offer_reservoir(i)
    pilot = Pilot(space, feat_dim=EMB_DIM).to(DEV)
    learner = Hindsight(pilot, rp, DEV, HindsightConfig(batch=32, T=8, k_min=3, k_max=16, mix=(0.7, 0.3, 0.0)))
    t0 = time.time()
    first = None
    for _ in range(900):
        st = learner.update()
        first = first or st
    last = learner.last
    print(f"hindsight: {learner.updates} updates in {time.time() - t0:.1f}s; chunk {first['chunk']:.2f} -> {last['chunk']:.2f}; "
          f"stick acc {first['acc_stick']:.2f} -> {last['acc_stick']:.2f} (shuffled goals {last['acc_stick_shuffled_goal']:.2f}); "
          f"goal rows {last['goal_rows']:.2f}")
    assert last["chunk"] < first["chunk"] - 0.3, (first, last)
    assert last["acc_stick"] > last["acc_stick_shuffled_goal"] + 0.15            # the goal, not momentum, decides the stick
    assert learner.ready

    # fresh goals: a place 300 units away in a random direction, given to the pilot as a screen point
    actor = PilotActor(learner, N, DEV, temperature=0.5)
    keys = [k for k in states if 100 < rp.step[k] < 1400]

    def rollout(policy: str, trials: int = 48, horizon: int = 14) -> float:
        closed = []
        for _ in range(trials // N):
            picked = rng.choice(keys, size=N, replace=False)
            fleet.states = [pickle.loads(states[int(k)]) for k in picked]
            for s in fleet.states:
                s.dead, s.black, s.air = 0, 0, 0
                s.x = min(s.x, MOAT_X[0] - 400)
            start = np.array([[s.x, s.z] for s in fleet.states])
            ang = rng.uniform(0, 2 * np.pi, size=N)
            target = start + 300 * np.stack([np.cos(ang), np.sin(ang)], 1)
            target[:, 0] = np.minimum(target[:, 0], MOAT_X[0] - 60)
            r = fleet.observe()
            prev_th, prev_a = thumbs(r.frames), np.zeros((N, space.n_heads), np.int64)
            chunks = [None] * N
            for i in range(N):
                actor.reset(i)
            for t in range(horizon):
                feat, th = pixel_embed(r.frames), thumbs(r.frames)
                here = np.array([[s.x, s.z] for s in fleet.states])
                acts = np.zeros((N, space.n_heads), np.int64)
                for i in range(N):
                    if policy == "random":
                        acts[i, 0] = int(rng.integers(0, 9))
                        continue
                    if t % 2 == 0:
                        goal = FEET + to_screen(target[i] - here[i], hw)
                        chunks[i], _ = actor.decide(i, feat[i], np.concatenate([prev_th[i], th[i]], -1), goal, FEET, 0, prev_a[i])
                    acts[i] = chunks[i][t % 2]
                prev_th, prev_a = th, acts
                r = fleet.step(acts)
            end = np.array([[s.x, s.z] for s in fleet.states])
            closed.extend(1.0 - np.linalg.norm(end - target, axis=1) / np.linalg.norm(start - target, axis=1))
        return float(np.mean(closed))

    c_rand, c_pilot = rollout("random"), rollout("pilot")
    print(f"distance closed to fresh screen goals: random {c_rand:.2f}, pilot {c_pilot:.2f}")
    assert c_pilot > 0.5 and c_pilot > c_rand + 0.3, (c_rand, c_pilot)
