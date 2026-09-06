"""Does the pilot learn to reach hindsight goals from its own babble? (mock gym, pixels only)"""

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

from agent.babble import Babble  # noqa: E402
from agent.events import EventDetector  # noqa: E402
from agent.mock_env import MockFleet  # noqa: E402
from agent.pilot import GCSL, GCSLConfig, Pilot  # noqa: E402
from agent.replay import FLAG_CUT, Replay  # noqa: E402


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


def pixel_embed(frames: np.ndarray) -> np.ndarray:
    """A stand-in for the frozen eyes: a colour thumbnail, centred and unit-norm."""
    N, H, W, _ = frames.shape
    fh, fw = H // GH, W // GW
    g = frames[:, :GH * fh, :GW * fw].astype(np.float32).reshape(N, GH, fh, GW, fw, 3).mean(axis=(2, 4)).reshape(N, -1)
    g = g - g.mean(axis=1, keepdims=True)
    return (g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-6)).astype(np.float32)


def thumbs(frames: np.ndarray) -> np.ndarray:
    return np.stack([cv2.resize(f, (80, 45), interpolation=cv2.INTER_AREA) for f in frames])


rp_state_lookup: dict = {}


@torch.no_grad()
def _primitives(space, chunk: int, device):
    axis = next((k for k, h in enumerate(space.heads) if h.kind == "axis"), 0)
    button = next((k for k, h in enumerate(space.heads) if h.kind != "axis" and h.size == 2), None)
    prims = []
    for v in range(1, space.heads[axis].size):
        for press in ((False, True) if button is not None else (False,)):
            c = np.zeros((chunk, space.n_heads), dtype=np.int64)
            c[:, axis] = v
            if press:
                c[0, button] = 1
            prims.append(c)
    return torch.from_numpy(np.stack(prims)).to(device)


def reach_rate(fleet, pilot, rp, rng, trials: int = 48, k: int = 12, horizon: int = 24, random_policy: bool = False,
               commit: int = 2, rerank: bool = False):
    """Start where a replay row was (the test, not the agent, uses the mock's savestates for that), take as
    goals the breadcrumbs a recorded babble trajectory reached k steps later, and let the pilot (or babble)
    act for ``horizon`` decisions with receding-horizon chunks. Success: ended within 150 units of the
    last goal's true position after starting more than 150 away."""
    N = fleet.n
    space = fleet.spec.actions
    bab = Babble(N, rng, space)
    prims = _primitives(space, pilot.chunk, DEV)
    succ, total = 0, 0
    d0s, d1s = [], []
    for _ in range(trials // N):
        s = rp.sample(N, 1, k_min=k, k_max=k, mix=(1.0, 0.0, 0.0), jitter=0)
        if s is None or len(s.rows) < N:
            continue
        start_rows = s.rows[:, 0]
        blobs = [rp_state_lookup[int(r)] for r in start_rows]
        gp = [pickle.loads(rp_state_lookup[int(r)]) for r in s.goal_rows[:, 2]]
        goal_xy = np.array([[g.x, g.z] for g in gp])
        fleet.states = [pickle.loads(blob) for blob in blobs]  # controlled evaluation starts, outside the learner
        res = fleet.observe()
        start_xy = np.array([[fleet.states[i].x, fleet.states[i].z] for i in range(N)])
        goals = torch.from_numpy(rp.feat[s.goal_rows].astype(np.float32)).to(DEV)      # (N,3,D)
        h = pilot.initial_state(N, DEV)
        prev_a = np.zeros((N, space.n_heads), dtype=np.int64)
        prev_feat = pixel_embed(res.frames)
        prev_th = thumbs(res.frames)
        chunk = None
        for t in range(horizon):
            feat = pixel_embed(res.frames)
            th = thumbs(res.frames)
            if random_policy:
                acts = bab.draw()
            else:
                ft, pt = torch.from_numpy(feat).to(DEV), torch.from_numpy(prev_feat).to(DEV)
                ch, _, h = pilot.act(ft, pt, goals, torch.from_numpy(np.concatenate([prev_th, th], -1)).to(DEV),
                                     torch.from_numpy(space.onehot(prev_a)).to(DEV), h, temperature=0.7,
                                     n_samples=16 if rerank else 1)
                if t % commit == 0:
                    if rerank:
                        cands = torch.cat([ch, prims[None].expand(N, -1, -1, -1)], 1)
                        sc = pilot.score_chunks(ft, pt, cands, goals[:, 0])
                        best = sc.argmax(1)
                        gain = sc.gather(1, best[:, None])[:, 0] - sc[:, 0]
                        best = torch.where(gain > 0.15, best, torch.zeros_like(best))
                        chunk = cands[torch.arange(N, device=DEV), best].cpu().numpy()
                    else:
                        chunk = ch[:, 0].cpu().numpy()
                acts = chunk[:, t % commit]
            prev_feat, prev_th = feat, th
            res = fleet.step(acts)
            prev_a = acts
        end_xy = np.array([[fleet.states[i].x, fleet.states[i].z] for i in range(N)])
        d0 = np.linalg.norm(start_xy - goal_xy, axis=1)
        d1 = np.linalg.norm(end_xy - goal_xy, axis=1)
        far = d0 > 150.0
        succ += int(((d1 < 150.0) & far).sum())
        total += int(far.sum())
        d0s.append(d0.mean())
        d1s.append(d1.mean())
    who = 'babble' if random_policy else ('rerank' if rerank else 'pilot ')
    print(f"  {who}: start->goal {np.mean(d0s):.0f} units, end->goal {np.mean(d1s):.0f}, arrived {succ}/{total}")
    return succ / max(1, total)


def test_gcsl_learns_goal_reaching_on_mock():
    N = 8
    fleet = MockFleet(N, seed=0)
    space = fleet.spec.actions
    rp = Replay(N, EMB_DIM, space.n_heads, ring_steps=2000, window_len=48, reservoir_windows=200, valued_windows=20)
    rng = np.random.default_rng(0)
    bab = Babble(N, rng, space, hold_mean=4.0, long_hold_mean=12.0)
    events = EventDetector(N)
    res = fleet.observe()
    for s in range(1500):
        acts = bab.draw()
        flags, _ = events.update(res.frames)
        for i in range(N):
            if flags[i] & FLAG_CUT:
                rp.new_segment(i)
        rows = rp.add(pixel_embed(res.frames), thumbs(res.frames), acts, np.zeros(N), np.zeros(N, np.uint8),
                      np.full(N, -1), np.zeros(N))
        for i in range(N):
            rp_state_lookup[int(rows[i])] = pickle.dumps(fleet.states[i])  # evaluation only
        if (s + 1) % rp.L == 0:
            for i in range(N):
                rp.offer_reservoir(i)
        res = fleet.step(acts)     # replay stores the frame BEFORE its outgoing action executes
    pilot = Pilot(space, feat_dim=EMB_DIM).to(DEV)
    print(f"pilot params {pilot.n_params() / 1e6:.2f} M; replay {rp.summary()}")
    cfg = GCSLConfig(batch=32, T=8, k_min=4, k_max=24, mix=(0.7, 0.3, 0.0))
    learner = GCSL(pilot, rp, DEV, cfg)
    t0 = time.time()
    first = None
    for u in range(600):
        st = learner.update()
        if st is None:
            continue
        if first is None:
            first = st
    last = learner.last
    print(f"gcsl: {learner.updates} updates in {time.time() - t0:.1f}s ({(time.time() - t0) / learner.updates * 1000:.0f} ms each); "
          f"chunk {first['chunk']:.2f} -> {last['chunk']:.2f}; stick acc {first['acc_stick']:.2f} -> {last['acc_stick']:.2f} "
          f"(shuffled goals {last['acc_stick_shuffled_goal']:.2f}); idm acc {first['acc_idm']:.2f} -> {last['acc_idm']:.2f}; "
          f"dist acc {first['acc_dist']:.2f} -> {last['acc_dist']:.2f}; w_adv {last['w_mean_adv']:.2f}")
    assert last["chunk"] < first["chunk"] - 0.3, (first, last)
    # Inverse accuracy and shuffled-goal accuracy remain diagnostics. Aliased pictures can have
    # different causes, and recognizing held actions is not a navigation success; judge arrivals below.
    pilot.eval()
    r_rand = reach_rate(fleet, pilot, rp, np.random.default_rng(1), trials=96, random_policy=True)
    r_pilot = reach_rate(fleet, pilot, rp, np.random.default_rng(1), trials=96, random_policy=False)
    r_rerank = reach_rate(fleet, pilot, rp, np.random.default_rng(1), trials=96, random_policy=False, rerank=True)
    print(f"reach rate: babble {r_rand:.2f} vs pilot {r_pilot:.2f} vs model re-ranked {r_rerank:.2f}; "
          f"forward model delta-cos {last.get('fwd_dcos', 0):.3f}; cos {last.get('fwd_cos', 0):.3f} (stay {last.get('fwd_cos_stay', 0):.3f})")
    # the mock is a nearly featureless field (most goal views are aliased), so the gate is relative:
    # the pilot must arrive several times as often as babble. Absolute skill is judged on SM64.
    assert max(r_pilot, r_rerank) >= max(0.06, 2.0 * r_rand), (r_rand, r_pilot, r_rerank)
