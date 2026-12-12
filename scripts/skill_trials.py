"""Fresh training visits, short randomized experiments and visual return models."""

from collections import deque
from itertools import product
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from couch.adapter.base import CELLS, STICK, stick_dir
from couch.brain.continuation import ContinuationArm
from couch.brain.skills import SkillArm, SkillNet, observe
from scripts.explore_landmarks import panel
from scripts.learn_skills import read, write

# Internal sentinel. These entries leave the learner's command untouched.
UNCHANGED = 255


def neutral(steps, count, buttons):
    pads = np.zeros((steps, count, 1 + len(buttons)), np.uint8)
    pads[:, :, 0] = STICK["center"]
    return pads


def directions():
    ring = [(np.arctan2(y, x), c) for c in range(CELLS) for x, y, r in [stick_dir(c)] if r == 2]
    return np.array([c for _, c in sorted(ring)])


def request_button(buttons, button, span, pairs, rng):
    """Try a press, a series of pulses and the unmodified policy in random order."""
    order = rng.permutation(3*pairs).reshape(3, pairs)
    pads = neutral(6*span, 3*pairs, buttons)
    pads[:, order[0], 0] = UNCHANGED
    col = buttons.index(button)+1
    pads[0, order[1], col] = 1
    pads[:3*span:2, order[2], col] = 1
    return pads, order


def response_test(intervention, span, rng, count=6):
    """Cross the action with independent, repeated probes of subsequent control."""
    order = rng.permutation(4*count).reshape(2, 2, count)
    pads = np.repeat(intervention[:, None], 4*count, axis=1)
    pads[:-2*span, order[1], 0] = UNCHANGED
    probes = rng.choice(directions(), count, replace=False)
    pads[-2*span:, :, 1:] = 0
    pads[-2*span:, order.ravel(), 0] = np.tile(probes, 4)
    return pads, order


def measure_response(frames, span, stride, order):
    """Cross-replicate covariance of visual changes explained by probe identity."""
    last = frames[-1, :, ::stride, ::stride].astype(np.int64)
    first = frames[-2*span-1, :, ::stride, ::stride].astype(np.int64)
    active, base = (last-first).reshape(len(last), -1)[order]
    _, n, dims = active.shape
    scale = n*n*dims*255**2

    def signal(x):
        # Keep tied permutations exactly tied, including common motion in every view.
        return n * (x[0]*x[1]).sum() - (x[0].sum(0)*x[1].sum(0)).sum()

    effect = signal(active) - signal(base)
    permutations = []
    for bits in product([False, True], repeat=active.shape[1]):
        swap = np.array(bits)[None, :, None]
        permutations.append(signal(np.where(swap, active, base)) - signal(np.where(swap, base, active)))
    return dict(effect=float(effect/scale), active=float(signal(active)/scale), baseline=float(signal(base)/scale),
                p=float(np.mean(np.asarray(permutations) >= effect)))


def fan(buttons, span, hold, count, rng, button=None):
    """Cover the full circle at even intervals. Include passive and unchanged controls."""
    ring = directions()
    if not 1 <= count <= len(ring):
        raise ValueError("the requested direction count exceeds the adapter ring")
    offset = rng.integers(len(ring))
    cells = np.roll(ring, offset)[np.arange(count) * len(ring) // count]
    pads = neutral(hold + span, count + 2, buttons)
    pads[:hold, :count, 0] = rng.permutation(cells)
    pads[:, -1, 0] = UNCHANGED
    if button is None:
        return pads
    col = 1 + buttons.index(button)
    pads[:span, :count//2, col] = 1
    pulses = neutral(len(pads), 2, buttons)
    pulses[:span, 0, col] = 1
    pulses[:2*span:2, 1, col] = 1
    return np.concatenate((pulses, pads), axis=1)


class Explorer:
    """A training-only extension of a known policy to provisional visual targets."""

    def __init__(self, checkpoint, game):
        self.links = []
        pack = torch.load(checkpoint, map_location="cpu", weights_only=True)
        policy = ContinuationArm if "after" in pack else SkillArm
        self.base = policy(checkpoint, game.BUTTONS, game.ACTION_MASK, "cpu")
        self.span, self.stride = self.base.span, self.base.stride
        for item in pack.get("approaches", []):
            net = SkillNet(*item["shape"])
            net.load_state_dict(item["weights"])
            self.links.append((net.eval(), item["goal"], item["commands"].numpy()))

    def set_task(self, goal):
        self.base.set_task(goal)

    def reset(self, n):
        self.base.reset(n)
        self.stage = np.zeros(n, int)

    @property
    def root_arrived(self):
        if isinstance(self.base, ContinuationArm) and self.base.code is not None:
            return self.base.arrived
        return self.base.motion_ready & (self.base.arrival > .5)

    @torch.inference_mode()
    def act(self, frames, first):
        self.stage[first] = 0
        previous = self.base.previous
        pads = self.base.act(frames, first)
        self.arrival = self.base.arrival.copy()
        self.motion_ready = self.base.motion_ready
        if not self.links or not self.motion_ready.any():
            return pads
        for k, (net, goal, commands) in enumerate(self.links):
            arrived = (self.stage == k) & self.motion_ready & (self.arrival > 0.5)
            self.stage[arrived] += 1
            selected = np.flatnonzero(self.stage == k+1)
            if not len(selected):
                continue
            logits, done = net(self.base.previous[selected], previous[selected], goal.expand(len(selected), -1))
            pads[np.ix_(selected, self.base.cols)] = commands[logits.argmax(1).numpy()]
            self.arrival[selected] = done.sigmoid().numpy()
        return pads


class Trial:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.meta = read(self.folder / "config.json")
        self.gate = np.array(self.meta["gate"])
        self.frames = np.load(self.folder / "clips.npy", mmap_mode="r")

    @property
    def probes(self):
        return np.load(self.folder / "probes.npy")

    def save_example(self, outcome):
        """The grader can use subsequent probes. The actor may not imitate them."""
        row = outcome["index"]
        if self.gate[row] < 0:
            raise ValueError("cannot learn a visit that never happened")
        stop = self.gate[row] + len(self.probes) - outcome.get("trim", 0)
        dest = self.folder / f"experience{row}"
        dest.mkdir(exist_ok=False)
        with np.load(self.folder / "experience.npz") as data:
            np.save(dest / "plans.npy", data["actions"][:stop, row:row+1])
            np.save(dest / "rgb.npy", data["frames"][:stop, row:row+1])
        return dict(path=str(dest), index=0, subsampled=True, source_row=row, trim=outcome.get("trim", 0))

    def learn_approach(self, checkpoint, row, path, seed, *, stop=None):
        """Learn which actions led to a promising view, including a visual stopping cue."""
        parent = torch.load(checkpoint, weights_only=True, map_location="cpu")
        stride = parent["skills"]["stride"]
        if stop is None:
            stop = len(self.frames) - 1
        if not 0 < stop < len(self.frames):
            raise ValueError("the target must be an observed effect of a movement")
        x = observe(self.frames[:stop+1, row], stride)
        start = self.gate[row]
        if start < 1:
            raise ValueError("missing approach")
        with np.load(self.folder / "experience.npz") as data:
            pre = observe(data["frames"][start-1:start, row], 1)
            cols = [0, *(1 + self.meta["buttons"].index(b) for b in parent["buttons"])]
            actions = data["actions"][start:start+len(x), row][:, cols]
        actions[-1] = 0
        actions[-1, 0] = STICK["center"]
        prev = torch.cat((pre, x[:-1]))
        vocab, y = torch.unique(torch.tensor(actions), return_inverse=True, dim=0)
        final = (x == x[-1]).all(1).flip(0).int().cumprod(0).flip(0).float()
        if final.all():
            raise ValueError("no distinct new view")
        weight = torch.where(final > 0, 1/final.sum(), 1/(1-final).sum())
        shape = (x.shape[1], len(vocab), 64)
        torch.manual_seed(seed)
        net = SkillNet(*shape)
        optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3)
        for _ in range(700):
            scores, done = net(x, prev, net.view(x[-1:]).expand(len(x), -1))
            error = F.cross_entropy(scores, y, reduction="none")
            arrival = F.binary_cross_entropy_with_logits(done, final, reduction="none")
            loss = ((error+arrival) * weight).sum()
            if (scores.argmax(1) == y).all() and ((done > 0) == final).all() and loss.item() < .03:
                break
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        item = dict(shape=shape, weights=net.state_dict(), goal=net.view(x[-1:]).detach(), commands=vocab)
        parent.setdefault("approaches", []).append(item)
        torch.save(parent, path)


def collect(game, checkpoint, goal, out, seed, gpu, budget, probes):
    """Use the controller until its own arrival prediction, then vary one short movement."""
    out.mkdir(parents=True, exist_ok=False)
    actor = Explorer(checkpoint, game)
    actor.set_task(goal)
    h, n, size = probes.shape
    actor.reset(n)
    span = actor.span
    start, gate = np.full(n, -1), np.full(n, -1)
    handoff = np.full(n, -1)
    root = np.full(n, -1)
    logs = deque(maxlen=span)
    np.save(out / "probes.npy", probes)
    env = game.fleet(n, out / "sims", seed, gpus=(gpu,), shards=1)
    try:
        frames = env.initial_frames()
        reduced = (budget + span, n, *frames[:, ::actor.stride, ::actor.stride].shape[1:])
        history = np.zeros(reduced, np.uint8)
        actions = np.zeros((budget+span, n, size), np.uint8)
        clips = np.lib.format.open_memmap(out / "clips.npy", "w+", np.uint8, (h+1, *frames.shape))
        for t in range(budget):
            if t and env.dones().any():
                raise RuntimeError("unexpected process restart during training")
            commands = actor.act(frames, np.full(n, t == 0))
            entering = (start < 0) & actor.motion_ready
            start[entering] = t
            if entering.any():
                history[:span, entering] = np.stack([v[entering] for v, _ in logs])
                actions[:span, entering] = np.stack([a[entering] for _, a in logs])
            active = np.flatnonzero(start >= 0)
            reached = (root < 0) & actor.root_arrived
            root[reached] = t - start[reached] + span
            if actor.links:
                switch = (actor.stage == len(actor.links)) & (handoff < 0)
                handoff[switch] = t - start[switch] + span
            gate[(gate < 0) & actor.motion_ready & (actor.arrival > .5)] = t
            age = t-gate
            rows = np.flatnonzero((gate >= 0) & (age <= h))
            if len(rows):
                clips[age[rows], rows] = frames[rows]
                rows = rows[age[rows] < h]
                apply = rows[probes[age[rows], rows, 0] != UNCHANGED]
                commands[apply] = probes[age[apply], apply]
            current = frames[:, ::actor.stride, ::actor.stride].copy()
            history[t-start[active]+span, active] = current[active]
            actions[t-start[active]+span, active] = commands[active]
            logs.append((current, commands.copy()))
            frames = env.step(commands)
            if (gate >= 0).all() and (age >= h).all():
                break
        clips.flush()
    finally:
        env.close()
    gate = np.where((gate >= 0) & (age >= h), gate-start+span, -1)
    np.savez_compressed(out / "experience.npz", frames=history[:t+1+span], actions=actions[:t+1+span])
    meta = dict(task=goal, seed=seed, bodies=n, buttons=game.BUTTONS, starts=start.tolist(), gate=gate.tolist(),
                handoff=handoff.tolist(), root_arrived=root.tolist(),
                duration=np.where(start >= 0, t+1-start+span, 0).tolist(),
                cost=(t+1)*n, stride=actor.stride, net=str(checkpoint))
    write(out / "config.json", meta)
    Image.fromarray(panel(clips[-1])).save(out / "finish.jpg", quality=95)
    return Trial(out)


def compare(game, before, after, parent, target, out, seed, gpu, budget, pairs, start, stop):
    """Independently play both frozen policies, with no exploratory overrides."""
    out.mkdir(parents=True, exist_ok=False)
    n = 2*pairs
    order = np.random.default_rng(seed).permutation(n).reshape(2, pairs)
    treatment = np.zeros(n, bool)
    treatment[order[0]] = True
    actors = [SkillArm(path, game.BUTTONS, game.ACTION_MASK, "cpu") for path in (after, before)]
    for actor, goal in zip(actors, (target, parent), strict=True):
        actor.set_task(goal)
        actor.reset(n)
    begins = np.full(n, -1)
    env = game.fleet(n, out / "sims", seed, gpus=(gpu,), shards=1)
    commands = []
    try:
        frames = env.initial_frames()
        shape = (stop-start, *frames.shape)
        clips = np.lib.format.open_memmap(out / "clips.npy", "w+", np.uint8, shape)
        for t in range(budget):
            if t and env.dones().any():
                raise RuntimeError("unexpected process restart during verification")
            a, b = (actor.act(frames, np.full(n, t == 0)) for actor in actors)
            pads = np.where(treatment[:, None], a, b)
            commands.append(pads)
            ready = np.where(treatment, actors[0].motion_ready, actors[1].motion_ready)
            begins[(begins < 0) & ready] = t
            age = t-begins
            i = np.flatnonzero((begins >= 0) & (age >= start) & (age < stop))
            clips[age[i]-start, i] = frames[i]
            frames = env.step(pads)
            if (begins >= 0).all() and age.min() >= stop-1:
                break
        clips.flush()
    finally:
        env.close()
    reached = (begins >= 0) & (age >= stop-1)
    meta = dict(task=target, baseline=parent, seed=seed, bodies=n, starts=begins.tolist(), cost=len(commands)*n,
                order=order.tolist(), window=[start, stop], gate=np.where(reached, start, -1).tolist())
    np.save(out / "pads.npy", commands)
    write(out / "config.json", meta)
    Image.fromarray(panel(clips[-1])).save(out / "finish.jpg", quality=95)
    return Trial(out), order
