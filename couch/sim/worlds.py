import math

import torch

from couch.sim.proc3d import Proc3DEnv
from couch.sim.proc3d_world import IDX, PARAMS, Draws, default_params

LABEL = "proc3d-v2"
EP_LO, EP_HI = PARAMS[IDX["ep_len"]][1:3]
# the seven symmetries of the square other than the identity: (stick rotation in degrees, mirror)
QUARTER = ((90.0, 0.0), (180.0, 0.0), (-90.0, 0.0), (0.0, 1.0), (90.0, 1.0), (180.0, 1.0), (-90.0, 1.0))
BAND = 10.0  # rotations within BAND degrees of 45, 135, 225, 315 are kept out of training: the "diagonal" class only
BINDINGS = ("canonical", "family", "random", "diagonal")


def mixture(spec):
    # "w:lo-hi,...": w is the share of ticks spent in lives of lo..hi ticks, so a life is drawn with weight w / mean length
    parts = [(float(w), *map(int, r.split("-"))) for w, r in (p.split(":") for p in spec.split(","))]
    p = torch.tensor([w / ((lo + hi) / 2) for w, lo, hi in parts], dtype=torch.float64)
    return (p / p.sum()).cumsum(0), torch.tensor([lo for _, lo, _ in parts]), torch.tensor([hi for _, _, hi in parts])


def rotation(u, diagonal):
    # u uniform in [0, 1) onto the circle without the four bands (or onto the bands only), degrees in [-180, 180)
    k = (u * 4).floor().clamp(max=3)
    f = 2 * (u * 4 - k) - 1
    a = 45 + 90 * k + f * BAND if diagonal else 90 * k + f * (45 - BAND)
    return (a + 180) % 360 - 180


class Worlds:
    # every world parameter is the sim's own uniform draw from the world's seed, except the lifetime (the crib mixture) and
    # the stick's secret binding: canonical | family (1/2 canonical, 1/4 QUARTER, 1/4 random) | random (uniform over the
    # circle outside the bands, mirror as the sim draws it) | diagonal (inside the bands only; held out from training)
    def __init__(self, n, device, seed, bindings, episodes, hw, n_buttons):
        assert bindings in BINDINGS
        self.dev, self.seed, self.bindings, self.label = torch.device(device), int(seed), bindings, LABEL
        self.cum, self.lo, self.hi = (t.to(self.dev) for t in mixture(episodes))
        assert int(self.lo.min()) >= EP_LO and int(self.hi.max()) <= EP_HI
        self.count = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.quarter = torch.tensor(QUARTER, device=self.dev)
        self.env = Proc3DEnv(n_envs=n, hw=(hw * 3 // 4, hw), device=str(self.dev), n_buttons=n_buttons, seed=seed, sampler=self.sample)

    def sample(self, ii):
        seeds = self.seed * 4294967296 + ii * 1048576 + self.count[ii]
        self.count[ii] += 1
        p = default_params(seeds)
        u = Draws(seeds, stream=0x9B07)(4)
        k = (u[:, :1].double() >= self.cum[None, :-1]).sum(1)
        life = torch.minimum(self.lo[k] + (u[:, 1] * (self.hi[k] - self.lo[k] + 1)).long(), self.hi[k])
        p[:, IDX["ep_len"]] = (life.double() / EP_LO).log().float() / math.log(EP_HI / EP_LO)
        b = self.bindings
        cls = torch.full_like(k, BINDINGS.index(b))
        if b == "family":
            cls = torch.where(u[:, 2] < 0.5, 0, torch.where(u[:, 2] < 0.75, 1, 2))
        q = self.quarter[(u[:, 3] * len(QUARTER)).long().clamp(max=len(QUARTER) - 1)]
        rot = torch.where(cls == 1, q[:, 0], torch.where(cls >= 2, rotation(p[:, IDX["stick_rot"]], b == "diagonal"), 0.0))
        p[:, IDX["stick_rot"]] = (rot + 180.0) / 360.0
        p[:, IDX["mirror"]] = torch.where(cls == 1, q[:, 1], torch.where(cls >= 2, p[:, IDX["mirror"]], 0.0))
        return p, seeds

    def reset(self):
        return self.env.reset()

    def step(self, pad):
        return self.env.step(pad)


def make(n, device, seed, bindings="family", episodes="0.75:48-96,0.25:256-640", hw=256, n_buttons=9):
    return Worlds(n, device, seed, bindings, episodes, hw, n_buttons)
