import copy

import torch


def phi_target(tracked, cx, cy, area, area_weighted=False):
    center = 1 - ((cx - 0.5) ** 2 + (cy - 0.5) ** 2) ** 0.5 / 0.71
    if area_weighted:
        return tracked * area**0.5 * (0.5 + 0.5 * center)
    return tracked * (0.5 * area**0.5 + 0.5 * center)


class Version:
    def __init__(self, assessor, w):
        self.net = copy.deepcopy(assessor).eval().requires_grad_(False)
        self.w = w

    def state_dict(self):
        return self.net.state_dict()

    @torch.no_grad()
    def phi(self, f, goal_inputs, phi_target):
        return self.w * phi_target + (1 - self.w) * self.net.psi(f, goal_inputs)


def next_w(w, acc_pair, n_pairs, gate=0.70, min_pairs=100, step=0.1):
    return max(0.0, round(w - step, 6)) if acc_pair >= gate and n_pairs >= min_pairs else w
