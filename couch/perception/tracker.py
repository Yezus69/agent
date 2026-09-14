import cv2
import numpy as np

HIST = 50


def matching_scale(scale):
    scale = np.asarray(scale, np.float32)
    if scale.shape != (128,) or not np.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError("Tracker matching scale must have 128 positive finite coordinates")
    return scale


class Tracker:
    def __init__(self, cfg, R, C):
        self.cfg, self.R, self.C, self.t = cfg, R, C, -1
        n = cfg["max_targets"] + cfg["max_hazards"]
        self.rows, self.cols = np.indices((R, C)).reshape(2, -1)
        self.tpl, self.unit = np.zeros((2, n, 128), np.float32)
        self.values, self.streaks, self.status = (
            np.zeros((4, n), np.float32),
            np.zeros((2, n), np.int64),
            np.zeros((4, n), bool),
        )
        self.cx, self.cy, self.area, self.conf = self.values
        self.low, self.absent = self.streaks
        self.active, self.lost, self.changed, self.reacquired = self.status
        self.last_dir, self.area_hist = np.zeros((n, 4), np.float32), np.zeros((n, HIST), np.float32)
        self.counts = np.zeros(4, np.int64)
        self.scale = matching_scale(cfg.get("matching_scale", np.ones(128, np.float32)))

    def set_scale(self, scale):
        self.scale = matching_scale(scale).copy()
        for j in np.flatnonzero(self.active):
            scaled = self.tpl[j] * self.scale
            self.unit[j] = scaled / max(float(np.linalg.norm(scaled)), 1e-6)

    def clear(self, j):
        for a in (self.tpl, self.unit, self.last_dir, self.area_hist):
            a[j] = 0
        for a in (self.values, self.streaks, self.status):
            a[:, j] = 0

    def clear_all(self):
        self.clear(slice(None))

    def set(self, j, template, center, t_sent, F_at):
        self.clear(j)
        self.tpl[j], self.active[j] = template, True
        scaled = self.tpl[j] * self.scale
        self.unit[j] = scaled / max(float(np.linalg.norm(scaled)), 1e-6)
        self.cx[j], self.cy[j] = center
        self._edge(j)
        self.lost[j] = t_sent < self.t - self.cfg["F_ring"]
        for t in range(max(t_sent + 1, self.t - self.cfg["F_ring"] + 1), self.t + 1):
            self._step(j, self._norm(F_at(t)))

    def _norm(self, F):
        F = np.asarray(F, np.float32) * self.scale
        return F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-6)

    def _window(self, r, c, width):
        return (np.abs(self.rows - r) <= width // 2) & (np.abs(self.cols - c) <= width // 2)

    def _edge(self, j):
        edges = [self.cy[j] * self.R, (1 - self.cy[j]) * self.R, self.cx[j] * self.C, (1 - self.cx[j]) * self.C]
        self.last_dir[j] = 0
        self.last_dir[j, np.argmin(edges)] = min(edges) <= self.cfg["edge_patches"]

    def _step(self, j, Fn):
        cfg, sim = self.cfg, Fn @ self.unit[j]
        r, c = min(int(self.cy[j] * self.R), self.R - 1), min(int(self.cx[j] * self.C), self.C - 1)
        w = self._window(r, c, cfg["window"])
        self.conf[j] = sim[w].max()
        self.low[j] = self.low[j] + 1 if self.conf[j] < cfg["lost_thresh"] else 0
        self.lost[j] |= self.low[j] >= cfg["lost_ticks"]
        self.reacquired[j] = False
        if self.lost[j]:
            g, rc = int(sim.argmax()), cfg["reacquire"]
            outside = ~self._window(*divmod(g, self.C), rc["neighbourhood"])
            if sim[g] >= rc["min_sim"] and sim[outside].max(initial=-1) < sim[g] - rc["margin"]:
                w = self._window(*divmod(g, self.C), cfg["window"])
                self.lost[j], self.low[j], self.reacquired[j], self.conf[j] = False, 0, True, sim[g]
        p = np.flatnonzero(w)[sim[w].argmax()]
        if self.reacquired[j]:
            self.cx[j], self.cy[j] = (g % self.C + 0.5) / self.C, (g // self.C + 0.5) / self.R
        elif not self.lost[j]:
            heat = np.exp(cfg["softmax_temp"] * (sim[w] - self.conf[j]))
            heat /= heat.sum()
            self.cx[j], self.cy[j] = heat @ (self.cols[w] + 0.5) / self.C, heat @ (self.rows[w] + 0.5) / self.R
        if not self.lost[j] and self.conf[j] >= cfg["lost_thresh"]:
            self._edge(j)
        missing = self.conf[j] < cfg["lost_thresh"] and not self.last_dir[j].any()
        self.absent[j] = self.absent[j] + 1 if missing and sim.max() < cfg["changed_global_max_below"] else 0
        self.changed[j] = self.absent[j] >= cfg["changed_ticks"]
        _, labels = cv2.connectedComponents(
            (sim > cfg["area_thresh"]).reshape(self.R, self.C).astype(np.uint8), connectivity=4
        )
        component = labels.ravel()[p]
        self.area[j] = (labels == component).mean() if component else 0
        self.area_hist[j, :-1], self.area_hist[j, -1] = self.area_hist[j, 1:], self.area[j]

    def update(self, F, t):
        self.t, Fn = t, self._norm(F)
        for j in np.flatnonzero(self.active):
            self._step(j, Fn)
            self.counts += [1, self.lost[j], self.changed[j], self.reacquired[j]]
        tf = np.concatenate([np.stack([self.cx, self.cy, self.area, self.lost], 1), self.last_dir], 1)
        return self.tpl.astype(np.float16), tf.astype(np.float32), self.active.astype(np.uint8)
