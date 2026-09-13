import numpy as np

HIST, MOVE = 50, 0.5


class Tracker:
    def __init__(self, cfg, R, C):
        self.temp, self.win, self.area_thr, self.lost_thr = (
            cfg["softmax_temp"],
            cfg["window"] // 2,
            cfg["area_thresh"],
            cfg["lost_thresh"],
        )
        self.lost_ticks, self.changed_ticks, self.ring = cfg["lost_ticks"], cfg["changed_ticks"], cfg["F_ring"]
        self.n, self.R, self.C = cfg["max_targets"] + cfg["max_hazards"], R, C
        self.rows, self.cols = np.repeat(np.arange(R), C), np.tile(np.arange(C), R)
        self.tpl, self.unit = np.zeros((self.n, 128), np.float32), np.zeros((self.n, 128), np.float32)
        self.active, self.exited = np.zeros(self.n, bool), np.zeros(self.n, bool)
        self.loc = np.full((self.n, 2), -1, np.int64)
        self.cx, self.cy, self.area = (np.zeros(self.n, np.float32) for _ in range(3))
        self.low = np.zeros(self.n, np.int64)
        self.lost, self.changed = np.zeros(self.n, np.uint8), np.zeros(self.n, np.uint8)
        self.last_dir = np.zeros((self.n, 4), np.float32)
        self.area_hist = np.zeros((self.n, HIST), np.float32)
        self.t = -1

    def clear(self, j):
        for a in (self.tpl, self.unit, self.cx, self.cy, self.area, self.low, self.lost, self.changed, self.last_dir):
            a[j] = 0
        self.active[j], self.exited[j], self.loc[j], self.area_hist[j] = False, False, -1, 0

    def clear_all(self):
        for j in range(self.n):
            self.clear(j)

    def _mean(self, F, m):
        return np.asarray(F, np.float32)[m].mean(0) if m.any() else np.zeros(128, np.float32)

    def template_from_box(self, F, box):
        y1, x1, y2, x2 = box
        ry, rx = (self.rows + 0.5) * 1000 / self.R, (self.cols + 0.5) * 1000 / self.C
        return self._mean(F, (ry >= y1) & (ry < y2) & (rx >= x1) & (rx < x2))

    def template_from_argmax(self, F, p):
        r, c = divmod(int(p), self.C)
        return self._mean(F, (np.abs(self.rows - r) <= 1) & (np.abs(self.cols - c) <= 1))

    def set(self, j, template, t_sent, F_at):
        self.clear(j)
        self.tpl[j], self.active[j] = template, True
        self.unit[j] = self.tpl[j] / max(float(np.linalg.norm(self.tpl[j])), 1e-6)
        for t in range(max(t_sent + 1, self.t - self.ring + 1), self.t + 1):
            self._step(j, self._norm(F_at(t)))

    def _norm(self, F):
        F = np.asarray(F, np.float32)
        return F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-6)

    def _step(self, j, Fn):
        sim = Fn @ self.unit[j]
        r0, c0 = self.loc[j]
        w = (
            slice(None)
            if r0 < 0
            else np.flatnonzero((np.abs(self.rows - r0) <= self.win) & (np.abs(self.cols - c0) <= self.win))
        )
        s = sim[w]
        h = np.exp(self.temp * (s - s.max()))
        h /= h.sum()
        cx, cy = float(h @ (self.cols[w] + 0.5)) / self.C, float(h @ (self.rows[w] + 0.5)) / self.R
        low = sim.max() < self.lost_thr
        if r0 >= 0 and not low:
            dx, dy = (cx - self.cx[j]) * self.C, (cy - self.cy[j]) * self.R
            if max(abs(dx), abs(dy)) >= MOVE:
                self.last_dir[j] = 0
                self.last_dir[j, int(np.argmax([-dy, dy, -dx, dx]))] = 1
        r0, c0 = min(int(cy * self.R), self.R - 1), min(int(cx * self.C), self.C - 1)
        self.loc[j], self.cx[j], self.cy[j] = (r0, c0), cx, cy
        edge = r0 in (0, self.R - 1) or c0 in (0, self.C - 1)
        if low:
            self.low[j] += 1
            self.exited[j] |= edge
        else:
            self.low[j], self.exited[j] = 0, edge
        self.lost[j] = self.low[j] >= self.lost_ticks
        self.changed[j] = self.low[j] >= self.changed_ticks and not self.exited[j]
        self.area[j] = (sim > self.area_thr).mean()
        self.area_hist[j, :-1], self.area_hist[j, -1] = self.area_hist[j, 1:], self.area[j]

    def update(self, F, t):
        self.t = t
        Fn = self._norm(F)
        for j in np.flatnonzero(self.active):
            self._step(j, Fn)
        tf = np.concatenate([np.stack([self.cx, self.cy, self.area, self.lost], 1), self.last_dir], 1)
        return self.tpl.astype(np.float16), tf.astype(np.float32), self.active.astype(np.uint8)
