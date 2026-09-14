import cv2
import numpy as np

from couch.configs import load

CFG = load()["perception"]["hud"]
PX, MAX = CFG["crop_px"], CFG["max_elements"]
PIX_DIFF, STABLE_FRAC = 32, 0.02
STABLE_AGE, GLYPH_AGE = CFG["change_detector"]["confirm_ticks"], CFG["change_detector"]["mask_ticks"]


def crops(rgb, boxes):
    H, W = rgb.shape[:2]
    out, mask = np.zeros((MAX, PX, PX, 3), np.uint8), np.zeros(MAX, np.uint8)
    for i, (y1, x1, y2, x2) in enumerate(boxes[:MAX]):
        ya, yb = (int(round(np.clip(v, 0, 1000) * H / 1000)) for v in (y1, y2))
        xa, xb = (int(round(np.clip(v, 0, 1000) * W / 1000)) for v in (x1, x2))
        if yb <= ya or xb <= xa:
            continue
        patch = rgb[ya:yb, xa:xb]
        s = PX / max(yb - ya, xb - xa)
        nh, nw = max(1, round((yb - ya) * s)), max(1, round((xb - xa) * s))
        r = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        oy, ox = (PX - nh) // 2, (PX - nw) // 2
        out[i, oy : oy + nh, ox : ox + nw] = r
        mask[i] = 1
    return out, mask


class Change:
    def __init__(self):
        self.ref = self.prev = self.age = self.stable = self.glyph = None
        self.t = 0

    def rereference(self, cur, slots):
        if self.ref is not None:
            self.ref[slots], self.prev[slots], self.age[slots] = cur[slots], cur[slots], 0

    def __call__(self, cur, mask, t=None):
        t = self.t + 1 if t is None else t
        dt, self.t = max(1, t - self.t), t
        if self.prev is None:
            self.ref, self.prev = cur.copy(), cur.copy()
            self.age, self.stable = (np.zeros(cur.shape[:3], np.int32) for _ in range(2))
            return np.zeros(len(cur), bool)
        moved = np.abs(cur.astype(np.int16) - self.prev.astype(np.int16)).max(-1) > PIX_DIFF
        self.age, self.prev = np.where(moved, 1, self.age + dt), cur.copy()
        diff = np.abs(cur.astype(np.int16) - self.ref.astype(np.int16)).max(-1) > PIX_DIFF
        if self.glyph is None:
            self.stable = np.where(diff, 0, self.stable + dt)
            if self.stable.max() < GLYPH_AGE:
                return np.zeros(len(cur), bool)
            self.glyph = self.stable >= GLYPH_AGE
        n = self.glyph.sum((1, 2)).clip(min=1)
        return ((diff & (self.age >= STABLE_AGE) & self.glyph).sum((1, 2)) > STABLE_FRAC * n) & (mask > 0)


class HudSource:
    def __init__(self, cfg_source, tick_hz):
        self.stale, self.debounce = cfg_source["label_stale_s"] * tick_hz, cfg_source["debounce_s"] * tick_hz
        self.ent_max, self.stable, self.drop = (
            cfg_source["head_entropy_max"],
            cfg_source["head_stable_reads"],
            cfg_source["epoch_drop_frac"],
        )
        self.elements = []
        self.epoch = np.zeros(MAX, np.int32)
        self.label_t = np.full(MAX, -1, np.int64)
        self.chain = [[[], []] for _ in range(MAX)]
        self.pending = [None] * MAX

    def schema(self, elements):
        new = list(elements)[:MAX]
        for i in range(MAX):
            e = new[i] if i < len(new) else {}
            old = self.elements[i] if i < len(self.elements) else {}
            if (e.get("name"), e.get("type")) != (old.get("name"), old.get("type")):
                self.epoch[i], self.label_t[i], self.chain[i], self.pending[i] = 0, -1, [[], []], None
        self.elements = new

    @property
    def names(self):
        return [e["name"] for e in self.elements]

    def _read(self, t, slot, value, source):
        chain, counter = self.chain[slot][source], self.elements[slot]["type"] in ("counter", "timer")
        if chain and value == chain[-1][1]:
            return
        if len(chain) >= 2 and value == chain[-2][1] and t - chain[-1][0] < self.debounce:
            self.epoch[slot] -= chain.pop()[3]
            return
        bump = int(counter and bool(chain) and (value == 0 or value <= (1 - self.drop) * chain[-1][1]))
        self.epoch[slot] += bump
        chain.append((t, value, int(self.epoch[slot]), bump))

    def label(self, t, slot, value):
        if value is None or t < self.label_t[slot]:
            return
        self.label_t[slot] = t
        self._read(t, slot, float(value), 0)

    def head(self, t, slot, value, entropy):
        if entropy >= self.ent_max:
            self.pending[slot] = None
            return
        p = self.pending[slot]
        self.pending[slot] = (value, p[1] + 1) if p is not None and p[0] == value else (value, 1)
        if self.pending[slot][1] >= self.stable:
            self._read(t, slot, float(value), 1)

    def source(self, slot, t):
        if self.label_t[slot] >= 0 and t - self.label_t[slot] < self.stale and self.chain[slot][0]:
            return 0
        return 1 if self.chain[slot][1] else -1

    def current(self, t):
        vals, mask, src = np.zeros(MAX, np.float32), np.zeros(MAX, np.uint8), np.zeros(MAX, np.uint8)
        for i in range(len(self.elements)):
            s = self.source(i, t)
            if s >= 0:
                vals[i], mask[i], src[i] = self.chain[i][s][-1][1], 1, s
        return vals, mask, src

    def deltas(self, slot, t0, t1):
        s = self.source(slot, t1)
        if s < 0:
            return 0
        reads = [(t, v) for t, v, ep, _ in self.chain[slot][s] if ep == self.epoch[slot]]
        return int(
            round(sum(max(0.0, b[1] - a[1]) for a, b in zip(reads, reads[1:], strict=False) if t0 <= b[0] <= t1))
        )
