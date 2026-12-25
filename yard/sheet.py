"""What a mind is shown: one sheet with the picture the child sees now, and under it, small, what it last saw to its left, behind it and to its right. The child knows by itself how it turned and walked since. A spot may be pointed at in any of the four."""
import math
from collections import deque

import cv2
import numpy as np

WIDE, HIGH, BIG = 640, 640, 480  # dots of the sheet, and of the big picture's height
STEP, SMALL = 214, (212, 159)
AT = -math.pi / 2, math.pi, math.pi / 2  # where the three small ones lie: radians to the right
LONG, EVERY = 145, 5  # so many ticks back the body can still say where a spot lies (yard/player.py BACK); one picture in so many is kept

turned = lambda a: (a + math.pi) % (2 * math.pi) - math.pi


class Sheet:
    def __init__(self, t, rgb, parts=(None, None, None)):
        """t: the player's tick. parts: what is under the big picture, each (tick, small picture, place, which way it looked, whatever was kept with it) or None"""
        self.t, self.rgb, self.parts = t, rgb, parts

    def picture(self):
        out = np.zeros((HIGH, WIDE, 3), np.uint8)
        out[:BIG] = self.rgb if self.rgb.shape[0] == BIG else cv2.resize(self.rgb, (WIDE, BIG), interpolation=cv2.INTER_CUBIC)
        for k, p in enumerate(self.parts):
            if p:
                out[HIGH - SMALL[1] :, STEP * k : STEP * k + SMALL[0]] = p[1]
        return out

    def place(self, k, u, v):
        """A spot of one of the pictures (k None: the big one), in shares of it -> in shares of the sheet"""
        return (u, v * BIG / HIGH) if k is None else ((STEP * k + SMALL[0] * u) / WIDE, (HIGH - SMALL[1] * (1 - v)) / HIGH)

    def find(self, x, y):
        """The other way round -> k, u, v"""
        k, cut = min(2, int(x * WIDE // STEP)), lambda a: min(0.999, max(0.0, a))
        if y * HIGH <= BIG or not self.parts[k]:
            return None, cut(x), cut(y * HIGH / BIG)
        return k, cut((x * WIDE - STEP * k) / SMALL[0]), cut(1 - (1 - y) * HIGH / SMALL[1])

    def tick(self, k):
        return self.t if k is None else self.parts[k][0]


class Around:
    """What one body saw in the last seconds"""

    def __init__(self):
        self.kept = deque(maxlen=LONG // EVERY)

    def keep(self, t, rgb, way, yaw, more=None):
        if t % EVERY == 0:
            self.kept.append((t, cv2.resize(rgb, SMALL, interpolation=cv2.INTER_AREA), np.array(way), float(yaw), more))

    def sheet(self, t, rgb, way, yaw, flip=1):
        """way, yaw: how the body feels it has gone and turned (to the left) in this life; flip: -1 if it lives behind the looking-glass"""
        cost, best = [9.0] * 3, [None] * 3
        for e in self.kept:
            far, side = float(np.linalg.norm((way - e[2])[:2])), turned((yaw - e[3]) * flip)
            for k, at in enumerate(AT):
                off = abs(turned(side - at))
                if off < 1.0 and far < 8 and 0 < t - e[0] < LONG and (c := off + far / 8 + (t - e[0]) / LONG) < cost[k]:
                    cost[k], best[k] = c, e
        return Sheet(t, rgb, best)
