import numpy as np

CACHE_SECONDS = 600


class CropCache:
    def __init__(self, table, hz):
        self.table, self.hz = table, hz
        self.ring, self.schema_t, self.is_bar = [None] * (CACHE_SECONDS * hz), -1, np.zeros(8, np.uint8)
        self.saved, self.seconds = {}, set()
        self.latest, self.bytes, self.missed, self.limited = -1, 0, 0, 0

    def set_schema(self, elements, schema_t):
        self.schema_t, self.is_bar = schema_t, np.zeros(8, np.uint8)
        self.is_bar[: len(elements)] = [e["type"] == "bar" for e in elements]

    def push(self, t, crops, mask):
        i, slots = t % len(self.ring), np.flatnonzero(mask)
        old = self.ring[i]
        if old is not None:
            self.bytes -= old[3].nbytes
        self.latest, self.ring[i] = t, None
        if len(slots):
            pixels = crops[slots].copy()
            self.ring[i] = (t, self.schema_t, slots, pixels, self.is_bar)
            self.bytes += pixels.nbytes

    def labels(self, rows):
        for r in rows:
            t, epoch = int(r["t"]), int(r["schema_t"])
            if t in self.saved:
                self.missed += self.saved[t] != epoch
                continue
            if t // self.hz in self.seconds:
                self.limited += 1
                continue
            item = self.ring[t % len(self.ring)]
            if item is None or item[:2] != (t, epoch) or self.latest - t >= len(self.ring):
                self.missed += 1
                continue
            _, _, slots, pixels, is_bar = item
            mask = np.zeros(8, np.uint8)
            mask[slots] = 1
            if not (mask & r["mask"]).any():
                self.missed += 1
                continue
            crops = np.zeros((8, 64, 64, 3), np.uint8)
            crops[slots] = pixels
            self.table.append(t=t, crops=crops, mask=mask, schema_t=epoch, is_bar=is_bar)
            self.saved[t] = epoch
            self.seconds.add(t // self.hz)

    def stats(self):
        return dict(bytes=self.bytes, saved=len(self.saved), missed=self.missed, limited=self.limited)
