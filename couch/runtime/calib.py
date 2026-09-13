from collections import deque

import numpy as np
import torch

from couch.perception.encoder import PCA, prep

MAP_CALIB_S = 90  # 6.1: tau thresholds from cos(desc_t, desc_{t-10}) over t = 60..150 s


class Calibration:
    def __init__(self, cfg_perception, tick_hz):
        p, self.long_side = cfg_perception["pca"], cfg_perception["long_side"]
        self.dims = p["patch_dim"], p["cls_dim"], p["desc_mean_dim"], p["whiten_floor"]
        self.frames, self.descs, self.cos = [], deque(maxlen=tick_hz), []

    def push(self, frames):
        self.frames += frames
        del frames[:]

    def fit(self, encoder, device):
        X, cls = [], []
        for i in range(0, len(self.frames), 64):
            x, c = encoder(prep(np.stack(self.frames[i : i + 64]), device, self.long_side))
            X.append(x)
            cls.append(c)
        self.frames = []
        return PCA().fit(torch.cat(X), torch.cat(cls), *self.dims)

    def push_cos(self, desc, moving):
        desc = np.asarray(desc, np.float32)
        if moving and len(self.descs) == self.descs.maxlen:
            self.cos.append(float(desc @ self.descs[0]))
        self.descs.append(desc)

    @property
    def samples(self):
        return np.array(self.cos, np.float32)
