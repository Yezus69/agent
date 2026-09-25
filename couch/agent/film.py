from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


def jpegs(z, idx=None, film=True):
    off, jp = (z["film_off"], z["film_jpg"]) if film else (z["off"], z["jpg"])
    with ThreadPoolExecutor(12) as ex:
        return np.stack(list(ex.map(lambda i: cv2.imdecode(jp[off[i]:off[i + 1]], cv2.IMREAD_COLOR)[..., ::-1], range(len(off) - 1) if idx is None else idx)))


def segments(bright):
    cut = (bright < 20) | (bright > 235)
    return np.cumsum(cut) * 2 + cut
