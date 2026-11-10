import sys

import cv2
import numpy as np


def draw(te, size=600, span=8200):
    img = np.full((size, size, 3), 30, np.uint8)
    te = te[te[:, 1] == te[0, 1]]
    to = lambda x, z: (int((x + span) / (2 * span) * size), int((z + span) / (2 * span) * size))
    n = len(te)
    for i in range(1, n):
        c = cv2.applyColorMap(np.uint8([[int(255 * i / n)]]), cv2.COLORMAP_TURBO)[0, 0].tolist()
        if te[i, 4] < -100:
            c = [255, 255, 255]
        cv2.line(img, to(te[i - 1, 3], te[i - 1, 5]), to(te[i, 3], te[i, 5]), c, 1)
    cv2.circle(img, to(te[0, 3], te[0, 5]), 5, (0, 255, 0), -1)
    cv2.circle(img, to(te[-1, 3], te[-1, 5]), 5, (0, 0, 255), -1)
    return img


if __name__ == "__main__":
    ims = [draw(np.load(f"{d}/telem.npy")) for d in sys.argv[2:]]
    for im, d in zip(ims, sys.argv[2:]):
        cv2.putText(im, d.split("/")[-1], (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.imwrite(sys.argv[1], np.concatenate(ims, 1))
