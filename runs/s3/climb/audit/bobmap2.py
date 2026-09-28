import cv2
import numpy as np
z = np.load("runs/s3/climb/audit/bobmap.npz")
lo, cnt, S = z["lo"], z["cnt"], int(z["S"])
n = lo.shape[0]
img = np.zeros((n, n, 3), np.uint8)
bands = [(-9999, -150, (128, 0, 128)), (-150, 60, (140, 60, 0)), (60, 200, (255, 120, 0)), (200, 400, (0, 200, 255)), (400, 700, (0, 255, 0)), (700, 900, (0, 140, 255)), (900, 1300, (0, 0, 255)), (1300, 9999, (255, 255, 255))]
for a, b, c in bands:
    m = np.isfinite(lo) & (lo >= a) & (lo < b) & (cnt >= 3)
    img[m] = c
img = cv2.resize(img.transpose(1, 0, 2).copy(), (n * 5, n * 5), interpolation=cv2.INTER_NEAREST)
P = {"spawn": (-6558, 6464), "post": (260, 1920), "gate": (1456, 446), "elev": (1612, 4611), "brA": (-983, 5666), "brB": (-1931, 1397)}
for name, (x, zz) in P.items():
    u, w = int((x + 8192) / S * 5), int((zz + 8192) / S * 5)
    cv2.circle(img, (u, w), 8, (255, 255, 255), 2)
    cv2.putText(img, name, (u + 10, w), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
y0 = 20
for a, b, c in bands:
    cv2.rectangle(img, (620, y0), (640, y0 + 15), c, -1)
    cv2.putText(img, f"{a}..{b}", (645, y0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    y0 += 20
cv2.imwrite("runs/s3/climb/audit/bobmap2.png", img)
