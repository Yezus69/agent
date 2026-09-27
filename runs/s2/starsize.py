import glob, io, json, sys
import numpy as np, torch
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from PIL import Image
from couch.agent.signals import Eyes
from couch.agent.spot import Spot
S = np.array([1550., 1200., 300.])
eyes = Eyes("cuda", (240, 320), batch_size=64); star = Spot("runs/s2/spot/star_v1.pt")
rows = []
for run in sys.argv[1:]:
    for f in sorted(glob.glob(run + "/eval_trace/*.npz")):
        t = np.load(f); a = t["action"]; post = np.hypot(t["x"] - 260, t["z"] - 1920)
        rel = np.flatnonzero((a == 0x20001306) & (post < 250))
        ep = f.replace("\\", "/").replace("/eval_trace/", "/episodes/")
        if not len(rel) or not __import__("os").path.exists(ep): continue
        z = np.load(ep); ft = z["film_tick"]; off = 1 if ep.endswith("_00000.npz") else 0
        idx = [i for i in range(len(ft)) if rel[0] <= ft[i] - off < min(rel[0] + 900, len(t["x"]))]
        if not idx: continue
        F = np.stack([np.array(Image.open(io.BytesIO(z["film_jpg"][z["film_off"][i]:z["film_off"][i + 1]].tobytes())).convert("RGB")) for i in idx])
        for s in range(0, len(F), 64):
            with torch.no_grad():
                p, b, h = star(eyes(F[s:s + 64])[0])
            for j, (pp, bb, hh) in enumerate(zip(p.cpu().numpy(), b.cpu().numpy(), h.cpu().numpy())):
                k = ft[idx[s + j]] - off
                d = float(np.hypot(t["x"][k] - S[0], t["z"][k] - S[2])); cam = float(np.linalg.norm(t["cam"][k] - S))
                rows.append((float(pp), float(bb[0]), float(bb[1]), float(hh), d, cam, float(t["y"][k] - 768)))
R = np.array(rows); np.save("runs/s2/starsize.npy", R)
det = R[:, 0] >= star.thr
print("frames", len(R), "detected", det.sum())
D = R[det]
for lo, hi in ((0, 120), (120, 250), (250, 500), (500, 1000), (1000, 3000)):
    m = (D[:, 4] >= lo) & (D[:, 4] < hi)
    if m.sum(): print(f"true d [{lo},{hi}): n={m.sum():4d} box h px med {np.median(D[m,3]):5.1f} p10 {np.percentile(D[m,3],10):5.1f} p90 {np.percentile(D[m,3],90):5.1f}  cam dist med {np.median(D[m,5]):.0f}  screen v med {np.median(D[m,2]):.0f}")
print("corr(1/h, cam dist)", np.corrcoef(1 / np.maximum(D[:, 3], 1), D[:, 5])[0, 1].round(2), "corr(1/h, mario dist)", np.corrcoef(1 / np.maximum(D[:, 3], 1), D[:, 4])[0, 1].round(2))
