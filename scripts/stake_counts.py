import numpy as np, sys, glob
G = 0x0080023C
fs = sorted(glob.glob(sys.argv[1] + "/telem/t*.npz"))
n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
for part in np.array_split(np.arange(len(fs)), n):
    c = dict(bh=0.0, s300=0.0, top=0.0, gp_any=0, gp300=0, s1000=0.0)
    for i in part:
        z = np.load(fs[i]); lv, pos, act = z["level"], z["pos"], z["action"]
        dp = np.hypot(pos[..., 0] - 260, pos[..., 2] - 1920)
        b = lv == 9
        c["bh"] += lv.size * 0.1 / 3600
        c["s300"] += (b & (dp < 300)).sum() * 0.1
        c["s1000"] += (b & (dp < 1000)).sum() * 0.1
        c["top"] += (b & (dp < 60) & (pos[..., 1] > 950)).sum() * 0.1
        new = np.r_[np.ones((1, act.shape[1]), bool), act[:-1] != G] & (act == G) & b
        c["gp_any"] += int(new.sum()); c["gp300"] += int((new & (dp < 300)).sum())
    print(f"files {part[0]}-{part[-1]}: body-h {c['bh']:.1f}  s/bh <1000 {c['s1000']/c['bh']:.1f}  <300 {c['s300']/c['bh']:.2f}  on stake top {c['top']:.1f} s  ground-pound landings: course {c['gp_any']}, within 300 {c['gp300']}")
