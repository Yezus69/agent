import json, sys, time
sys.path.insert(0, "C:/Users/Asav/AppData/Local/Temp/claude/C--Users-Asav-source-repos-agent/504c0e39-59ad-4414-b872-43a1f3570a95/scratchpad")
import cv2, numpy as np
from pathlib import Path
from trackeval import project, decode, W, H
root = Path("C:/Users/Asav/source/repos/agent/runs/s1/ev/r5a")
rows = json.loads(Path(sys.argv[1]).read_text())
presets = {"ultrafast": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST, "fast": cv2.DISOPTICAL_FLOW_PRESET_FAST, "medium": cv2.DISOPTICAL_FLOW_PRESET_MEDIUM}
res = {k: [[], [], []] for k in presets}
tm = {k: [] for k in presets}
cache = {}
for r in rows:
    e = cache.setdefault(r["ep"], np.load(root / "episodes" / r["ep"]))
    tr = np.load(root / "eval_trace" / r["ep"])
    t, k = r["t"], r["k"]; s = t - k
    P = np.array([tr["x"][t], tr["y"][t], tr["z"][t]], float)[None].repeat(k + 1, 0)
    uv, z = project(P, tr["cam"][s:t + 1].astype(float), tr["focus"][s:t + 1].astype(float))
    fr = decode(e["film_jpg"], e["film_off"], range(s, t + 1))
    g = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in fr]
    for name, pr in presets.items():
        dis = cv2.DISOpticalFlow_create(pr)
        pos = uv[0].copy(); out = [pos.copy()]
        for j in range(1, len(g)):
            t0 = time.perf_counter(); fl = dis.calc(g[j - 1], g[j], None); tm[name].append(time.perf_counter() - t0)
            x, y = int(np.clip(pos[0], 0, W - 1)), int(np.clip(pos[1], 0, H - 1))
            pos = pos + fl[y, x]; out.append(pos.copy())
        out = np.array(out); err = np.linalg.norm(out - uv, axis=1)
        ok = (uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H) & (z > 0)
        for jj, j in enumerate((min(5, k), k // 2, k)):
            if ok[j]: res[name][jj].append(err[j])
for name in presets:
    print(name, "ms", round(1000 * np.median(tm[name]), 1), [(lab, round(float(np.median(v)), 1), round(float(np.percentile(v, 75)), 1), len(v)) for lab, v in zip(("5", "k/2", "k"), res[name])])
