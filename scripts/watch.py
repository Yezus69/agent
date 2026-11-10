import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from climb_read import EAST, HOLD, SUMMIT, telemetry

KEYS = ("step", "minutes", "updates_per_s", "played", "taped", "pad_nll", "actor_ent", "adv_abs", "bonus", "bonus_sd", "ret_int", "v_int", "ret_ext", "r_ext", "v_ext", "rec", "dyn", "rew", "cont", "grad_model", "grad_actor", "grad_critic")


def rows(path):
    out = []
    for l in open(path, errors="ignore") if Path(path).exists() else ():
        if l.startswith("{"):
            try:
                out.append(json.loads(l))
            except Exception:
                pass
    return out


def moved(run, win=20):
    D = telemetry(run)
    lv, pos, st = D["level"], D["pos"], D["stars"]
    T, B = lv.shape
    ground = (D["action"] & 0x800) == 0
    c = (lv == 9) & (np.abs(pos[..., 0]) + np.abs(pos[..., 2]) > 0)
    dh = np.hypot(pos[..., 0] - SUMMIT[0], pos[..., 2] - SUMMIT[2])
    yg, last = np.zeros((T, B), np.float32), np.zeros(B, np.float32)
    for t in range(T):
        last = np.where(c[t], np.where(ground[t], pos[t, :, 1], last), 0.0)
        yg[t] = last
    path = np.zeros((T, B), np.float32)
    if T >= HOLD:
        path[HOLD - 1:] = np.lib.stride_tricks.sliding_window_view(np.where(c & (dh < 5000) & (pos[..., 0] < EAST), yg, 0.0), HOLD, axis=0).min(-1)
    out = []
    for a in range(0, T, win * 600):
        s = slice(a, min(T, a + win * 600))
        same = lv[s][300:] == lv[s][:-300]
        net = np.linalg.norm(pos[s][300:] - pos[s][:-300], axis=-1)[same] if len(lv[s]) > 300 else np.zeros(0)
        ids, n = np.unique(lv[s], return_counts=True)
        out.append({"from_min": a // 600, "body_h": round(lv[s].size / 36000, 1), "levels": {int(i): round(float(k / lv[s].size), 3) for i, k in zip(ids, n)}, "net_travel_30s_median": int(np.median(net)) if len(net) else None,
                    "net_travel_30s_q90": int(np.quantile(net, 0.9)) if len(net) else None, "course_share": round(float(c[s].mean()), 4), "path_held_max": int(path[s].max()), "path_ticks_above_1400": int((path[s] > 1400).sum()),
                    "stars_true": int((st[s][1:] > st[s][:-1]).sum())})
    return out


if __name__ == "__main__":
    run = Path(sys.argv[1])
    for r in rows(run / "learn.log")[-int(sys.argv[2]) if len(sys.argv) > 2 else -3:]:
        if "step" in r:
            print("learner", {k: r[k] for k in KEYS if k in r}, r.get("replay", ""))
    for log in sorted(run.glob("a*.log")):
        r = [x for x in rows(log) if "tick" in x]
        if r:
            tot = {k: sum(x[k] for x in r) for k in ("death", "coin", "star", "stuck")}
            print(log.stem, {k: r[-1][k] for k in ("minutes", "tick", "weights_step", "ms_per_tick", "late_stamps", "stick_still", "press")}, "totals", tot)
    if "--moved" in sys.argv:
        for a in sorted(p for p in run.glob("a*") if (p / "telem").exists()):
            for w in moved(a):
                print(a.name, json.dumps(w))
