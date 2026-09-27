import glob, sys, numpy as np
from collections import Counter
S = np.array([1550., 300.]); FLOOR = 768
NAMES = {0x03000880: "jump", 0x03000881: "double", 0x01000882: "triple", 0x01000883: "backflip", 0x03000885: "steep", 0x03000886: "wallkick", 0x01000887: "sideflip", 0x03000888: "long", 0x0188088A: "dive", 0x0100088C: "freefall", 0x008008A9: "gp"}
arcs = []
for run in sys.argv[1:]:
    for f in sorted(glob.glob(run + "/eval_trace/*.npz")):
        t = np.load(f); a = t["action"]; post = np.hypot(t["x"] - 260, t["z"] - 1920)
        rel = np.flatnonzero((a == 0x20001306) & (post < 250))
        if not len(rel): continue
        d = np.hypot(t["x"] - S[0], t["z"] - S[1]); h = t["y"] - FLOOR; air = (a & 0x800) != 0
        st = np.flatnonzero(t["stars"] > 0); end = st[0] if len(st) else len(a)
        k = rel[0]
        while k < end:
            if air[k] and d[k] < 400:
                j = k
                while j < len(a) and air[j]: j += 1
                seg = slice(k, j); near = d[seg] < 117
                arcs.append(dict(kind=NAMES.get(int(a[k]), hex(int(a[k]))), dmin=float(d[seg].min()), hmax=float(h[seg].max()), hnear=float(h[seg][near].max()) if near.any() else None,
                                 cap=bool(len(st) and k <= st[0] <= j + 2), speed=float(abs(t["fvel"][k]))))
                k = j
            k += 1
print("arcs within 400 of the star after release:", len(arcs), Counter(x["kind"] for x in arcs).most_common())
for kind in ("jump", "double", "triple", "backflip", "sideflip", "wallkick", "freefall", "long", "dive"):
    A = [x for x in arcs if x["kind"] == kind]
    if not A: continue
    n = [x for x in A if x["hnear"] is not None]
    print(f"{kind:9s} n={len(A):3d} passing within 117: {len(n):3d} captures {sum(x['cap'] for x in A)}  peak h pct {np.percentile([x['hmax'] for x in A], [25, 50, 75]).round(0)}  h when within 117 pct {np.percentile([x['hnear'] for x in n], [25, 50, 75]).round(0) if n else None}")
