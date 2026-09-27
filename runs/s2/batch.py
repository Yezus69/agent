import glob, sys, numpy as np
sys.path.insert(0, "runs/s2")
from score_post import episode
for run in sys.argv[1:]:
    fs = [f for f in sorted(glob.glob(run + "/eval_trace/*.npz")) if not np.load(f)["censored"]]
    by = {}
    for f in fs:
        by.setdefault(int(f[-9:-4]), []).append(episode(f))
    tot = [0] * 5
    for b, R in sorted(by.items()):
        c = [r for r in R if r["course"]]
        row = [len(R), sum(r["pounds_on_post"] > 0 for r in c), sum(r["pounds_on_post"] for r in c), sum(r["released"] for r in c), sum(r["star"] for r in c)]
        tot = [a + b for a, b in zip(tot, row)]
        print(run, "batch", b, "eps %d pounded %d pounds %d released %d stars %d" % tuple(row))
    print(run, "TOTAL", "eps %d pounded %d pounds %d released %d stars %d" % tuple(tot))
