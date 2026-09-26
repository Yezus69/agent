import glob, json, sys
from math import comb
import numpy as np
sys.path.insert(0, "runs/s2")
from score_post import episode


def fisher_greater(a, n1, b, n2):
    k, N, K = a + b, n1 + n2, n1
    tot = comb(N, k)
    return sum(comb(K, x) * comb(N - K, k - x) for x in range(a, min(k, K) + 1)) / tot


def arm(run):
    R = [episode(f) for f in sorted(glob.glob(f"{run}/eval_trace/*.npz")) if not bool(np.load(f)["censored"])]
    R = [r for r in R if r.get("course") is not None]
    n = len(R); c = [r for r in R if r["course"]]
    return {"run": run, "episodes": n, "course": len(c), "plateau": sum(r["plateau"] for r in c), "within300": sum(r["t300"] > 0 for r in c),
            "eps_pound": sum(r["pounds_on_post"] > 0 for r in c), "pounds": sum(r["pounds_on_post"] for r in c), "released": sum(r["released"] for r in c),
            "stars": sum(r["star"] for r in c), "deaths": sum(r["deaths"] for r in c)}


if __name__ == "__main__":
    A = {k: arm(f"runs/s2/eval/{k}") for k in ("full", "s2off", "shuffled", "policy")}
    out = {"arms": A}
    f = A["full"]
    for other in ("policy", "shuffled", "s2off"):
        o = A[other]
        out[f"stars full>{other} p"] = round(fisher_greater(f["stars"], f["episodes"], o["stars"], o["episodes"]), 4)
        out[f"released full>{other} p"] = round(fisher_greater(f["released"], f["episodes"], o["released"], o["episodes"]), 4)
        out[f"eps_pound full>{other} p"] = round(fisher_greater(f["eps_pound"], f["episodes"], o["eps_pound"], o["episodes"]), 4)
    print(json.dumps(out, indent=1))
