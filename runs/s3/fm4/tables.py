import json
import sys


def err(d):
    return " / ".join(f"{d[k]:.1f}" for k in ("1s", "2s", "3s", "4s") if k in d)


def fit(path):
    r = next(json.loads(l) for l in reversed(open(path).read().splitlines()) if l.startswith('{"held'))
    print("| set | queries | FM4 | shuffled control | FM3 |\n|---|---|---|---|---|")
    for s, d in r.items():
        for sel, name in (("all", "all"), ("far100", ">100 px"), ("near_box", "fm2's box")):
            print(f"| {s} {name} | {d['n'] if sel == 'all' else d['n_far100'] if sel == 'far100' else ''} | {err(d[sel]['real'])} | {err(d[sel]['shuffled_model'])} | {err(d[sel]['base'])} |")
    print("\n| set | FM4 aim top-1 1 s / 2 s | shuffled | FM3 |\n|---|---|---|---|")
    for s, d in r.items():
        a = d["aim"]
        print(f"| {s} | {a['real']['1s']['top1']:.3f} / {a['real']['2s']['top1']:.3f} | {a['shuffled_model']['1s']['top1']:.3f} / {a['shuffled_model']['2s']['top1']:.3f} | {a['base']['1s']['top1']:.3f} / {a['base']['2s']['top1']:.3f} |")


def goals(path):
    r = json.load(open(path))
    print("| set | queries | FM4 | shuffled control | FM3 | aim top-1 1 s FM4 / FM3 |\n|---|---|---|---|---|---|")
    for s, d in r.items():
        for sel, name, n in (("all", "", d["n"]), ("far100", " >100 px", d["n_far100"])):
            print(f"| {s}{name} | {n} | {err(d[sel]['real'])} | {err(d[sel]['shuffled_model'])} | {err(d[sel]['base'])} | {d['aim']['real']['1s']['top1']:.3f} / {d['aim']['base']['1s']['top1']:.3f} |")


def attempts(path):
    r = json.load(open(path))
    models = [k for k in r["all"] if k not in ("n", "landed")]
    print("| subset | attempts | landed | " + " | ".join(f"{m}: P(pred land given landed) / P(pred land given not) / AUC" for m in models) + " |")
    print("|---|---|---|" + "---|" * len(models))
    for s, d in r.items():
        if s == "runs":
            continue
        cells = [f"{d[m]['pred_land_if_landed']} / {d[m]['pred_land_if_not']} / {d[m]['auc']}" for m in models]
        print(f"| {s} | {d['n']} | {d['landed']} | " + " | ".join(cells) + " |")
    print("\nattempts per run:", r["runs"])




def boot(path, a, b, sub=""):
    import numpy as np
    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if not sub or r["file"].startswith(sub) or (sub == "sight" and r["sight"]) or (sub == "pound" and r["verb"] == 2)]
    y = np.array([r["landed"] for r in rows])
    A, B = np.array([r[a] for r in rows]), np.array([r[b] for r in rows])

    def auc(s, y):
        if y.all() or not y.any():
            return np.nan
        rk = s.argsort().argsort() + 1.0
        p = y.sum()
        return 1 - (rk[y].sum() - p * (p + 1) / 2) / (p * (len(y) - p))

    rng = np.random.default_rng(0)
    d = [auc(A[i], y[i]) - auc(B[i], y[i]) for i in (rng.integers(len(y), size=len(y)) for _ in range(2000))]
    print(f"{sub or 'all'}: n {len(y)} landed {int(y.sum())} AUC {a} {auc(A, y):.3f} {b} {auc(B, y):.3f} diff {auc(A, y) - auc(B, y):+.3f} 95% CI [{np.nanpercentile(d, 2.5):+.3f}, {np.nanpercentile(d, 97.5):+.3f}]")


if __name__ == "__main__":
    {"fit": fit, "goals": goals, "attempts": attempts, "boot": boot}[sys.argv[1]](*sys.argv[2:])
