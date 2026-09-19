import sys, re, glob, json, numpy as np
sys.path.insert(0, "scripts")
import r5_bridge as R
ch = sys.argv[1]
arms = {}
for f in sorted(glob.glob(f"runs/r5/roll_ckpt_{ch}*_*_*.npz")):
    m = re.search(rf"ckpt_{ch}(S\d)?_([a-z]+)_\d+_\d+", f)
    if not m:
        continue
    arm = ("shiftdict" if m[1] else "") + m[2]
    z = np.load(f, allow_pickle=True)
    cmd, tel = z["command"], z["tel"]
    for ep in range(cmd.shape[0]):
        for g in range(cmd.shape[2]):
            trials = []
            for j in range(30):
                tt, c = tel[ep, 20 * j : 20 * j + 21, g], int(cmd[ep, 20 * j, g])
                if R.eligible(tt[0]):
                    trials.append((c, [v is not None for v in R.effect_times(tt)]))
            arms.setdefault(arm, []).append(trials)
def stats(games):
    rs = [t for g in games for t in g]
    m = np.array([[np.mean([t[1][k] for t in rs if t[0] == c]) if any(t[0] == c for t in rs) else np.nan for k in range(5)] for c in R.COMMANDS])
    diag = np.diag(m)
    off = np.array([np.nanmean([m[i, k] for i in range(5) if i != k]) for k in range(5)])
    return m, diag, off
rng = np.random.default_rng(0)
names = ["jump", "dive", "crouch", "run", "stand"]
res = {}
for arm, games in arms.items():
    m, diag, off = stats(games)
    n = sum(len(g) for g in games)
    res[arm] = (diag, off)
    print(f"\n{ch}/{arm}: games {len(games)} eligible trials {n}")
    print("  P(effect | commanded)      ", dict(zip(names, diag.round(3))))
    print("  P(effect | other command)  ", dict(zip(names, off.round(3))))
    print(f"  macro success {np.nanmean(diag):.3f}   macro lift (commanded - other) {np.nanmean(diag - off):+.3f}")
def boot(a, b_list, key):
    out = []
    for _ in range(2000):
        def s(arm):
            g = arms[arm]; pick = [g[i] for i in rng.integers(len(g), size=len(g))]
            _, d, o = stats(pick)
            return np.nanmean(d) if key == "macro" else np.nanmean(d - o)
        out.append(s(a) - max(s(b) for b in b_list))
    return np.mean(out), np.quantile(out, [.025, .975])
for a, bl in (("true", ["shuffle", "uncond"]), ("blind", ["blindshuffle", "uncond"]), ("blind", ["blindshuffle", "shiftdictblind"]), ("true", ["blind"])):
    if a in arms and all(b in arms for b in bl):
        for key in ("macro", "lift"):
            mean, ci = boot(a, bl, key)
            print(f"{ch}: {a} - max({','.join(bl)}) {key}: {mean:+.3f}  95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]")
