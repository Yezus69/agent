import argparse
import json
import math
from collections import defaultdict
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ladder import score  # noqa: E402


def rows(dirs):
    for d in dirs:
        p = Path(d) / "watch.jsonl"
        seed = Path(d).name.rsplit("_s", 1)[-1] if "_s" in Path(d).name else "?"
        for line in open(p) if p.exists() else []:
            r = json.loads(line)
            if r.get("rc") != 0:
                continue
            r = rescore(Path(d), r)
            arm = r["arm"].split("_s9")[0]
            yield arm, int(r.get("updates", 0)), r.get("seed", seed if "_s9" not in r["arm"] else r["arm"].rsplit("_s", 1)[1]), r


def rescore(d, r):
    run = next(iter(sorted(p for p in d.glob(f"read_{r['arm']}_u{r.get('updates', 0)}*") if p.is_dir())), None)
    if run is None:
        return r
    S, _ = score([run])
    r = dict(r, bob=S["bob"])
    lg = run / "log.jsonl"
    rows_ = [json.loads(x) for x in open(lg)] if lg.exists() else []
    r["coins"] = sum(x.get("coin", 0) for x in rows_ if "tick" in x)
    r["stars"] = sum(x.get("star", 0) for x in rows_ if "tick" in x)
    r["bodies_post_300"], r["bodies_post_1000"] = S["bob"].get("bodies_post_300", 0), S["bob"].get("bodies_post_1000", 0)
    return r


def pool(dirs):
    agg = defaultdict(lambda: defaultdict(float))
    for arm, upd, seed, r in rows(dirs):
        a = agg[(arm, upd)]
        a["reads"] += 1
        a["seeds"] = sorted(set(a.get("seeds", [])) | {seed}) if isinstance(a.get("seeds"), list) else [seed]
        b = r["bob"]
        for k in ("bodies", "deaths", "BoB_before_death", "castle_before_death", "high_1600_before_death", "mount_1600_before_death"):
            a[k] += r.get(k, 0)
        a["units_lost_x_min"] += r.get("units_lost_per_body_min", 0.0) * r["bodies"]
        a["hurt_x_min"] += r.get("hurt_events_per_body_min", 0.0) * r["bodies"]
        a["summit_5000"] += b.get("bodies_summit_5000", 0)
        for k in ("bodies_post_300", "bodies_post_1000", "coins", "stars"):
            a[k] += r.get(k, 0)
        a["post_min"] = min(a.get("post_min", 1e9), b.get("post_min", 1e9))
        a["summit_min"] = min(a.get("summit_min", 1e9), b.get("summit_min", 1e9))
        a["high_max"] = max(a.get("high_max", 0), b.get("high_max", 0))
        a["mount_max"] = max(a.get("mount_max", 0), b.get("mount_max", 0))
    out = {}
    for (arm, upd), a in sorted(agg.items()):
        n = a["bodies"]
        out[f"{arm}@{upd}"] = {"reads": int(a["reads"]), "seeds": a["seeds"], "lives": int(n), "deaths": int(a["deaths"]), "deaths_per_life": round(a["deaths"] / n, 3),
                               "course_before_death": int(a["BoB_before_death"]), "castle_before_death": int(a["castle_before_death"]),
                               "mount_1600": int(a["mount_1600_before_death"]), "high_1600": int(a["high_1600_before_death"]), "summit_within_5000": int(a["summit_5000"]),
                               "health_units_lost_per_body_min": round(a["units_lost_x_min"] / n, 3), "hits_per_body_min": round(a["hurt_x_min"] / n, 3),
                               "post_min": a["post_min"], "summit_min": a["summit_min"], "high_max": a["high_max"], "mount_max": a["mount_max"],
                               "stars": int(a["stars"]), "coins_per_life": round(a["coins"] / n, 3), "post_300": int(a["bodies_post_300"]), "post_1000": int(a["bodies_post_1000"])}
    return out


def binom_le(k, n, p):
    return sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k + 1))


def deaths_test(a, b):
    k, n = a["deaths"], a["deaths"] + b["deaths"]
    return round(binom_le(k, n, a["lives"] / (a["lives"] + b["lives"])), 5) if n else None


def course_test(a, b):
    x, n1, m, n2 = a["course_before_death"], a["lives"], b["course_before_death"], b["lives"]
    K, N = x + m, n1 + n2
    return round(sum(math.comb(K, j) * math.comb(N - K, n1 - j) for j in range(max(0, K - n2), x + 1)) / math.comb(N, n1), 5)


def main():
    ap = argparse.ArgumentParser(description="pool frozen reads by arm and checkpoint across seeds; deaths and course-entry tests (evaluation telemetry only)")
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--a", default="", help="arm@updates to test")
    ap.add_argument("--b", default="", help="arm@updates it is tested against (deaths)")
    ap.add_argument("--parent", default="", help="arm@updates of the parent (course no-regression)")
    a = ap.parse_args()
    out = {"pooled": pool(a.dirs)}
    P = out["pooled"]
    if a.a in P and a.b in P:
        out["deaths_a_below_b_p"] = deaths_test(P[a.a], P[a.b])
    if a.a in P and a.parent in P:
        out["course_a_below_parent_p"] = course_test(P[a.a], P[a.parent])
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
