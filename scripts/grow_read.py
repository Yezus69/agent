import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from l7_signs import GP_LAND
from ladder import POST
from landings import telemetry


def post_marks(D):
    lv, pos, act = D["level"], D["pos"], D["action"].astype(np.int64)
    course = lv == 9
    dp = np.where(course, np.hypot(pos[..., 0] - POST[0], pos[..., 2] - POST[1]), np.inf)
    land = (act == GP_LAND) & np.r_[np.ones((1, act.shape[1]), bool), act[:-1] != GP_LAND]
    top = (dp < 60) & (pos[..., 1] > 950)
    return course, dp, top, land & (dp < 60) & (pos[..., 1] > 800), land & (dp < 300)


def episodes(mask):
    m = np.asarray(mask, bool)
    return int((m & ~np.r_[np.zeros((1, m.shape[1]), bool), m[:-1]]).sum())


def star_counts(d, T):
    out = []
    for f in sorted(Path(d, "telem").glob("t*.npz")):
        with np.load(f) as z:
            if "stars" in z.files:
                out.append(z["stars"].astype(int))
    s = np.concatenate(out)[:T] if out else np.zeros((T, 1), int)
    return s


def score(d):
    D = telemetry(str(d))
    course, dp, top, on_post, near = post_marks(D)
    T, n = course.shape
    stars = star_counts(d, T)
    hp, act, lv = D["health"].astype(int), D["action"].astype(np.int64), D["level"]
    dead = np.r_[np.zeros((1, n), bool), (hp[:-1] >= 0x100) & (hp[1:] < 0x100) & (act[1:] != 0)]
    return {"bodies": int(n), "ticks": int(T), "body_h": round(float(T * n / 36000), 2), "course_body_h": round(float(course.sum() / 36000), 2),
            "deaths_grounds": int((dead & (lv == 16)).sum()), "deaths_course": int((dead & course).sum()), "deaths_other": int((dead & (lv != 16) & ~course).sum()),
            "bodies_within_300": int((dp < 300).any(0).sum()), "bodies_frontier": int(((dp < 300) | (course & (D["pos"][..., 1] > 1600))).any(0).sum()),
            "bodies_above_1600": int((course & (D["pos"][..., 1] > 1600)).any(0).sum()),
            "bodies_within_150": int((dp < 150).any(0).sum()), "s_within_300": round(float((dp < 300).sum() / 10), 1), "s_within_150": round(float((dp < 150).sum() / 10), 1),
            "top_episodes": episodes(top), "s_on_top": round(float(top.sum() / 10), 1), "pounds_on_post": int(on_post.sum()), "pounds_within_300": int(near.sum()),
            "bodies_with_star": int((stars.max(0) > stars[0]).sum())}, (course, dp, top, on_post)


def per_life(d, marks):
    course, dp, top, on_post = marks
    lives = [json.loads(x) for x in open(Path(d) / "lives.jsonl") if x.strip()] if (Path(d) / "lives.jsonl").exists() else []
    T = course.shape[0]
    counts = [int(on_post[max(0, L["start"]):min(T, L["end"]), L["body"]].sum()) for L in lives if L["start"] < T]
    return {"lives": len(counts), "lives_pound_1": sum(c >= 1 for c in counts), "lives_pound_2": sum(c >= 2 for c in counts), "lives_pound_3": sum(c >= 3 for c in counts),
            "max_pounds_in_a_life": max(counts) if counts else 0}


def windows(d, minutes):
    D = telemetry(str(d))
    course, dp, top, on_post, near = post_marks(D)
    hp, act, lv = D["health"].astype(int), D["action"].astype(np.int64), D["level"]
    n = course.shape[1]
    dead = np.r_[np.zeros((1, n), bool), (hp[:-1] >= 0x100) & (hp[1:] < 0x100) & (act[1:] != 0)]
    rows = [json.loads(x) for x in open(Path(d) / "log.jsonl") if x.strip()]
    tk, mn = np.array([0] + [r["tick"] for r in rows], float), np.array([0.0] + [r["minutes"] for r in rows])
    edges = np.interp(np.arange(0, mn[-1] + minutes, minutes), mn, tk).astype(int)
    out = []
    for a_, b_ in zip(edges[:-1], edges[1:]):
        if b_ <= a_:
            continue
        sl = slice(a_, b_)
        bh = max(float(course[sl].sum() / 36000), 1e-9)
        out.append({"from_min": round(float(np.interp(a_, tk, mn)), 1), "body_h": round(float((b_ - a_) * n / 36000), 2), "course_share": round(float(course[sl].mean()), 3),
                    "s150_per_cbh": round(float((dp[sl] < 150).sum() / 10 / bh), 2), "s300_per_cbh": round(float((dp[sl] < 300).sum() / 10 / bh), 2),
                    "top_eps_per_cbh": round(episodes(top[sl]) / bh, 3), "pounds_on_post": int(on_post[sl].sum()), "pounds_within_300": int(near[sl].sum()),
                    "deaths_grounds_per_bh": round(float((dead[sl] & (lv[sl] == 16)).sum()) / ((b_ - a_) * n / 36000), 2),
                    "deaths_course_per_cbh": round(float((dead[sl] & course[sl]).sum()) / bh, 2)})
    return out


def main():
    ap = argparse.ArgumentParser(description="evaluation-only scoring of grow runs and frozen reads near the Chain Chomp's post (telemetry never reaches the agent)")
    ap.add_argument("--watch", default="")
    ap.add_argument("--train", default="")
    ap.add_argument("--windows", type=float, default=0.0, help="with --train: also score windows of this many live minutes")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    out = {}
    if a.watch:
        rows = {r["arm"] + f"_u{r['updates']}": r for r in (json.loads(x) for x in open(Path(a.watch) / "watch.jsonl") if x.strip())}
        for d in sorted(Path(a.watch).glob("read_*")):
            if d.is_dir() and (d / "telem").exists():
                s, _ = score(d)
                w = rows.get(d.name[len("read_"):].removesuffix("_retry"), {})
                out[d.name] = s | {k: w.get(k) for k in ("castle_before_death", "BoB_before_death", "deaths", "mount_1600_before_death")}
    if a.train:
        s, marks = score(a.train)
        bh = max(s["course_body_h"], 1e-9)
        out["train"] = s | per_life(a.train, marks) | {"top_episodes_per_course_bh": round(s["top_episodes"] / bh, 3), "pounds_on_post_per_course_bh": round(s["pounds_on_post"] / bh, 4),
                                                        "s_within_150_per_course_bh": round(s["s_within_150"] / bh, 2)}
        if a.windows:
            out["windows"] = windows(a.train, a.windows)
    txt = json.dumps(out, indent=1)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)


if __name__ == "__main__":
    main()
