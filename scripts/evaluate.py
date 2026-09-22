import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from play import Milestones, arguments, make_env

from couch.agent import store

ARMS = {"trained": {}, "initial": {"fresh": True}, "noprior": {"prior_scale": 0.0}, "shuffle": {"shuffle": True}}


class Watch:
    def __init__(self, n):
        self.levels, self.stars, self.deaths, self.dead, self.episodes = set(), np.zeros(n, int), 0, np.zeros(n, bool), 0

    def __call__(self, t, d):
        names = t.dtype.names
        dead = (t["flags"] & 2) > 0
        self.dead[d] = False
        self.deaths += int((dead & ~self.dead).sum())
        self.dead, self.episodes = dead, self.episodes + int(d.sum())
        self.stars = np.maximum(self.stars, t["stars"])
        if "level" in names:
            self.levels |= set(zip(t["level"].tolist(), t["area"].tolist()))

    def report(self):
        return {"episodes": self.episodes, "deaths": self.deaths, "stars_max": int(self.stars.max()), "games_with_star": int((self.stars > 0).sum()), "level_areas": sorted(self.levels)}


if __name__ == "__main__":
    p = arguments()
    p.set_defaults(realtime=True)
    p.add_argument("--lockstep", dest="realtime", action="store_false")
    p.add_argument("--source", required=True)
    p.add_argument("--arm", required=True, choices=list(ARMS))
    p.add_argument("--episodes", type=int, default=0)
    p.add_argument("--checkpoint")
    args = p.parse_args()
    if args.episodes < 0:
        p.error("--episodes must be nonnegative")
    if args.checkpoint and args.arm == "initial":
        p.error("--checkpoint cannot replace the initial arm")
    from couch.agent.play import play
    import torch

    run, source, arm = Path(args.run), Path(args.source), dict(ARMS[args.arm])
    if run.exists():
        raise SystemExit(f"{run} exists: evaluation needs a fresh directory")
    run.mkdir(parents=True)
    omit = lambda path, names: set(names) & ({"log.jsonl", "history"} if Path(path) == source / "mind" else {"log.jsonl"})
    shutil.copytree(source / "mind", run / "mind", ignore=omit)
    if (source / "episodes").exists():
        shutil.copytree(source / "episodes", run / "episodes", copy_function=os.link, ignore=shutil.ignore_patterns("*.tmp.npz"))
    first_episodes = {i: 1 + max((int(path.name.split("_")[1]) for path in (run / "episodes").glob(f"e{i:02d}_*.npz")), default=-1) for i in range(min(args.record, args.envs))}
    fingerprint = hashlib.sha256()
    for path in sorted((run / "mind").rglob("*")):
        if path.is_file():
            fingerprint.update(str(path.relative_to(run / "mind")).encode())
            fingerprint.update(path.read_bytes())
    meta = json.loads((source / "meta.json").read_text()) if (source / "meta.json").exists() else {}
    model_seed = meta.get("model_seed", meta.get("seed", 0))
    ledger = lambda: json.loads((run / "mind" / "ledger.json").read_text()) if (run / "mind" / "ledger.json").exists() else {}
    before = ledger()
    initial = arm.pop("fresh", False)
    source_state = torch.load(source / "ckpt.pt", map_location="cpu", weights_only=False)
    if "critic" in source_state:
        arm["review_counts"] = source_state["critic"]["counts"]
    checkpoint = Path(args.checkpoint) if args.checkpoint else source / ("initial.pt" if initial else "ckpt.pt")
    if checkpoint.exists():
        shutil.copy(checkpoint, run / "ckpt.pt")
    elif initial:
        arm["direct"] = False
    else:
        raise SystemExit(f"{checkpoint} does not exist")
    env = make_env(args, run)
    watch, miles = Watch(env.n), Milestones(run, env.n)
    try:
        out = play(env, run, args.minutes, learn=False, capture=args.capture, probe_rate=args.probe_rate, realtime=args.realtime, steps=args.steps, record=args.record, seed=args.seed, model_seed=model_seed, episode_limit=args.episodes, watch=lambda t, d: (watch(t, d), miles(t, d)), **arm)
        deadlines = env.deadline_stats() if args.realtime else None
        native_stats = env.stats() if args.realtime else None
    finally:
        try:
            miles.flush()
        finally:
            env.close()
    events, _ = store.tail(run)
    goals = {}
    for e in events:
        if e["kind"] == "goal":
            goals.setdefault(e["goal"], {}).setdefault(e["outcome"], 0)
            goals[e["goal"]][e["outcome"]] += 1
    lat = np.array(out["lat_ms"], np.float32)
    lat = lat[np.isfinite(lat)]
    gain = lambda name, row: {k: row[k] - (before.get(name, {}).get(k, 0) if before.get(name, {}).get("version") == row["version"] else 0) for k in ("attempts", "success", "failure", "timeout")}
    report = {"arm": args.arm, "source": str(source), "realtime": args.realtime, "seed": args.seed, "model_seed": model_seed, "source_mind_sha256": fingerprint.hexdigest(), "checkpoint": str(checkpoint) if checkpoint.exists() else "fresh zero policy head; original initial weights unavailable", "thinker_on": (run / "mind" / "log.jsonl").exists(), "ticks": out["ticks"], "telemetry": watch.report() | {"per_episode": miles.total, "castle_course_available": miles.available, "height_available": miles.height_available}, "skills": {name: gain(name, row) for name, row in ledger().items() if "@" not in name}, "goals_recorded_envs": goals}
    report |= {"episode_limit": args.episodes, "first_recorded_episode": first_episodes, "effects": out["effects"]}
    report["review_counts"] = arm.get("review_counts", {})
    report["probe_rate"] = args.probe_rate or 0.0
    if len(lat):
        report["latency_ms"] = {"clock": "frame_capture_to_action_send", "p50": float(np.percentile(lat, 50)), "p99": float(np.percentile(lat, 99)), "over_100ms_frac": float((lat > 100).mean()), "samples": len(lat)}
    if deadlines is not None:
        report["deadlines"] = deadlines
        report["native_stats"] = {"scope": "Per slot latest captured episode; counters reset after reboot and are not run totals.", **{key: np.asarray(value).tolist() for key, value in native_stats.items()}}
    if not miles.available:
        report["telemetry"]["limitation"] = "Real-time protocol exposes stars, death and save progress only; castle, course and height are unavailable."
    elif not miles.height_available:
        report["telemetry"]["limitation"] = "Real-time protocol exposes castle and course flags; height is unavailable."
    (run / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    for env_i, first in first_episodes.items():
        ep = first
        while (clip := store.load(run, env_i, ep, 0, 10**6)) and clip.get("frames"):
            pick = range(0, len(clip["frames"]), 50)
            seconds = (clip["ns"] - clip["ns"][0]) / 1e9 if args.realtime else clip["tick"] / 10
            unit = "s wall" if args.realtime else "s"
            store.sheet([clip["frames"][j] for j in pick], [f"{seconds[j]:.0f}{unit} {clip['goal'][j]}" for j in pick], run / "sheets" / f"e{env_i:02d}_{ep:03d}.png", cols=8)
            ep += 1
