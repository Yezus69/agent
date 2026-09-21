import json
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
        self.deaths += int((dead & ~self.dead).sum())
        self.dead, self.episodes = dead, self.episodes + int(d.sum())
        self.stars = np.maximum(self.stars, t["stars"])
        if "level" in names:
            self.levels |= set(zip(t["level"].tolist(), t["area"].tolist()))

    def report(self):
        return {"episodes": self.episodes, "deaths": self.deaths, "stars_max": int(self.stars.max()), "games_with_star": int((self.stars > 0).sum()), "level_areas": sorted(self.levels)}


if __name__ == "__main__":
    p = arguments()
    p.add_argument("--source", required=True)
    p.add_argument("--arm", required=True, choices=list(ARMS))
    args = p.parse_args()
    from couch.agent.play import play

    run, source, arm = Path(args.run), Path(args.source), dict(ARMS[args.arm])
    if run.exists():
        raise SystemExit(f"{run} exists: evaluation needs a fresh directory")
    run.mkdir(parents=True)
    shutil.copytree(source / "mind", run / "mind", ignore=shutil.ignore_patterns("snapshots", "history", "log.jsonl"))
    ledger = lambda: json.loads((run / "mind" / "ledger.json").read_text()) if (run / "mind" / "ledger.json").exists() else {}
    before = ledger()
    if not arm.pop("fresh", False):
        shutil.copy(source / "ckpt.pt", run / "ckpt.pt")
    env = make_env(args, run)
    watch, miles = Watch(env.n), Milestones(run, env.n)
    try:
        out = play(env, run, args.minutes, learn=False, realtime=args.realtime, steps=args.steps, record=args.record, seed=args.seed, watch=lambda t, d: (watch(t, d), miles(t, d)), **arm)
    finally:
        env.close()
    events, _ = store.tail(run)
    goals = {}
    for e in events:
        if e["kind"] == "goal":
            goals.setdefault(e["goal"], {}).setdefault(e["outcome"], 0)
            goals[e["goal"]][e["outcome"]] += 1
    lat = np.array(out["lat_ms"], np.float32)
    gain = lambda name, row: {k: row[k] - (before.get(name, {}).get(k, 0) if before.get(name, {}).get("version") == row["version"] else 0) for k in ("attempts", "success", "failure", "timeout")}
    report = {"arm": args.arm, "source": str(source), "ticks": out["ticks"], "telemetry": watch.report() | {"per_episode": miles.total}, "skills": {name: gain(name, row) for name, row in ledger().items() if "@" not in name}, "goals_recorded_envs": goals}
    if len(lat):
        report["latency_ms"] = {"p50": float(np.percentile(lat, 50)), "p99": float(np.percentile(lat, 99)), "late_frac": float((lat > 100).mean())}
    (run / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    for env_i in range(args.record):
        ep = 0
        while (clip := store.load(run, env_i, ep, 0, 10**6)) and clip.get("frames"):
            pick = range(0, len(clip["frames"]), 50)
            store.sheet([clip["frames"][j] for j in pick], [f"{clip['tick'][j] / 10:.0f}s {clip['goal'][j]}" for j in pick], run / "sheets" / f"e{env_i:02d}_{ep:03d}.png", cols=8)
            ep += 1
