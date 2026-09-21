import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
rows = [json.loads(l) for l in open(run / "log.jsonl")] if (run / "log.jsonl").exists() else []
for r in (r for r in rows if "tps" in r):
    print(f"ticks {r['ticks']:>8} tps {r['tps']:>6} updates {r['updates']:>5} goal {r['goal_frac']:.2f} depth {r['depth']:.2f} reached {r['reached']} attempts/success {r['skills']}")
for r in [r for r in rows if "pg" in r or "a_loss" in r][-3:]:
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
if (run / "eval_milestones.jsonl").exists():
    for l in open(run / "eval_milestones.jsonl"):
        r = json.loads(l)
        w = r["window"]
        print(f"min {r['minutes']:>6} episodes {w['episodes']:>3} castle {w['castle']:>3} ({w['castle'] / max(w['episodes'], 1):.0%}) course {w['course']} star {w['star']} | total {r['total']}")
print(json.dumps({k: {a: (round(b, 1) if isinstance(b, float) else b) for a, b in v.items() if a in ("attempts", "success", "timeout", "failure", "censored", "mean_ticks")} for k, v in json.loads((run / "mind" / "ledger.json").read_text()).items()}) if (run / "mind" / "ledger.json").exists() else "")
