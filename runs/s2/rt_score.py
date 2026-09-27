import json, sys
from collections import Counter
from pathlib import Path
run = Path(sys.argv[1])
eps = [json.loads(l) for l in open(run / "eval_episodes.jsonl")]
full = [e for e in eps if e["ticks"] >= 0.95 * int(sys.argv[2])] if len(sys.argv) > 2 else eps
rt = json.loads((run / "runtime.json").read_text()) if (run / "runtime.json").exists() else None
last = [json.loads(l) for l in open(run / "log.jsonl") if "deadlines" in l]
ev = Counter(json.loads(l)["event"] for l in open(run / "skill.jsonl")) if (run / "skill.jsonl").exists() else {}
print(json.dumps({"run": str(run), "episodes": len(eps), "full_length": len(full), "stars": sum(e["star"] for e in full), "stars_all": sum(e["star"] for e in eps),
                  "runtime": rt, "last_deadlines": last[-1].get("deadlines") if last else None, "last_latency_ms": last[-1].get("latency_ms") if last else None,
                  "skill_events": {k: ev[k] for k in ("approach", "mount", "pound", "star", "pointed", "star_jump") if k in ev}}, indent=1))
