import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from senses import film


def rows(p):
    p = Path(p)
    return [json.loads(x) for x in open(p) if x.strip()] if p.exists() else []


def main():
    p = argparse.ArgumentParser(description="D025 contact sheets from the filmed bodies: graded steps (start, at, end) with Terra's grade and did line, and own-sensed deaths and arrivals")
    p.add_argument("run")
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=12)
    p.add_argument("--filmed", type=int, default=4)
    a = p.parse_args()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    steps = [s for s in rows(run / "body" / "steps.jsonl") if s["body"] < a.filmed and s.get("label") and s["end"]]
    g = [(str(run), s["body"], [s["start"], s["label"]["at"], s["end"]], f"'{s['do'][:40]}' {(s.get('grade') or {}).get('worked', s.get('own'))}: {(s.get('grade') or {}).get('did', '')[:60]}") for s in steps]
    film(g, out / "steps_sheet.jpg", k=min(a.k, len(g)) if g else None)
    f = [r for r in rows(run / "body" / "fades.jsonl") if r["body"] < a.filmed and r.get("kind") in ("death", "arrival")]
    d = [(str(run), r["body"], [r["a"] - 30, r["a"], r["a"] + 40], f"{r['kind']} at {r['a']}") for r in f]
    film(d, out / "fades_sheet.jpg", k=min(a.k, len(d)) if d else None)
    print(json.dumps({"steps_on_sheet": min(a.k, len(g)), "graded_filmed": len(g), "fades_on_sheet": min(a.k, len(d)), "fades_filmed": len(d)}))


if __name__ == "__main__":
    main()
