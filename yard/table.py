"""Which pieces of play does the practice really hold? python -m yard.table [--home folder]: every game's last check against the list in games/yard/play.json."""
import argparse
import json
from collections import Counter
from pathlib import Path

from yard.stage import HOME, RUNS

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home", type=Path, default=RUNS / "studio")
    a = p.parse_args()
    pieces, seen, games = json.loads((HOME / "yard/play.json").read_text()), Counter(), {}
    for f in sorted(a.home.glob("*/check/*/check.json")):
        d = json.loads(f.read_text())
        if f.parent.name == f.parents[2].name:
            games[d["game"]] = d
            seen.update(k for k, n in d["did"].items() if n)
    for g, d in games.items():
        taught = [r for r in d["runs"] if r["kind"] != "wild"]
        print(f"{g:16s} teacher won {sum(r['end'] == 'won' for r in taught)}/{len(taught)}, {sum(1 for k in d['did'])} pieces: " + ", ".join(f"{f} {sum(k in d['did'] for k in X)}" for f, X in pieces.items()) + (f"; {len(d['bad'])} complaints" if d["bad"] else "; no complaints"))
    for f, X in pieces.items():
        print(f"\n{f.upper()}  in no game yet: " + (", ".join(k for k in X if not seen[k]) or "-") + "\n    in one game only: " + (", ".join(k for k in X if seen[k] == 1) or "-"))
