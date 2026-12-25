"""python table.py LOG...   one table out of the runs of learn.py: share of right answers, mean over the runs, and how far the runs lie apart"""
import collections, json, sys
R = collections.OrderedDict()
for f in sys.argv[1:]:
    for l in open(f):
        if l.startswith('{"arm"'):
            d = json.loads(l); n = d["arm"].split(",")[0]; a = "all games, looks renamed" if "renamed" in d["arm"] else n if n in ("10 games", "30 games", "100 games", "300 games") or "game" not in n else "all games"
            for t in ("exam", "mario", "elden"):
                if t in d: [R.setdefault(a, collections.defaultdict(list))[t, i].append(d[t][i][0]) for i in range(3)]
            R[a]["foreign", 0].append(d["foreign_notebook"])
print(f"{'':42s}" + "".join(f"{t:>21s}" for t in ("other house's games", "Mario 64", "Elden Ring", "foreign notebook")) + "\npages in the notebook" + " " * 21 + "      0      4     12" * 3 + "           12")
for a, d in R.items():
    print(f"{a[:41]:42s}" + "".join(f"{sum(d[t, i]) / len(d[t, i]):7.3f}" if d[t, i] else "       " for t in ("exam", "mario", "elden") for i in range(3)) + f"{sum(d['foreign', 0]) / len(d['foreign', 0]):13.3f}   runs {len(d['exam', 0])}, Mario at first sight {min(d['mario', 0]):.2f} to {max(d['mario', 0]):.2f}")
