import json, sys
from collections import defaultdict
w = defaultdict(lambda: [0, 0, 0, 0.0, 0])
for line in open(sys.argv[1] + "/log.jsonl"):
    r = json.loads(line)
    if "update" not in r:
        continue
    b = int(r["minutes"] // 10)
    w[b][0] += r.get("goals", 0); w[b][1] += r.get("hits", 0); w[b][2] += r.get("lost", 0); w[b][3] += r.get("kl_on", 0); w[b][4] += 1
for b in sorted(w):
    g, h, l, k, n = w[b]
    print(f"{10*b:3d}-{10*b+10:3d} min  goals {g:5d}  hit {h/max(g,1):.3f}  lost {l/max(g,1):.3f}  kl_on {k/max(n,1):.3f}  updates {n}")
