import glob, json, sys, numpy as np
from collections import defaultdict
S = np.array([1550., 300.])
for run in sys.argv[1:]:
    ev = defaultdict(list)
    for l in open(run + "/skill.jsonl"):
        e = json.loads(l); ev[(e["env"], e["ep"])].append(e)
    for f in sorted(glob.glob(run + "/eval_trace/*.npz")):
        t = np.load(f); a = t["action"]; post = np.hypot(t["x"] - 260, t["z"] - 1920)
        rel = np.flatnonzero((a == 0x20001306) & (post < 250))
        if not len(rel): continue
        name = f.replace(chr(92), "/").split("/")[-1]; env, ep = int(name[1:3]), int(name[4:9]); off = 1 if ep == 0 else 0
        d = np.hypot(t["x"] - S[0], t["z"] - S[1]); st = np.flatnonzero(t["stars"] > 0)
        es = [e for e in ev[(env, ep)] if e["tick"] - off >= rel[0]]
        star0 = next((e["tick"] - off for e in es if e["event"] == "star"), None)
        seen = next((e["tick"] - off for e in es if e["event"] == "track" and e.get("seen")), None)
        dd = lambda k: None if k is None or k >= len(d) else int(d[k])
        dead = np.flatnonzero(np.diff(((t["flags"] & 2) != 0).astype(int)) == 1); dead = dead[dead > rel[0]]
        print(run[-6:], name, "rel", rel[0], "d_rel", dd(rel[0]), "star_mode", star0, "d", dd(star0), "first_seen", seen, "d", dd(seen), "got", st[0] if len(st) else None,
              "death_after", dead[0] if len(dead) else None, "d@+300", dd(rel[0] + 300), "d@+600", dd(rel[0] + 600), "level_end", int(t["level"][-1]))
