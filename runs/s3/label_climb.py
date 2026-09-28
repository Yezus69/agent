import glob, io, json, sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, ".")
from couch.agent.director import ASK, SCHEMA
from couch.agent.hud import Reader
from couch.agent.s2 import S2

out = Path(sys.argv[1]); n = int(sys.argv[2]); task = Path(sys.argv[3]).read_text().strip()
(out / "director_shots").mkdir(parents=True, exist_ok=True)
(out / "director_task.txt").write_text(task)
reader = Reader("runs/t1/hud/reader.pt")
rng = np.random.default_rng(0)
pool = []
for f in sorted(glob.glob("runs/d1/e4/off/episodes/*.npz") + glob.glob("runs/s3/dev1/episodes/*.npz")):
    z = np.load(f); jp, off, tk = z["jpg"], z["off"], z["tick"]
    fr = [cv2.imdecode(np.frombuffer(bytes(jp[off[k]:off[k + 1]]), np.uint8), cv2.IMREAD_COLOR)[..., ::-1] for k in range(len(tk))]
    course = np.zeros(len(fr), bool)
    for s in range(0, len(fr), 256):
        course[s:s + 256] = np.asarray(reader(np.stack(fr[s:s + 256]))["course"], bool)
    ks = np.flatnonzero(course)
    for k in rng.choice(ks, min(len(ks), 30), replace=False) if len(ks) else []:
        pool.append((f, int(tk[k]), fr[k]))
    print(f, len(ks), flush=True)
pick = rng.choice(len(pool), min(n, len(pool)), replace=False)
s2 = S2(log=str(out / "s2.jsonl"), workers=10)
text = ASK.format(task=task, notes="", w=640, h=480)
futs = []
for j, i in enumerate(pick):
    f, t, img = pool[i]
    name = f"{j:06d}_{Path(f).parent.parent.name}_{Path(f).stem}_t{t:05d}.jpg"
    cv2.imwrite(str(out / "director_shots" / name), np.ascontiguousarray(img[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    futs.append((name, f, t, s2.ask(text, [img], schema=SCHEMA, key=name, scale=2)))
with open(out / "director.jsonl", "a") as fh:
    for name, f, t, fu in futs:
        try:
            a = fu.result(300)
        except Exception:
            a = None
        fh.write(json.dumps({"env": -1, "tick": t, "src": f, "answer": a, "shot": name}) + "\n")
        fh.flush()
print("done", len(futs))
