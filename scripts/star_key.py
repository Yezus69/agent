import bisect
import glob
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.perception.encoder import Eyes

HUD_ROWS = 2


def frames_of(run):
    files = sorted(glob.glob(str(Path(run) / "archive" / "a*.npz")), key=lambda f: int(re.findall(r"a(\d+)\.npz", f)[-1]))
    starts = [int(re.findall(r"a(\d+)\.npz", f)[-1]) for f in files]

    def frame(t, b):
        j = bisect.bisect_right(starts, t) - 1
        with np.load(files[j]) as z:
            k = (t - starts[j]) * int(z["n"]) + b
            return np.asarray(Image.open(io.BytesIO(z["jpg"][z["off"][k]:z["off"][k + 1]].tobytes())).convert("RGB"))
    return frame


@torch.no_grad()
def vanished(eyes, frame, b, at, before=8, after=8):
    see = lambda ts: torch.nn.functional.normalize(eyes(np.stack([frame(t, b) for t in ts]))[0].float(), dim=-1).view(len(ts), 15, 20, -1)
    pre, post = see(range(at - before, at - 1)), see(range(at + 2, at + after + 1))
    gone = 1 - (pre.mean(0) * post.mean(0)).sum(-1)
    gone[:HUD_ROWS] = -1
    r, c = divmod(int(gone.argmax()), 20)
    return torch.nn.functional.normalize(pre[-3:, r, c].mean(0), dim=-1), (r, c), float(gone.max()), float(gone[HUD_ROWS:].median())


def main():
    run, src, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    dev = torch.device(sys.argv[4] if len(sys.argv) > 4 else "cuda:0")
    stars = [json.loads(l) for l in open(run / "events.jsonl") if '"star"' in l]
    stars = [e for e in stars if e.get("kind") == "star"]
    eyes, frame = Eyes(dev, batch_size=16), frames_of(run)
    keys, rows = [], []
    for e in stars:
        k, rc, g, med = vanished(eyes, frame, int(e["body"]), int(e["at"]))
        keys.append(k.cpu())
        rows.append({"body": e["body"], "at": e["at"], "patch": rc, "change": round(g, 3), "median_change": round(med, 3)})
    s = torch.load(src, map_location="cpu", weights_only=False)
    s["net"]["fast_star"] = torch.stack(keys)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(s, out)
    print(json.dumps({"stars": rows, "from": str(run), "net": str(src), "out": str(out)}))


if __name__ == "__main__":
    main()
