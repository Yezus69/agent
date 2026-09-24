import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from couch.agent.avatar import Avatar, Grounder, fit
from couch.agent.signals import Eyes
from couch.configs import load

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--game", default="sm64")
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=600)
    a = p.parse_args()
    text = load(a.game)["avatar"]
    rng = np.random.default_rng(0)
    frames = []
    for q in sorted(q for r in a.runs for q in (Path(r) / "episodes").glob("e??_?????.npz")):
        z = np.load(q)
        n = len(z["film_tick"]) if "film_tick" in z.files else 0
        for k in rng.choice(n, min(6, n), replace=False) if n else []:
            frames.append(np.asarray(Image.open(io.BytesIO(z["film_jpg"][z["film_off"][k]:z["film_off"][k + 1]].tobytes())).convert("RGB")))
    frames = [frames[i] for i in rng.permutation(len(frames))[: a.frames]]
    boxes = Grounder("cuda")(frames, text)
    torch.cuda.empty_cache()
    eyes = Eyes("cuda", (240, 320), batch_size=1)
    P = torch.cat([eyes(torch.from_numpy(np.stack(frames[s:s + 32])).cuda())[0].cpu() for s in range(0, len(frames), 32)]).float().numpy()
    cut = int(len(frames) * 0.8)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(fit(P[:cut], boxes[:cut], (240, 320)), a.out)
    feet, ok = Avatar(a.out, "cuda").feet(torch.from_numpy(P[cut:]).cuda())
    err = [np.hypot(f[0] - (b[0] + b[2]) / 2, f[1] - b[3]) for b, f, o in zip(boxes[cut:], feet.cpu().numpy(), ok.cpu().numpy()) if b is not None and o]
    print(json.dumps({"frames": len(frames), "boxed": sum(b is not None for b in boxes), "held_out_feet_median_px": float(np.median(err)) if err else None}))
