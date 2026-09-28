import json
import sys
from pathlib import Path

sys.path.insert(0, "scripts")

import forward as fw
from couch.agent.forward import Forward

if __name__ == "__main__":
    real, shuf, out = sys.argv[1:4]
    held = {"held_b1": sorted(Path("runs/b1/cache").glob("c2_e2*.npz")), "held_b2": sorted(Path("runs/b2/cache").glob("p2_e2[0-3]_*.npz"))}
    nets = {"real": (Forward.load(real), False), "shuffled_model": (Forward.load(shuf), True), "base": (Forward.load("runs/b1/fm2/forward.pt"), False)}
    res = {s: fw.report(nets, fw.gpu(fw.build(f, 40, 0, 0, 2, 12))) for s, f in held.items()}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
