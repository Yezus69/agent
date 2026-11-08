import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from one import Writer, load_net, merge_into, play_args

out, base, parts = Path(sys.argv[1]), Path(sys.argv[2]), [Path(x) for x in sys.argv[3].split(",")]
a = play_args(["--run", str(out), "--ckpt", str(parts[0] / "net.pt"), "--write-from", str(base)] + sys.argv[4:])
dev = torch.device(a.device)
net, s = load_net(a.ckpt, dev)
w = Writer(net, 1, dev, a)
merge_into(w, base, [p / "writer.pt" for p in parts])
w.solve()
out.mkdir(parents=True, exist_ok=True)
torch.save({"kind": "one", "cfg": net.cfg, "net": net.state_dict(), "updates": s.get("updates", 0)}, out / "net.pt")
w.save(out / "writer.pt")
print(w.stats | {"decisions": w.N, "rows": w.rows, "parts": len(parts)})
