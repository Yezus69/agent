import sys
from pathlib import Path

import torch

out, parts = Path(sys.argv[1]), [Path(x) for x in sys.argv[2].split(",")]
cap = int(sys.argv[3]) if len(sys.argv) > 3 else 65536
st = [torch.load(p / "novelty.pt", map_location="cpu", weights_only=False) for p in parts]
R = torch.cat([s["R"] for s in st])
keep = torch.randperm(len(R), generator=torch.Generator().manual_seed(0))[:cap]
raw = [v for s in st for v in s["raw"][-20000 // len(st):]]
out.mkdir(parents=True, exist_ok=True)
torch.save({"R": R[keep].clone(), "seen": sum(int(s["seen"]) for s in st), "raw": raw}, out / "novelty.pt")
print({"parts": len(st), "rows_in": int(len(R)), "kept": int(len(keep)), "seen": sum(int(s["seen"]) for s in st)})
