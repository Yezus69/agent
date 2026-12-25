"""What is known without this team: a rule of thumb, the old brain, and lines through the other ways of the same moment, marked like every solution, moment by moment.
python refs.py OLD.pt...   (what cut.py wrote for OUT names ending in _old.pt) -> DATA/private/refs.pt, read by the report; agents never see it"""
import sys

import numpy as np
import torch

import judge
from prepare import stamp
from start import thumb


def main(files):
    torch.set_num_threads(16)
    said, out = {}, {}
    for f in files:
        d = torch.load(f, weights_only=False)
        for i in range(len(d["games"])):
            said[stamp(d, i)] = d["old_way"][i].numpy(), d["old_worth"][i].numpy()
    for name in ("open", "sealed"):
        x = judge.exam(name)
        t = {k: torch.from_numpy(x[k]) for k in ("pads", "trail", "trail_turn", "trail_pads", "trail_ok", "way", "mine")}
        y, m = t["way"][:, :, -1, :2], t["mine"].float()
        push = (t["pads"][..., :2].float() / 100).cumsum(2)[:, :, -1]
        X = torch.cat([push, torch.ones_like(push[..., :1])], -1)
        fit = lambda q: torch.linalg.solve(torch.einsum("nki,nkj,nk->nij", X, X, q) + torch.diag(torch.tensor([0.5, 0.5, 0.1])), torch.einsum("nki,nkj,nk->nij", X, y, q))
        others = torch.stack([(X[:, k : k + 1] @ fit(m * (torch.arange(16) != k)))[:, 0] for k in range(16)], 1)
        old = [said[k] for k in x["key"]]
        ends = lambda e: np.concatenate([np.zeros((len(e), 16, 7, 3), np.float32), np.pad(e.numpy(), ((0, 0), (0, 0), (0, 1)))[:, :, None]], 2).astype(np.float32)
        for who, way, worth in (
            ("the rule of thumb", ends(thumb(t["trail"], t["trail_turn"], (t["pads"], t["trail_pads"]), t["trail_ok"])[0][:, :, -1]), None),
            ("the old brain after 94 hours", np.stack([o[0] for o in old]), np.stack([o[1] for o in old])),
            ("a line through the other ways of the moment", ends(others), None),
        ):
            r = judge.marks(x, way, worth)
            out.setdefault(who, {})[name] = {k: r.get(k) for k in ("score", "off", "right", "share", "lines")}
            print(name, who, *[l.strip()[:330] for l in r["lines"]], sep="\n   ")
    torch.save(out, judge.DATA + "/private/refs.pt")


if __name__ == "__main__":
    main(sys.argv[1:])
