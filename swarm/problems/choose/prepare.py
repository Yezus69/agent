"""The moments of ../foresee made over for another question: which way is worth taking? What lies around is told by a pretrained picture net alone (cut.py with OUT ending in _look.pt)
and not by the eyes and the reading of our old brain, which had practised most of the exam games and would know from there what is good and what hurts. Where it wanted to go is left out
for the same reason, and because in a third of the lives a helper had told it.
python prepare.py LOOK.pt...   (needs ../foresee's data)"""
import glob
import hashlib
import importlib.util
import os
import sys

import numpy as np
import torch

OLD, NEW = "/dev/shm/swarm/foresee", "/dev/shm/swarm/choose"


def main(files):
    torch.set_num_threads(16)
    looks = [torch.load(f, map_location="cpu", mmap=True, weights_only=False) for f in files]
    for d, f in zip(looks, files):  # what reading.py made of the pictures
        r = torch.load(f.replace("_look.pt", "_read.pt"), map_location="cpu", mmap=True, weights_only=False)
        assert r["keys"] == d["keys"]
        d["read"] = r["read"]
    where = {k: (n, i) for n, d in enumerate(looks) for i, k in enumerate(d["keys"])}
    os.makedirs(NEW + "/public", exist_ok=True), os.makedirs(NEW + "/private", mode=0o700, exist_ok=True)
    for part in ("public/lessons", "private/open", "private/sealed"):
        x = torch.load(f"{OLD}/{part}.pt", map_location="cpu", mmap=True, weights_only=False)
        at = [where[k] for k in x["key"]]  # every moment must be there
        rows = {n: torch.tensor([j for j, (m, _) in enumerate(at) if m == n]) for n in range(len(looks))}
        take = lambda name: torch.empty(len(at), *looks[0][name].shape[1:], dtype=looks[0][name].dtype).index_copy_(0, torch.cat([rows[n] for n in rows]), torch.cat([looks[n][name][torch.tensor([at[j][1] for j in rows[n]], dtype=torch.long)] for n in rows]))
        new = {k: take(k) for k in ("look", "look_at", "look_ok", "cell", "read", "means", "hint")}
        # the same moments? Two runs of the cut round differently, and then the patches come in another order: so for each place of the first cut the nearest of the second
        ok, there = x["seen_ok"].bool(), new["look_ok"].bool()
        other = torch.nonzero(~((ok == there) & ((x["seen_at"] - new["look_at"]).abs().amax(-1) < 1e-3)).all(1))[:, 0]
        far = [torch.cdist(x["seen_at"][i].float(), new["look_at"][i].float()).masked_fill(~there[i][:, None], 1e9).amin(2).masked_fill(~ok[i], torch.nan).nanmedian(1).values for i in other.split(256)]
        far = torch.cat([*far, torch.zeros(1)]).nan_to_num().max().item()
        print(part, f"in {len(other)} of {len(ok)} moments some places differ from the first cut; the middle one by at most {far:.3f} body heights", flush=True)
        assert far < 0.05, "not the same moments"
        both = torch.cat([new.pop("means"), new.pop("hint")], -2)  # what the booklet says of each button, and what the screen says of it at this moment
        said = both.unflatten(1, (2, -1)).transpose(1, 2)
        new["now"] = new.pop("cell") >= 0
        old = {k: v for k, v in x.items() if k not in ("seen", "seen_at", "seen_ok", "does", "told")}
        out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in old.items()} | new | dict(says=said)
        torch.save(out, f"{NEW}/{part}.pt")
        print(part, len(at), "moments", {k: tuple(v.shape[1:]) for k, v in out.items() if torch.is_tensor(v)}, round(os.path.getsize(f"{NEW}/{part}.pt") / 2**30, 1), "GB", flush=True)


def known():
    """What the old brain itself would have picked, marked like every solution: read by the report, never seen by agents."""
    spec = importlib.util.spec_from_file_location("choose_judge", os.path.dirname(os.path.abspath(__file__)) + "/judge.py")
    judge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(judge)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../foresee")
    said = {}
    for f in glob.glob(OLD + "/cut/*_old.pt"):
        d = torch.load(f, weights_only=False)
        said |= {hashlib.md5(p.numpy().tobytes() + w.numpy().tobytes()).hexdigest(): v.numpy() for p, w, v in zip(d["pads"], d["way"], d["old_worth"])}
    marks = {}
    for e in ("open", "sealed"):
        x = judge.exam(e)
        r = judge.marks(x, None, np.stack([said[k] for k in x["key"]]))
        marks[e] = {k: r.get(k) for k in ("score", "off", "right", "share", "lines")}
        print(e, "the old brain", *r["lines"], sep="\n   ")
    torch.save({"the old brain after 94 hours": marks}, NEW + "/private/refs.pt")


if __name__ == "__main__":
    main(sys.argv[1:]), known()
