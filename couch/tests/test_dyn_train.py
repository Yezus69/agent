import json
import shutil
import sys

import numpy as np
import torch

from couch.agent.motor import DEATH, H, Store, layout
from scripts import dyn_train


FACTORS = [25, 2, 2]


def source(root, n=6, rows=72):
    root.mkdir()
    (root / "meta.json").write_text(json.dumps({"n": n, "factors": FACTORS, "stride": 1}))
    cols = layout(FACTORS)
    for key in ("tok", "foot", "pad", "flag", "tick", "y", "ev"):
        dtype, shape = cols[key]
        value = np.zeros((rows, n, *shape), dtype=dtype)
        if key == "tick":
            value[:] = np.arange(rows)[:, None]
        if key == "foot":
            value[..., 0] = np.arange(rows)[:, None]
            value[..., 1] = 100
            value[..., 2:4] = 1
        if key == "pad":
            value[..., 0] = np.arange(rows)[:, None] % 25
            value[..., 1:] = (np.arange(rows)[:, None, None] + np.arange(n)[None, :, None]) % 2
        if key == "y":
            value[..., 0] = np.array(Store.SLOTS)[None, None] + 1
            value[:, :, 1] = np.inf
        if key == "flag":
            value[35, 0] = 1
        if key == "ev":
            value[37, 1] = DEATH
        value.tofile(root / f"{key}.bin")
    return root


def test_aligned_windows_exclude_cuts_and_held_bodies(tmp_path):
    s = dyn_train.Source(source(tmp_path / "store"))
    t, b = s.index["train"].T
    assert (b != 5).all()
    assert (s.seg[t - 2, b] == s.seg[t + H, b]).all()
    assert not ((b == 0) & (t - 2 < 35) & (t + H >= 35)).any()
    assert not ((b == 1) & (t - 2 < 38) & (t + H >= 38)).any()
    batch = s.batch(s.index["train"][:20])
    anchors = batch["foot"][:, -1, 0]
    np.testing.assert_equal(batch["prev"][:, :, 0], (anchors[:, None] + [-2, -1]) % 25)
    np.testing.assert_equal(batch["fut"][:, :, 0], (anchors[:, None] + np.arange(H)) % 25)
    np.testing.assert_equal(batch["after"][:, :, 0], anchors[:, None] + np.arange(1, H + 1))
    assert (s.index["held"][:, 1] == 5).all()


def test_matched_batches_and_shuffle_preserve_all_but_future_actions(tmp_path):
    a, b = source(tmp_path / "a"), source(tmp_path / "b", rows=108)
    r = dyn_train.Replay([a, b], weights=[1, 1])
    x, y = r.batch(256, 7, 90), r.batch(256, 7, 90)
    assert all(torch.equal(x[k], y[k]) for k in x)
    z = dyn_train.shuffle_future(y, 7, 90)
    assert all(torch.equal(x[k], z[k]) for k in x if k != "fut")
    rows = lambda p: sorted(tuple(v.flatten().tolist()) for v in p)
    assert rows(x["fut"]) == rows(z["fut"])
    assert not torch.equal(x["fut"], z["fut"])
    assert 0.35 < float((x["ids"][:, 0] == 0).float().mean()) < 0.65


class TinyDyn(torch.nn.Module):
    def __init__(self, factors):
        super().__init__()
        self.factors = factors
        self.net = torch.nn.Linear(sum(factors), 3)
        self.drop = torch.nn.Dropout(0.3)

    def forward(self, tok, prev, foot, fut):
        return self.net(self.drop(fut)), None


def test_missing_labels_finite_and_resume_preserves_optimizer_and_rng(tmp_path, monkeypatch):
    root = source(tmp_path / "store")
    init = tmp_path / "parent.pt"
    torch.manual_seed(4)
    torch.save({"dyn": TinyDyn(FACTORS).state_dict(), "steps": 123}, init)
    monkeypatch.setattr(dyn_train, "Dyn", TinyDyn)
    def run(out, steps):
        monkeypatch.setattr(sys, "argv", ["dyn_train.py", "--stores", str(root), "--init", str(init), "--out", str(out),
                          "--steps", str(steps), "--device", "cpu", "--batch", "8", "--eval-batches", "1", "--save-every", "1"])
        dyn_train.main()
        return torch.load(out, map_location="cpu", weights_only=False)
    complete = run(tmp_path / "complete.pt", 4)
    partial = run(tmp_path / "resumed.pt", 2)
    snapshot_path = tmp_path / "resumed_u00002.pt"
    snapshot_hash = dyn_train.digest(snapshot_path)
    assert snapshot_hash == dyn_train.digest(tmp_path / "resumed.pt")
    snapshot = torch.load(snapshot_path, map_location="cpu", weights_only=False)
    assert snapshot["updates"] == 2 and snapshot["steps"] == 125 and "opt" in snapshot and "provenance" in snapshot
    resumed = run(tmp_path / "resumed.pt", 4)
    assert dyn_train.digest(snapshot_path) == snapshot_hash
    shutil.copyfile(snapshot_path, tmp_path / "fork.pt")
    fork = run(tmp_path / "fork.pt", 4)
    assert partial["steps"] == 125
    assert resumed["steps"] == complete["steps"] == 127
    assert resumed["updates"] == 4
    assert all(torch.equal(v, resumed["dyn"][k]) for k, v in complete["dyn"].items())
    assert all(torch.equal(v, fork["dyn"][k]) for k, v in complete["dyn"].items())
    for k, v in complete["opt"]["state"].items():
        assert all(torch.equal(x, resumed["opt"]["state"][k][name]) for name, x in v.items())
    assert torch.equal(complete["torch_rng"], resumed["torch_rng"])
