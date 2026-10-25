import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from couch.agent.motor import DEATH, EXIT, H, Dyn, Store, layout, onehot


def digest(path, sample=False):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if sample:
            h.update(f.read(1024 * 1024))
            f.seek(max(0, os.path.getsize(path) - 1024 * 1024))
            h.update(f.read())
        else:
            for b in iter(lambda: f.read(1024 * 1024), b""):
                h.update(b)
    return h.hexdigest()


class Source:
    def __init__(self, root, hold=6):
        self.root = Path(root).resolve()
        meta = json.loads((self.root / "meta.json").read_text())
        if meta.get("layout", 1) != 1 or meta.get("stride", 1) != 1:
            raise ValueError(f"requires per-tick camera-compensated Store labels: {self.root}")
        self.n, self.factors = meta["n"], meta["factors"]
        cols = layout(self.factors)
        self.data, files = {}, {}
        for c in ("tok", "foot", "pad", "flag", "tick", "y", "ev", "continuity_id"):
            p = self.root / f"{c}.bin"
            if c in ("ev", "continuity_id") and not p.exists():
                continue
            dt, shape = (np.int64, ()) if c == "continuity_id" else cols[c]
            size = self.n * np.dtype(dt).itemsize * int(np.prod(shape))
            rows = p.stat().st_size // size
            if rows == 0:
                raise ValueError(f"empty source column: {p}")
            self.data[c] = np.memmap(p, dt, "r", shape=(rows, self.n, *shape))
            files[c] = {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns,
                        "sample_sha256" if c == "tok" else "sha256": digest(p, sample=c == "tok")}
        self.rows = min(len(v) for v in self.data.values())
        if self.rows <= H + 3:
            raise ValueError(f"source too short: {self.root}")
        d, R = self.data, self.rows
        cut = np.array(d["flag"][:R], dtype=bool)
        cut[1:] |= np.diff(d["tick"][:R], axis=0) != 1
        if "continuity_id" in d:
            cut[1:] |= np.diff(d["continuity_id"][:R], axis=0) != 0
        if "ev" in d:
            cut[1:] |= (d["ev"][:R - 1] & (DEATH | EXIT)) != 0
        self.seg = np.cumsum(cut, axis=0)
        t = np.arange(2, R - H)
        ok = self.seg[t - 2] == self.seg[t + H]
        ok &= np.isfinite(d["y"][t, :, :, 0]).any(-1) & (d["foot"][t, :, 2] > 0.5)
        held = np.arange(self.n) % hold == hold - 1 if hold else np.zeros(self.n, bool)
        self.index = {name: np.column_stack(np.nonzero(ok & b[None])) for name, b in (("train", ~held), ("held", held))}
        for ix in self.index.values():
            ix[:, 0] += 2
        self.info = {"path": str(self.root), "rows": R, "n": self.n, "factors": self.factors,
                     "meta_sha256": digest(self.root / "meta.json"), "files": files,
                     "anchors": {k: len(v) for k, v in self.index.items()}}

    def batch(self, ix):
        t, b = ix.T
        d = self.data
        gather = lambda c, off: np.asarray(d[c][t[:, None] + np.asarray(off)[None], b[:, None]])
        return {"tok": gather("tok", (-2, -1, 0)), "foot": gather("foot", (-2, -1, 0)).astype(np.float32),
                "prev": gather("pad", (-2, -1)).astype(np.int64), "fut": gather("pad", np.arange(H)).astype(np.int64),
                "y": np.asarray(d["y"][t, b], np.float32), "after": gather("foot", np.arange(1, H + 1)).astype(np.float32)}


class Replay:
    def __init__(self, sources, hold=6, weights=None):
        self.src = [Source(p, hold) for p in sources]
        self.factors = self.src[0].factors
        if any(s.factors != self.factors for s in self.src):
            raise ValueError("incompatible controller factors")
        self.ends = {k: np.cumsum([len(s.index[k]) for s in self.src]) for k in ("train", "held")}
        if not self.ends["train"][-1]:
            raise ValueError("no valid training anchors")
        self.weights = None if weights is None else np.asarray(weights, dtype=np.float64)
        if self.weights is not None:
            if len(self.weights) != len(self.src) or not np.isfinite(self.weights).all() or (self.weights <= 0).any():
                raise ValueError("one positive finite source weight is required per source")
            if any(not len(s.index["train"]) for s in self.src):
                raise ValueError("weighted source has no valid training anchors")
            self.weights /= self.weights.sum()

    def batch(self, size, seed, step, split="train", source=None):
        end = self.ends[split]
        if not end[-1]:
            raise ValueError(f"no valid {split} anchors")
        rng = np.random.default_rng([seed, step, int(split == "held")])
        if source is not None:
            if not len(self.src[source].index[split]):
                raise ValueError(f"source {source} has no valid {split} anchors")
            sid = np.full(size, source)
            rows = rng.integers(len(self.src[source].index[split]), size=size) + (end[source - 1] if source else 0)
        elif self.weights is not None and split == "train":
            sid = rng.choice(len(self.src), size, p=self.weights)
            rows = np.array([rng.integers(len(self.src[i].index[split])) + (end[i - 1] if i else 0) for i in sid])
        else:
            rows = rng.integers(0, end[-1], size)
            sid = np.searchsorted(end, rows, side="right")
        parts, order, ids = [], [], []
        for i, s in enumerate(self.src):
            at = np.flatnonzero(sid == i)
            if len(at):
                ix = s.index[split][rows[at] - (end[i - 1] if i else 0)]
                parts.append(s.batch(ix))
                order.extend(at)
                ids.append(np.column_stack((np.full(len(at), i), ix)))
        back = np.argsort(order)
        return {k: torch.from_numpy(np.concatenate([x[k] for x in parts])[back]) for k in parts[0]} | {
            "ids": torch.from_numpy(np.concatenate(ids)[back])}


def shuffle_future(batch, seed, step):
    rng = np.random.default_rng([seed, step, 971])
    order = rng.permutation(len(batch["fut"]))
    if len(order) < 2:
        raise ValueError("action shuffle requires at least two samples")
    perm = np.empty_like(order)
    perm[order] = np.roll(order, 1)
    return batch | {"fut": batch["fut"][torch.as_tensor(perm, device=batch["fut"].device)]}


def loss(model, batch):
    b = batch
    prev = torch.cat([onehot(b["prev"][:, i], model.factors) for i in range(2)], -1)
    o, _ = model(b["tok"], prev, torch.nan_to_num(b["foot"]), onehot(b["fut"], model.factors))
    o, y, fu = o.float(), b["y"], b["after"]
    visible = b["foot"][:, -1, 2] > 0.5
    mask = torch.isfinite(y).all(-1) & visible[:, None]
    target_y = torch.nan_to_num(y, nan=0, posinf=0, neginf=0)
    scale = torch.linspace(8, 60, H, device=o.device)[list(Store.SLOTS)]
    pred = o[:, list(Store.SLOTS), :2]
    lp = (F.smooth_l1_loss(pred / scale[None, :, None], target_y / scale[None, :, None], reduction="none").sum(-1) * mask).sum() / mask.sum().clamp_min(1)
    valid = torch.isfinite(fu[..., 3:5]).all(-1) & (fu[..., 2] > 0.5) & visible[:, None]
    target = torch.nan_to_num(fu[..., 3] + fu[..., 4]).clamp(0, 1)
    ls = (F.binary_cross_entropy_with_logits(o[..., 2], target, reduction="none") * valid).sum() / valid.sum().clamp_min(1)
    err = ((pred - target_y).norm(dim=-1) * mask).sum() / mask.sum().clamp_min(1)
    return lp + ls, {"pixel_loss": float(lp.detach()), "support_loss": float(ls.detach()), "pixel_error": float(err.detach()), "labels": int(mask.sum())}


def save(path, model, opt, step, updates, provenance, snapshot=False):
    tmp = path.with_suffix(path.suffix + ".tmp")
    dev = next(model.parameters()).device
    torch.save({"dyn": model.state_dict(), "opt": opt.state_dict(), "steps": step, "updates": updates,
                "provenance": provenance, "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None}, tmp)
    os.replace(tmp, path)
    if snapshot:
        target = path.with_name(f"{path.stem}_u{updates:05d}{path.suffix}")
        if target.exists():
            if digest(target) != digest(path):
                raise FileExistsError(f"refusing to overwrite a different saved update: {target}")
        else:
            temp = target.with_suffix(target.suffix + ".tmp")
            shutil.copyfile(path, temp)
            os.replace(temp, target)
        return target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stores", required=True, help="explicit comma-separated own-experience Store directories")
    ap.add_argument("--source-weights", default="", help="comma-separated sampling weights; default uniform over valid anchors")
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True, help="checkpoint file; an existing output resumes optimizer, steps and RNG")
    ap.add_argument("--steps", type=int, required=True, help="total continuation updates in this lineage, including resumed updates")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--hold", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--shuffle-actions", type=int, choices=(0, 1), default=0)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--eval-batches", type=int, default=8)
    a = ap.parse_args()
    if a.steps < 1 or a.minutes <= 0 or a.batch < 2 or a.hold == 1 or a.hold < 0 or a.save_every < 1:
        ap.error("positive budgets, batch >= 2, hold 0 or >= 2 and positive save interval required")
    started = time.monotonic()
    dev, out, parent = torch.device(a.device), Path(a.out).resolve(), Path(a.init).resolve()
    if out == parent:
        raise ValueError("output must not overwrite its parent")
    torch.manual_seed(a.seed)
    replay = Replay([p for p in a.stores.split(",") if p], a.hold, [float(x) for x in a.source_weights.split(",")] if a.source_weights else None)
    provenance = {"parent": str(parent), "parent_sha256": digest(parent), "sources": [s.info for s in replay.src],
                  "seed": a.seed, "hold": a.hold, "batch": a.batch, "lr": a.lr, "shuffle_actions": a.shuffle_actions,
                  "source_weights": replay.weights.tolist() if replay.weights is not None else None,
                  "target": "Store camera-compensated displacement and visible standing-or-airborne probability; no future-frame conditioning"}
    resume = out.exists()
    state = torch.load(out if resume else parent, map_location="cpu", weights_only=False)
    if resume and state.get("provenance") != provenance:
        raise ValueError("resume provenance differs; use the same frozen sources and training settings")
    model = Dyn(replay.factors).to(dev)
    model.load_state_dict(state.get("dyn", state))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    resumed_opt = "opt" in state
    if resumed_opt:
        opt.load_state_dict(state["opt"])
        if any(g["lr"] != a.lr for g in opt.param_groups):
            raise ValueError("requested learning rate differs from preserved optimizer; supply its existing learning rate")
    step, updates = int(state.get("steps", 0)), int(state.get("updates", 0)) if resume else 0
    if resume:
        torch.set_rng_state(state["torch_rng"])
        if dev.type == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], dev)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    log = open(out.with_suffix(".jsonl"), "a", buffering=1)
    def emit(**row):
        row = {"time": time.time(), "step": step, "updates": updates} | row
        line = json.dumps(row)
        log.write(line + "\n")
        print(line, flush=True)
    def evaluate():
        if not a.eval_batches or not replay.ends["held"][-1]:
            return
        model.eval()
        with torch.no_grad():
            for si, src in enumerate(replay.src):
                if not len(src.index["held"]):
                    continue
                values = []
                for i in range(a.eval_batches):
                    b = {k: v.to(dev) for k, v in replay.batch(a.batch, a.seed + 1, i, "held", si).items()}
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        _, metrics = loss(model, b)
                    values.append(metrics)
                emit(event="held", source=str(src.root), batches=len(values), **{k: float(np.mean([v[k] for v in values])) for k in values[0]})
        model.train()
    emit(event="start", resumed=resume, optimizer_resumed=resumed_opt, parent_steps=step - updates, sources=provenance["sources"])
    evaluate()
    model.train()
    try:
        while updates < a.steps and time.monotonic() - started < a.minutes * 60:
            b = replay.batch(a.batch, a.seed, updates)
            original = b["fut"]
            if a.shuffle_actions:
                b = shuffle_future(b, a.seed, updates)
            changed = float((b["fut"] != original).any(-1).any(-1).float().mean())
            b = {k: v.to(dev) for k, v in b.items()}
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                value, metrics = loss(model, b)
            if not torch.isfinite(value):
                raise FloatingPointError("non-finite training loss")
            opt.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step, updates = step + 1, updates + 1
            if updates % 100 == 0 or updates == 1:
                emit(event="step", shuffled_sequence_share=changed, **metrics)
            if updates % a.save_every == 0:
                snapshot = save(out, model, opt, step, updates, provenance, snapshot=True)
                emit(event="save", latest=str(out), snapshot=str(snapshot))
    finally:
        save(out, model, opt, step, updates, provenance)
    evaluate()
    emit(event="end", reason="steps" if updates >= a.steps else "time", elapsed_s=time.monotonic() - started)
    log.close()


if __name__ == "__main__":
    if not {"-h", "--help"} & set(__import__("sys").argv) and f"/runs/lab/{__import__('os').environ.get('LAB_CARD', '-')}/" not in str(__import__("pathlib").Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card> (AGENTS.md, protocol 2)")
    main()
