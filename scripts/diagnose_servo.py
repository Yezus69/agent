import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from couch.adapter.sm64 import SPEC
from couch.configs import load
from couch.memory.replay import Replay
from couch.perception.servo import Effects, phi


class Initialized(Effects):
    def update(self, target, active, exposure, ambiguous):
        first, initial = self.count == 0, self.total == 0
        delta = torch.stack([(target[2] + self.cfg["area_eps"]).log(), target[0], target[1]]) - self.prev
        sample = (self.actions == exposure).all(-1) & active & (target[3] == 0) & self.prev_valid & ~ambiguous
        super().update(target, active, exposure, ambiguous)
        self.mean.copy_(torch.where((sample & first & (self.count > 0))[:, None], delta, self.mean))
        self.persist.copy_(torch.where((sample & initial)[:, None], delta, self.persist))


class Normalized(Effects):
    def estimate(self):
        c = self.cfg["persistent_prior_count"]
        mean = self.mean / (1 - self.cfg["ema"] ** self.count[:, None]).clamp_min(1 - self.cfg["ema"])
        prior = self.persist / (1 - self.cfg["persistent_ema"] ** self.total[:, None]).clamp_min(
            1 - self.cfg["persistent_ema"]
        )
        return torch.where(
            self.trusted[:, None], (self.count[:, None] * mean + c * prior) / (self.count[:, None] + c), 0
        )


def statistics(rows):
    return (
        dict(
            n=len(rows),
            mae_logarea_cx_cy=rows[:, :3].mean(0).tolist(),
            phi_mae=float(rows[:, 3].mean()),
            phi_sign_accuracy=float(rows[:, 4].mean()),
            effect_norm=float(rows[:, 5].mean()),
            observed_norm=float(rows[:, 6].mean()),
        )
        if len(rows)
        else dict(n=0)
    )


def diagnose(path):
    cfg, r = load("sm64")["perception"]["servo"], Replay.open(path)
    n, x = len(r), r.m
    if x["a_exposure"].shape[1] != len(SPEC.names["btn"]) + 1:
        raise ValueError("Expected an SM64 replay")
    target, template = np.array(x["tfeats"][:n, 0]), np.array(x["tgt_feat"][:n, 0])
    active = x["tgt_mask"][:n, 0].astype(bool)
    tracked = active & (target[:, 3] == 0)
    changed = np.r_[True, (template[1:] != template[:-1]).any(1)]
    support = np.rint(target[tracked, 2] * r.m["F"].shape[1]).astype(int)
    out = dict(
        source=str(Path(path).resolve()),
        recorded_at_utc=datetime.fromtimestamp((Path(path) / "n.bin").stat().st_mtime, timezone.utc).isoformat(),
        evaluated_at_utc=datetime.now(timezone.utc).isoformat(),
        ticks=n,
        method="Sequential pre-update one-tick predictions using a_exposure; both endpoints tracked, same template, "
        "unambiguous, exactly one table control. Updates follow predictions. Same-template reboxes are not observable.",
        cfg=cfg,
        tracker=dict(
            active_ticks=int(active.sum()),
            tracked_ticks=int(tracked.sum()),
            same_template_tracked_pairs=int((tracked[1:] & tracked[:-1] & ~changed[1:]).sum()),
            template_changes=int(changed[1:].sum()),
            area_patch_counts={str(k): int((support == k).sum()) for k in range(5)},
            area_above_four_patches=int((support > 4).sum()),
        ),
        estimates={},
    )

    def potential(y):
        return phi(np.clip(np.exp(y[0]) - cfg["area_eps"], 0, 1), np.clip(y[1], 0, 1), np.clip(y[2], 0, 1))

    for name, cls in (("zero", Effects), ("first_sample", Initialized), ("normalized", Normalized)):
        e, rows, counts, samples = cls(cfg, SPEC), [], [], []
        for t in range(n):
            if changed[t]:
                e.reset()
            if not active[t] and not e.prev_valid:
                continue
            tg, act = torch.from_numpy(target[t]), torch.tensor(active[t])
            exposure, ambiguous = torch.tensor(x["a_exposure"][t].copy()), torch.tensor(bool(x["ambiguous"][t]))
            y = torch.stack([(tg[2] + cfg["area_eps"]).log(), tg[0], tg[1]])
            indices = torch.nonzero((e.actions == exposure).all(-1), as_tuple=True)[0]
            if act and tg[3] == 0 and e.prev_valid and not ambiguous and len(indices):
                i = int(indices[0])
                before, truth, estimate = e.prev.numpy().copy(), y.numpy(), e.estimate()[i].numpy()
                actual, predicted = (
                    potential(truth) - potential(before),
                    potential(before + estimate) - potential(before),
                )
                rows.append(
                    [
                        *np.abs(truth - before - estimate),
                        abs(actual - predicted),
                        np.sign(actual) == np.sign(predicted),
                        np.linalg.norm(estimate),
                        np.linalg.norm(truth - before),
                    ]
                )
                counts.append(float(e.count[i]))
                samples.append(int(x["t"][t]))
            e.update(tg, act, exposure, ambiguous)
        rows, counts = np.asarray(rows), np.asarray(counts)
        out["estimates"][name] = dict(
            all=statistics(rows),
            observed_control=statistics(rows[counts > 0]),
            new_control=statistics(rows[counts == 0]),
            trust_resets=int(e.resets.sum()),
            median_per_target_count=float(np.median(counts)) if len(counts) else None,
            first_sample_t=samples[0] if samples else None,
            last_sample_t=samples[-1] if samples else None,
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("replay", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = json.dumps(diagnose(args.replay), indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result)
    print(result)
