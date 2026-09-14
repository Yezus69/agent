import time

import numpy as np
import torch

from couch.learn.gate import posterior
from couch.learn.losses import pred_loss


def advance(state, ratio, now, cfg, minimum):
    high = ratio is not None and np.isfinite(ratio) and ratio > cfg["ratio_halve"]
    low = ratio is not None and np.isfinite(ratio) and ratio < cfg["ratio_recover"]
    factor = state.get("overfit_rate_factor", 1.0)
    start = {}
    for key, active, seconds, scale in (("high", high, 300, 0.5), ("low", low, 600, 1.25)):
        name = f"overfit_{key}_since"
        start[name] = state.get(name, now) if active else None
        if active and start[name] is None:
            start[name] = now
        if active and now - start[name] >= seconds:
            factor, start[name] = float(np.clip(factor * scale, minimum, 1)), now
    return dict(start, overfit_ratio=ratio, overfit_rate_factor=factor, overfit_eval_at=now)


@torch.no_grad()
def measure(trainer):
    now, state, lc = time.time(), trainer.metrics, trainer.lc
    if now - state.get("overfit_eval_at", 0.0) < 60:
        return {}
    losses = []
    with (
        torch.random.fork_rng(devices=[trainer.device] if trainer.device.type == "cuda" else []),
        torch.autocast("cuda", torch.bfloat16, enabled=trainer.device.type == "cuda"),
    ):
        for held in (False, True):
            kwargs = dict(trainer.sw, recent_s=int((lc["mixture_recent_min"] - lc["holdout_recent_min"]) * 60))
            win = trainer.replay.sample_windows(
                lc["B"], lc["T"] + lc["T_extra"], lc["burnin"], trainer.rng, **kwargs, recent_frac=1.0, holdout=held
            )
            hz, d = posterior(trainer, win)
            f, c = trainer.student.decoder(trainer.student.aux(hz.flatten(0, 1)))
            targets = [d[k][:, lc["burnin"] :].flatten(0, 1) for k in ("F", "c")]
            losses.append(float(pred_loss(f, targets[0], c, targets[1])))
    train, held = losses
    ratio = held / train if train > 0 and np.isfinite(train + held) else None
    rates = lc["rate_cap_per_s"]
    maximum = rates["first10min"] if len(trainer.replay) / trainer.cfg["runtime"]["tick_hz"] < 600 else rates["after"]
    return dict(advance(state, ratio, now, lc["overfit"], rates["min"] / maximum), pred_train=train, pred_holdout=held)
