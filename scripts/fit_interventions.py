"""Estimate heterogeneous effects on a vector of previously verified outcomes from independent launches."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from couch.brain.action_effects import center
from couch.brain.cawl_schema import draw
from couch.brain.intervention_value import estimate


def labels(hits, tick, body, persistence):
    """A new view must be confirmed entirely after the action, with no prior detection in context."""
    if persistence < 1 or (tick + persistence >= len(hits)).any():
        raise ValueError("invalid outcome interval")
    if hits.dtype != np.bool_ or hits.ndim != 3:
        raise ValueError("expected per-frame boolean outcomes")
    t = np.arange(len(hits))[:, None]
    observed = hits[:, body]
    old = (observed & (t <= tick)[..., None]).any(0)
    new = (observed & (t >= tick + persistence)[..., None]).any(0)
    return new & ~old


def calibration_rates(folder, persistence):
    counts = []
    for archive in sorted(folder.glob("batch*/transitions.npz")):
        with np.load(archive) as data:
            control = data["action"] == 0
            tick, body = data["tick"][control], data["body"][control]
        hits = np.load(archive.parent / "hits.npy")
        eligible = ~(hits[:, body] & (np.arange(len(hits))[:, None] <= tick)[..., None]).any(0)
        new = labels(hits, tick, body, persistence)
        counts.append(np.stack((new.sum(0), eligible.sum(0))))
    successes, total = np.sum(counts, axis=0)
    return successes / np.maximum(total, 1)


def choose_keys(bank, folder, persistence):
    rates = calibration_rates(folder, persistence)
    keys = []
    for record, rate in zip(bank["outcomes"], rates, strict=True):
        sweep = record["train_lolo_metrics"]["live_camera_challenge"]
        if "is_pit_stuck_or_closeup" not in record or not sweep["cam_sweep_elig"]:
            raise ValueError("outcome audit incomplete")
        if .1 <= rate <= .6 and not record["is_pit_stuck_or_closeup"] and not sweep["cam_sweep_flips"]:
            keys.append(record["key"])
    return keys


def load_set(folder, persistence, keys):
    blocks = []
    signatures = set()
    seeds = set()
    members = sorted(folder.glob("batch*/transitions.npz"))
    if not members:
        raise ValueError(f"no decision windows in {folder}")
    for archive in members:
        d = archive.parent
        f = torch.load(d / "features.pt", weights_only=True, map_location="cpu")
        meta = json.loads((d / "hits_meta.json").read_text())
        cfg = json.loads((d / "config.json").read_text())
        if cfg["seed"] in seeds:
            raise ValueError("repeated launch batch")
        seeds.add(cfg["seed"])
        signatures.add((f.pop("encoder"), f.pop("player"), meta["bank_sha256"], cfg["horizon"]))
        body, tick = f["body"].numpy(), f["tick"].numpy()
        if len(np.unique(body)) != len(body):
            raise ValueError("use one assignment per independent game")
        hits = np.load(d / "hits.npy")
        if not (len(hits)-1-tick == cfg["horizon"]).all():
            raise ValueError("different lengths of follow-up")
        active = [meta["keys"].index(k) for k in keys]
        f["target"] = torch.tensor(labels(hits, tick, body, persistence)[:, active])
        blocks.append(f)
    if len(signatures) != 1:
        raise ValueError("multiple encoder, player, detector or follow-up conditions")
    result = {key: torch.cat([f[key] for f in blocks]) for key in blocks[0]}
    return result, signatures.pop(), seeds


class Ridge:
    """Solve a ridge regression in the dual, minimizing leave-one-launch-out error."""

    def __init__(self, kernel, y, penalty=None):
        self.kernel = kernel
        if penalty is None:
            eigen, basis = torch.linalg.eigh(kernel)
            eigen = eigen.clamp_min(0)
            projection = basis.T @ y
            squared = basis.square()

            def objective(log_penalty):
                inverse = 1 / (eigen + np.exp(log_penalty))
                weights = basis @ (inverse[:, None] * projection)
                diagonal = squared @ inverse
                return (weights / diagonal[:, None]).square().mean().item()

            bound = np.log(max(eigen[-1].item(), 1))
            solved = minimize_scalar(objective, bounds=(bound-20, bound+10), method="bounded")
            penalty = float(np.exp(solved.x))
        self.penalty = penalty
        k = kernel.clone()
        k.diagonal().add_(penalty)
        self.inverse = torch.cholesky_inverse(torch.linalg.cholesky(k))
        self.a = self.inverse @ y
        # Exact deletion residual for a fixed kernel and penalty.
        self.residual = self.a / self.inverse.diagonal()[:, None]

    def perturb(self, signs):
        changes = self.residual.unsqueeze(0) * signs[..., None]
        return self.inverse @ changes


def coefficients(x, action, alpha):
    """Primal weights for a product kernel. No training examples or lookup tables are deployed."""
    return torch.einsum("ni,nj,...ng->...ijg", x, action, alpha)


def fit_nuisance(x, y):
    k = x @ x.T
    fit = Ridge(k, y)
    weights = x.T @ fit.a
    return weights, fit.residual, fit.penalty


def treatment(vision, controls, edits, mu, selections, residual, penalties=None, signs=None):
    m = len(controls)
    a = center(edits, mu)[torch.arange(m, device=edits.device), selections.long()]
    ka = a @ a.T
    blind = Ridge((controls @ controls.T)*ka, residual, penalties[0] if penalties else None)
    correction = Ridge((vision @ vision.T)*ka, blind.residual, penalties[1] if penalties else None)
    model = dict(blind=coefficients(controls, a, blind.a), interaction=coefficients(vision, a, correction.a))
    if signs is not None:
        # Launch-level multiplier perturbations screen unreliable choices in the live trial.
        coarse = blind.perturb(signs)
        detail = correction.perturb(signs) - correction.inverse @ (blind.kernel @ coarse)
        model["draws"] = torch.cat((coefficients(controls, a, coarse), coefficients(vision, a, detail)), 1)
    return model, (blind.penalty, correction.penalty)


def features(data, device):
    return tuple(data[k].to(device, dtype=torch.float64) for k in ("vision", "controls", "edits", "mu"))


def risks(data, model):
    args = features(data, model["base"].device)
    value, blind, conditional = estimate(*args, model)
    action = data["action"].long().to(value.device)
    ix = torch.arange(len(action), device=value.device)
    residual = data["target"].to(value) - value
    remain = residual - blind[ix, action]
    return torch.stack([residual.square(), remain.square(), (remain - conditional[ix, action]).square()], 1)


def report(scores, redraws, rng):
    actual = scores.mean(-1)
    null = redraws.mean((0, 2))
    result = dict(error=actual.mean(0).tolist(), refitted_null=float(null.mean()))
    ix = rng.integers(len(actual), size=(5000, len(actual)))
    for name, comparison in [("no_effect", actual[:, 0]), ("blind", actual[:, 1]), ("redraw", null)]:
        diff = comparison - actual[:, 2]
        lo, hi = np.quantile(diff[ix].mean(1), [.025, .975])
        result[name] = dict(gain=float(diff.mean()), interval=[float(lo), float(hi)])
    result["null_no_worse"] = int((redraws.mean((1, 2)) <= actual[:, 2].mean()).sum())
    return result


def run(args):
    bank = json.loads((args.bank / "outcomes.json").read_text())
    keys = choose_keys(bank, args.calibration, args.persistence)
    if not keys:
        raise ValueError("no eligible goals")
    data, signature, seeds = load_set(args.training, args.persistence, keys)
    test, other, test_seeds = load_set(args.validation, args.persistence, keys)
    if signature != other or seeds & test_seeds or signature[2] != bank["bank_sha256"]:
        raise ValueError("different conditions or contaminated evaluation")
    args.out.mkdir(exist_ok=False, parents=True)
    rng = np.random.default_rng(args.seed)
    vision, controls, edits, mu = features(data, args.device)
    y = data["target"].to(vision)
    baseline, residual, shrink = fit_nuisance(torch.cat((controls, vision), 1), y)
    signs = torch.tensor(rng.choice([-1., 1.], (args.draws, len(y))), device=args.device)
    model, penalties = treatment(vision, controls, edits, mu, data["action"].to(args.device), residual, signs=signs)
    model["base"] = baseline
    stored = {k: v.float().cpu().contiguous() for k, v in model.items()}
    torch.save(dict(weights=stored, keys=keys, signature=signature), args.out / "value.pt")
    losses = risks(test, model).cpu().numpy()
    print("eligible", keys, "rates", y.mean(0).tolist(), "penalties", shrink, penalties, flush=True)
    nulls = []
    for _ in range(args.redraws):
        assigned = torch.tensor(draw(data["mu"].numpy(), rng), device=args.device)
        fake, _ = treatment(vision, controls, edits, mu, assigned, residual)
        fake["base"] = baseline
        nulls.append(risks(test, fake)[:, 2].cpu().numpy())
    nulls = np.stack(nulls)
    np.savez_compressed(args.out/"metrics.npz", losses=losses, nulls=nulls)
    result = report(losses, nulls, rng)
    result.update(training=len(y), validation=len(losses), keys=keys, penalties=[shrink, *penalties],
                  redraws=len(nulls), signature=signature)
    print(json.dumps(result), flush=True)
    (args.out / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--redraws", type=int, default=32)
    p.add_argument("--draws", type=int, default=16)
    p.add_argument("--persistence", type=int, required=True)
    torch.set_num_threads(4)
    run(p.parse_args())
