"""Test whether abstract options predict later opportunities on held-out self-play."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from couch.brain.capability_graph import CapabilityGraph
from couch.brain.skill_inventory import SkillInventory

# Unassisted training batches. Never import later evaluation interventions.
TRAIN_ARCHIVES = (
    "exp01_star_v1_probe",
    "exp02_star_v3_probe",
    "exp02_star_v3_probe_draw2",
    "exp02b_star_v3_probe_cal",
    "exp02b_star_v3_sp1",
    "exp03_star_v4_probe",
    "exp03_star_v4_sp2",
    "exp04_v4_sp3_full_motor",
    "exp05_v5_siglip_obs_sp4",
    "exp06_star_v5_sp5",
)


def load(root, slots):
    rows = []
    seeds = None
    for name in TRAIN_ARCHIVES:
        folder = root / name
        receipt = json.loads((folder / "verification.json").read_text())
        run = json.loads((folder / "run.json").read_text())
        if not (run["blank"] and receipt["verified"] and run["ticks"] == receipt["ticks"]):
            raise ValueError("expected verified blank practice")
        for fn in ("actions.npz", "run.json", "wire.npz"):
            if hashlib.sha256((folder / fn).read_bytes()).hexdigest() != receipt["sha256"][fn]:
                raise ValueError("changed evidence")
        with np.load(folder / "actions.npz") as z:
            if z["step"] != 10 or z["start"] != 0 or (seeds is not None and not np.array_equal(seeds, z["seeds"])):
                raise ValueError("inconsistent cadence or seed split")
            seeds = z["seeds"]
            pads = z["plans"]
        scene = np.load(folder / "dino_embs_cache.npy", mmap_mode="r")
        mode = np.load(root / "diag_cache" / f"{name}_siglip6_modes.npy", mmap_mode="r")
        if scene.shape[:2] != mode.shape or mode.shape[1] * 10 != pads.shape[1]:
            raise ValueError("unaligned features")
        for i in slots:
            # Use every second recorded picture so that the first command begins at the picture.
            # Only that first intervention is an input; future controls are not features.
            for t in range(0, scene.shape[1] - 4, 2):
                if mode[i, t] != 0:
                    continue
                # A switch out of the original observer's active-play category cannot be a success.
                # Preserve the failed attempt with a null change instead of filtering on the future.
                after = scene[i, t + 1 : t + 4]
                ok = bool((mode[i, t : t + 4] == 0).all())
                rows.append(
                    (
                        scene[i, t],
                        after if ok else np.broadcast_to(scene[i, t], after.shape),
                        pads[i, t * 10].tobytes(),
                        (name, int(i), t),
                        ok,
                    )
                )
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate practice seed")
    before, after, commands, refs, valid = zip(*rows, strict=True)
    return (
        torch.tensor(np.stack(before)).float(),
        torch.tensor(np.stack(after)).float(),
        commands,
        refs,
        torch.tensor(valid),
    )


def assess(graph, before, after, commands, known, refs, valid):
    # Test a downstream opportunity discovered in training. No route, controls or success labels
    # are supplied to the query. Fit and score each request separately.
    state = graph._states(before)
    end = graph._states(after.mean(1))
    observed = graph.inventory.assign(before, after)
    available = (graph.lift > 0).float()
    availability = available.T.contiguous()
    active_goals = torch.where((availability.sum(1) > 0) & (availability.sum(1) < len(graph.contexts)))[0]
    contexts = graph.contexts
    result = []
    for k in active_goals.tolist():
        values = availability[k]
        plan = graph.plan(contexts, values, budget=3)
        one = graph.plan(contexts, values, budget=1)
        choice = plan.effect[state]
        eligible = (choice > 0) & (values[state] == 0) & known
        if not eligible.any():
            continue
        preferred = graph.inventory.predict(contexts).argmax(1)[state, choice]
        match = eligible & (preferred == commands)
        other = eligible & ~match
        hit = (choice == observed) & valid
        enabled = (values[end] > 0) & hit

        # A retrospective association is not a live intervention.
        def measure(m, hit=hit, enabled=enabled):
            return dict(opportunities=int(m.sum()), effect=int((hit & m).sum()), enabled=int((enabled & m).sum()))

        result.append(
            dict(
                query=k,
                forecast_differs=int((eligible & (choice != one.effect[state])).sum()),
                matched=measure(match),
                other=measure(other),
                examples=[refs[i] for i in torch.where(match & enabled)[0].tolist()[:4]],
            )
        )
    return result


def fit(root, dest):
    dest.mkdir(parents=True)
    b, y, u, refs, _ = load(root, range(8))
    dictionary = {v: i for i, v in enumerate(sorted(set(u)))}
    a = torch.tensor([dictionary[v] for v in u])
    inventory = SkillInventory.fit(b, y, a, n_actions=len(dictionary), n_contexts=32, n_skills=24)
    graph = CapabilityGraph.fit(inventory, b, y, a)
    xb, xy, xu, xrefs, ok = load(root, range(8, 10))
    xa = torch.tensor([dictionary.get(v, -1) for v in xu])
    known = xa >= 0
    report = dict(
        diagnostic_only=True,
        batches=TRAIN_ARCHIVES,
        training=len(b),
        validation=len(xb),
        unseen_interventions=int((~known).sum()),
        raw_changes=int((inventory.assign(xb, xy) > 0).sum()),
        active_windows=int(ok.sum()),
        state_conditioned=inventory.evaluate(xb[known], xy[known], xa[known]),
        opportunities=assess(graph, xb, xy, xa, known, xrefs, ok),
    )
    (dest / "report.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if isinstance(v, int)})
    print("brier", *[report["state_conditioned"][k] for k in ("brier", "state_only_brier", "action_only_brier")])
    print("queries", len(report["opportunities"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    fit(args.root, args.dest)
