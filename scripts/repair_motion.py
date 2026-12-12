"""Use differences between independent visits to design and replicate a local intervention."""

import numpy as np
from PIL import Image

from scripts.explore_landmarks import panel
from scripts.learn_skills import write
from scripts.option_trials import change_point


def divergence(source, choice, followup, returns):
    """Align failure traces at the learned start event of the movement being diagnosed."""
    start = np.array(followup.meta["handoff"])
    end = choice["tick"]
    usable = (start >= 0) & (start + end < np.asarray(followup.meta["duration"]))
    failed = np.flatnonzero(usable & ~returns)
    if not len(failed):
        return None
    stride = source.meta["stride"]
    original = source.frames[:end+1, choice["index"]]
    with np.load(followup.folder / "experience.npz") as archive:
        observed = archive["frames"][start[failed] + np.arange(end+1)[:, None], failed]
    error = abs(observed.astype(float) - original[:, None, ::stride, ::stride]).mean((2, 3, 4))
    split = change_point(error)
    return original, observed[split], split, np.median(error, axis=1)


def assign(stroke, buttons, hypotheses, span, repeats, rng):
    """Randomize across new visits. The first arm repeats only the original short experiment."""
    n = len(hypotheses) + 1
    order = rng.permutation(n * repeats) % n
    pads = np.repeat(stroke[:, None], len(order), axis=1)
    for i, key in enumerate(hypotheses, start=1):
        pads[:span, order == i, buttons.index(key)+1] ^= 1
    return pads, order


def repair(player, source, choice, test, visits, reference, folder):
    info = divergence(source, choice, test, visits)
    if info is None:
        return None
    original, lost, split, error = info
    start = max(0, split - player.span)
    selected = original[np.linspace(0, len(original)-1, 5, dtype=int)]
    h, w = original.shape[1:3]
    missed = [np.asarray(Image.fromarray(f).resize((w, h))) for f in lost[:5]]
    q = player.questions.brief + f"""
The first five panels show a movement to a new area. Subsequent images are from the same movement
in later games, where the outcome was different. Propose up to three different single buttons from
{player.buttons} to test during the movement. For each, predict an observable benefit to reaching
the same destination. Do not propose a route, direction, timing, pause or menu.
JSON only: {{"cause":"evidence","experiments":[{{"control":"button name","effect":"prediction"}}]}}"""
    answer = player.questions.ask(folder / "hypothesis", panel([*selected, *missed]), q, 410)
    options = [x.get("control") for x in answer.get("experiments") or [] if isinstance(x, dict)]
    keys = list(dict.fromkeys(k for k in options if k in player.buttons))[:3]
    write(folder / "alignment.json", dict(split=split, error=error.tolist(), start=start, keys=keys))
    if not keys:
        return None
    i, end = choice["index"], choice["tick"]
    parent = source.meta["net"]
    if start:
        early = folder / "early.pt"
        source.learn_approach(parent, i, early, player.seed(), stop=start)
        parent = early
    stroke = source.probes[start:end, i]
    for phase in ("choose", "repeat"):
        repeats = int(np.ceil(len(visits) / (len(keys) + 1)))
        action, order = assign(stroke, player.game.BUTTONS, keys, player.span, repeats, player.rng)
        trial = player.visit(folder / phase, parent, action)
        gallery, target = reference
        good, scores = player.eye.compare(gallery, trial.frames[-1], target)
        good &= trial.gate >= 0
        counts = [int(good[order == k].sum()) for k in range(len(keys)+1)]
        best = int(np.argmax(counts))
        write(trial.folder / "effect.json", dict(interventions=keys, counts=counts, assignment=order.tolist(),
                                                matches=good.tolist(), scores=scores.tolist()))
        if best == 0 or 2*counts[best] <= repeats:
            return None
        keys = [keys[best-1]]
    row = int(np.flatnonzero(good & (order == best))[0])
    path = folder / "repaired.pt"
    trial.learn_approach(parent, row, path, player.seed())
    return path
