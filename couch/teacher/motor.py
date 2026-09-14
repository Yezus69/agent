import numpy as np

from couch.adapter.base import STICK
from couch.memory.replay import LEDGER_KIND, SCRIPTED_SOURCE
from couch.runtime.probe import neutral
from couch.teacher.client import image_part
from couch.teacher.schema import SCHEMA

REVIEW_SCHEMA = SCHEMA["CONTROL_REVIEW"]


def episode(source, t, hz, reviewed_end):
    m = source.replay.m
    lo = max(0, t - 30 * hz, reviewed_end)
    if lo >= t:
        return None
    macro = np.asarray(m["scripted_source"][lo : t + 1]) == SCRIPTED_SOURCE.index("macro")
    ends = np.flatnonzero(macro[:-1] & ~macro[1:]) + lo + 1
    if not len(ends):
        return None
    end = int(ends[-1])
    start = end - 1
    while start > lo and macro[start - lo - 1]:
        start -= 1
    if end - start < 3 or end - start > 5 * hz or start == lo and lo > 0:
        return None
    ids = np.asarray(m["goal_instance_id"][start : end + 1])
    if ids[0] <= 0 or not np.all(ids == ids[0]):
        return None
    for key in ("ambiguous", "lag", "nocontrol", "pre_pca"):
        if np.any(m[key][start : end + 1]):
            return None
    if not np.array_equal(m["a"][start:end], m["a_exposure"][start + 1 : end + 1]):
        return None
    rows = source.rows("ledger")
    boundary = np.isin(rows["kind"], [LEDGER_KIND.index(k) for k in ("reset", "life_lost")])
    if np.any(boundary & (rows["t"] >= start) & (rows["t"] <= end)):
        return None
    attempts = source.rows("attempts")
    match = attempts[attempts["instance"] == ids[0]]
    if not len(match):
        return None
    return dict(start=start, end=end, instance=int(ids[0]), goal=match[-1]["text"].decode(errors="replace"))


def action_text(actions, spec, hz):
    base, names, kinds = neutral(spec), [], []
    for name, kind, n in spec.factors:
        names += [name] if kind == "grid" else list(spec.names[name])
        kinds += [kind] * (1 if kind == "grid" else n)
    sticks = {v: k for k, v in STICK.items()}
    lines, start = [], 0
    for end in range(1, len(actions) + 1):
        if end < len(actions) and np.array_equal(actions[end], actions[start]):
            continue
        terms = []
        for i, (name, kind) in enumerate(zip(names, kinds, strict=True)):
            val = int(actions[start, i])
            if val != base[i]:
                value = sticks.get(val, str(val)) if kind == "grid" else ("release", "tap", "hold")[val]
                terms.append(f"{name}={value}")
        lines.append(f"{(end - start) / hz:.1f}s: {', '.join(terms) or 'neutral'}")
        start = end
    return "; ".join(lines)


def review(client, source, sample):
    frames = [source.jpeg(sample[k]) for k in ("start", "end")]
    results = []
    for reverse in (False, True):
        pair = frames[::-1] if reverse else frames
        content = [{"type": "text", "text": "Goal: " + sample["goal"]}]
        for i, frame in enumerate(pair):
            content += [{"type": "text", "text": f"Image {i + 1}"}, image_part(frame, 560, client.image_model)]
        content.append(
            {
                "type": "text",
                "text": (
                    "Compare Image 2 against Image 1. Is the character physically closer to achieving the goal, "
                    "farther, unchanged, or unknown? Judge character position relative to the world and goal, "
                    "or an observable interaction result. Camera rotation, target centering or zoom alone is same. "
                    "Use unknown when the images cannot establish physical progress. Report visible damage separately."
                ),
            }
        )
        result = client.chat(
            [
                {
                    "role": "system",
                    "content": ("Assess only the two images. Do not infer success from an intention. Return JSON."),
                },
                {"role": "user", "content": content},
            ],
            "CONTROL_REVIEW",
            REVIEW_SCHEMA,
        )
        results.append(dict(ok=result.ok, answer=result.obj, seconds=result.seconds))
    labels = {"closer": 1, "same": 0, "farther": -1}
    first, second = [r["answer"] if r["ok"] else {} for r in results]
    within = labels.get(first.get("progress"), -2)
    if within == -2 or labels.get(second.get("progress"), -2) != -within:
        within = -2
    damage = {"none": 0, "damage": 1, "death": 2}.get(first.get("damage"), -1)
    return dict(**sample, within=within, damage=damage, reviews=results)
