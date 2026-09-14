import numpy as np

from couch.adapter.base import STICK
from couch.memory.replay import LEDGER_KIND, SCRIPTED_SOURCE
from couch.runtime.probe import neutral
from couch.teacher.client import image_part
from couch.teacher.schema import SCHEMA

REVIEW_SCHEMA = SCHEMA["CONTROL_REVIEW"]

REVIEW_SYSTEM = (
    "You are inspecting two independent game snapshots. Their chronological order is intentionally unspecified. "
    "Describe the visible facts in each snapshot before making a comparison. The stated goal is an intention, "
    "not evidence that any progress occurred. Do not invent movement between the snapshots. Return JSON."
)
REVIEW_QUESTION = (
    "For each snapshot separately, describe the character's visible relationship to the goal location: "
    "nearby world landmarks, contact with a doorway or obstacle, and any visible interaction result. "
    "Then choose which snapshot provides visible evidence that the character is physically closer to satisfying "
    "the goal: A, B, equal, or unknown. A or B must refer to the corresponding supplied label. "
    "Camera rotation, target centering, apparent size or zoom alone cannot establish physical progress. "
    "Choose equal only when the physical relationship is visibly unchanged. Choose unknown when neither "
    "the distance relationship nor an interaction result can be established from the images. "
    "Report visible damage in either snapshot separately: none, damage, death, or unknown."
)


def episode(source, t, hz, reviewed_end, preferred_source=None):
    m = source.replay.m
    lo = max(0, t - (60 if preferred_source else 30) * hz, 0 if preferred_source else reviewed_end)
    if lo >= t:
        return None
    source_kind = np.asarray(m["scripted_source"][lo : t + 1])
    macro = source_kind == SCRIPTED_SOURCE.index("macro")
    policy = np.zeros_like(macro)
    if "motor_trial" in m:
        policy = m["motor_trial"][lo : t + 1].astype(bool) & (source_kind == SCRIPTED_SOURCE.index("none"))
        policy &= ~m["override_mask"][lo : t + 1].astype(bool).any(-1)
    kind = macro.astype(np.uint8) + 2 * policy.astype(np.uint8)
    ends = np.flatnonzero((kind[:-1] > 0) & (kind[:-1] != kind[1:])) + lo + 1
    if not len(ends):
        return None
    if preferred_source:
        order = (preferred_source, "student" if preferred_source == "macro" else "macro")
        for name in order:
            cursor = reviewed_end.get(name, -1)
            for end in ends[::-1]:
                if end <= cursor or kind[end - lo - 1] != (1 if name == "macro" else 2):
                    continue
                sample = episode(source, int(end), hz, cursor)
                if sample is not None and sample["start"] >= lo and sample["end"] == end:
                    return dict(sample, motor_source=name)
        return None

    end = int(ends[-1])
    start = end - 1
    while start > lo and kind[start - lo - 1] == kind[end - lo - 1]:
        start -= 1
    if end - start < 1 or end - start > 5 * hz or start == lo and lo > 0:
        return None
    if kind[end - lo - 1] == 2 and source_kind[end - lo] not in (
        SCRIPTED_SOURCE.index("injected"),
        SCRIPTED_SOURCE.index("macro"),
    ):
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
    progress = {"A": "farther", "B": "closer", "equal": "same", "unknown": "unknown"}
    for reverse in (False, True):
        pair = frames[::-1] if reverse else frames
        content = [{"type": "text", "text": "Goal: " + sample["goal"]}]
        for label, frame in zip(("A", "B"), pair, strict=True):
            content += [{"type": "text", "text": "Snapshot " + label}, image_part(frame, 560, client.image_model)]
        content.append({"type": "text", "text": REVIEW_QUESTION})
        result = client.chat(
            [{"role": "system", "content": REVIEW_SYSTEM}, {"role": "user", "content": content}],
            "CONTROL_REVIEW",
            REVIEW_SCHEMA,
        )
        answer = (
            dict(result.obj, progress=progress.get(result.obj.get("preferred"), "unknown")) if result.ok else result.obj
        )
        results.append(dict(ok=result.ok, answer=answer, seconds=result.seconds))
    labels = {"closer": 1, "same": 0, "farther": -1}
    first, second = [r["answer"] if r["ok"] else {} for r in results]
    within = labels.get(first.get("progress"), -2)
    if within == -2 or labels.get(second.get("progress"), -2) != -within:
        within = -2
    damage = [{"none": 0, "damage": 1, "death": 2}.get(answer.get("damage"), -1) for answer in (first, second)]
    return dict(**sample, within=within, damage=max(damage) if min(damage) >= 0 else -1, reviews=results)
