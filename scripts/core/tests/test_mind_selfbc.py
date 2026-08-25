"""Self-imitation clones only the lead-up to the agent's own successes."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from mind.replay import (  # noqa: E402
    EVENT_COUNTER, EVENT_DEATH, EVENT_SCENE, SequenceReplay)
from mind.trainer import (  # noqa: E402
    self_imitation_mask, self_imitation_weights)


def _batch(kinds, rows, length: int = 8):
    batch = len(kinds)
    return {
        "protected": np.array([k != 0 for k in kinds], dtype=bool),
        "event_kind": np.array(kinds, dtype=np.uint8),
        "event_row": np.array(rows, dtype=np.int64),
        "is_first": np.zeros((batch, length), dtype=bool),
        "source": np.ones((batch, length), dtype=np.uint8),
    }


def _mask(b):
    return self_imitation_mask(b["protected"], b["event_kind"],
                               b["event_row"], b["is_first"], b["source"])


def test_only_success_lead_ups_are_cloned() -> None:
    b = _batch([EVENT_SCENE, EVENT_COUNTER, EVENT_DEATH, 0],
               [5, 3, 5, -1])
    mask = _mask(b)
    assert mask[0].tolist() == [True] * 5 + [False] * 3, mask[0]
    assert mask[1].tolist() == [True] * 3 + [False] * 5, mask[1]
    # A death window carries a lesson for the world model, not a clone.
    assert not mask[2].any(), "death lead-ups must never be cloned"
    # A live (unprotected) row clones nothing.
    assert not mask[3].any()
    print("PASS the clone covers scene/counter lead-ups only")


def test_the_event_row_itself_is_not_cloned() -> None:
    """Row t's action produced row t+1's outcome; the action recorded ON
    the event row happened after the success and proved nothing."""

    b = _batch([EVENT_SCENE], [4])
    mask = _mask(b)
    assert mask[0, 3] and not mask[0, 4] and not mask[0, 5]
    # An event at row 0 has no lead-up at all.
    b0 = _batch([EVENT_SCENE], [0])
    assert not _mask(b0).any()
    print("PASS the event row and its aftermath stay out of the clone")


def test_the_span_bounds_the_clone_to_the_decisive_approach() -> None:
    """Only the last `span` lead-up rows are cloned: the approach that
    earned the event, not the wandering before it."""

    b = _batch([EVENT_SCENE], [6])
    mask = self_imitation_mask(b["protected"], b["event_kind"],
                               b["event_row"], b["is_first"], b["source"],
                               span=2)
    assert mask[0].tolist() == [False] * 4 + [True] * 2 + [False] * 2, mask[0]
    # The default span covers every lead-up row of these short windows.
    assert _mask(b)[0, :6].all()
    print("PASS the span keeps the clone on the decisive approach")


def test_a_leg_seam_cuts_the_clone() -> None:
    """Rows from the leg BEFORE a respawn did not lead to the success."""

    b = _batch([EVENT_SCENE], [6])
    b["is_first"][0, 3] = True                 # respawn between 2 and 3
    mask = _mask(b)
    assert mask[0].tolist() == [False] * 3 + [True] * 3 + [False] * 2, mask[0]
    print("PASS a respawn seam severs the pre-seam rows from the clone")


def test_crash_gaps_are_excluded() -> None:
    b = _batch([EVENT_COUNTER], [5])
    b["source"][0, 2] = 0                      # unwritten crash-recovery gap
    mask = _mask(b)
    assert not mask[0, 2] and mask[0, 1] and mask[0, 3]
    print("PASS crash-gap rows never enter the clone")


def test_the_clone_weighs_what_the_event_actually_paid() -> None:
    """A first crossing (bonus 15) clones at full strength, the 100th
    (sqrt-decayed to 1.5) at a tenth, and a star (50) clips to full —
    the reward economy itself decides what is still worth rehearsing."""

    b = _batch([EVENT_SCENE, EVENT_SCENE, EVENT_COUNTER], [4, 4, 4])
    base = np.zeros((3, 8), dtype=np.float32)
    base[0, 4] = 15.0                     # first-ever crossing
    base[1, 4] = 1.5                      # saturated re-crossing
    base[2, 4] = 50.0                     # a counter gain
    mask = _mask(b)
    row_w = self_imitation_weights(mask, base, b["event_row"],
                                   scene_bonus=15.0).reshape(3, 8)
    assert np.allclose(row_w[0, :4], 1.0), row_w[0]
    assert np.allclose(row_w[1, :4], 0.1), row_w[1]
    assert np.allclose(row_w[2, :4], 1.0), row_w[2]       # clipped
    assert not row_w[:, 4:].any(), "weights exist only on cloned rows"
    # The learner drops sub-0.05 rows entirely: a fully-saturated event
    # (base ~0.5) stops consuming clone gradient at all.
    base[1, 4] = 0.5
    faded = self_imitation_weights(mask, base, b["event_row"], 15.0)
    assert (faded.reshape(3, 8)[1, :4] < 0.05).all()
    print("PASS the clone weighs events by what they paid")


def test_replay_hands_the_mask_exactly_what_it_needs() -> None:
    """End to end through the real reservoir: a protected scene window
    surfaces its event row through sample(), and the mask lands on the
    stored lead-up actions."""

    size, vdim, length = 8, 6, 8
    rep = SequenceReplay(1, 64, size, vdim, protected_capacity=32,
                         seed=0, protected_window=length,
                         protected_fraction=1.0, protected_warmup=1)
    for a in range(24):
        rep.add(
            0, pixels=np.zeros((size, size, 3), dtype=np.uint8),
            goal_ref=-1, vec=np.zeros(vdim, dtype=np.float32),
            action=np.array([a % 25, 0, 0, 0, 0], dtype=np.int16),
            reward=0.0, base=0.0, terminated=False, truncated=False,
            is_first=(a == 0),
            scene=np.array([16, 1] if a < 20 else [5, 1], dtype=np.int32),
            source=1)
    assert rep.protect(0, 20 % rep.capacity_per_env, kind="scene")
    out = rep.sample(4, length, np.random.default_rng(1))
    assert out["protected"].all() and (out["event_kind"] == EVENT_SCENE).all()
    row = int(out["event_row"][0])
    assert row >= 1, "the window must keep lead-up before the event"
    # The event row holds abs step 20, so its predecessor (the crossing
    # move) recorded stick 19 — the mask's last cloned row.
    assert int(out["action"][0, row, 0]) == 20 % 25
    assert int(out["action"][0, row - 1, 0]) == 19 % 25
    mask = self_imitation_mask(out["protected"], out["event_kind"],
                               out["event_row"], out["is_first"],
                               out["source"])
    assert mask[0, :row].all() and not mask[0, row:].any()
    print(f"PASS replay -> mask end to end (event at row {row}, "
          f"{int(mask.sum())} cloned rows over 4 draws)")


if __name__ == "__main__":
    test_only_success_lead_ups_are_cloned()
    test_the_event_row_itself_is_not_cloned()
    test_the_span_bounds_the_clone_to_the_decisive_approach()
    test_a_leg_seam_cuts_the_clone()
    test_crash_gaps_are_excluded()
    test_the_clone_weighs_what_the_event_actually_paid()
    test_replay_hands_the_mask_exactly_what_it_needs()
    print("ALL PASS mind self-imitation")
