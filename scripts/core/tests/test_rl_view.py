"""Test pooled visual states, distance calibration, and place decks."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np                                    # noqa: E402

from mind.config import MindConfig                    # noqa: E402
from mind.mockworld import MockFleet, NEUTRAL         # noqa: E402
from rl.view import (PlaceIndex, VIEW_DIM, as_deck,   # noqa: E402
                     deck_distance, deck_extend, view_distance, view_vec)
from sm64rl.env.actions import (FactoredAction,       # noqa: E402
                                decode_stick_axes)


def _stick(index: int) -> FactoredAction:
    return FactoredAction(stick_index=index, a=False, b=False, z=False,
                          start=False, c_index=0)


def _full_east() -> int:
    best, best_x = 0, 0
    for i in range(1, 25):
        x, y = decode_stick_axes(i)
        if y == 0 and x > best_x:
            best, best_x = i, x
    return best


def test_view_vec_contract() -> None:
    frame = np.random.default_rng(0).integers(
        0, 256, size=(64, 64, 3), dtype=np.uint8)
    vec = view_vec(frame)
    assert vec.shape == (VIEW_DIM,) and vec.dtype == np.float32
    assert float(vec.min()) >= 0.0 and float(vec.max()) <= 1.0
    assert view_distance(vec, vec) == 0.0
    assert view_distance(view_vec(frame), view_vec(frame.copy())) == 0.0
    print("PASS view_vec contract")


def test_distance_regimes_on_the_mock_pipeline() -> None:
    """place_tau separates adjacent frames from distinct mock-world places."""

    fleet = MockFleet(1, seed=7, obs=64)
    east = _full_east()
    views, xs = [], []
    step = fleet.step([NEUTRAL])[0]
    while step.sample.x < 1500:            # scene A, west of the hazard
        step = fleet.step([_stick(east)])[0]
        views.append(view_vec(step.frame))
        xs.append(step.sample.x)
    views = np.asarray(views)
    per_tick = (xs[-1] - xs[0]) / len(xs)

    # the identical-state floor is EXACTLY zero (render is pure)
    payload = fleet.capture(0)
    va = view_vec(fleet.step([NEUTRAL])[0].frame)
    fleet.restore(0, payload)
    vb = view_vec(fleet.step([NEUTRAL])[0].frame)
    assert view_distance(va, vb) == 0.0, "identical states must read 0"

    consec = np.linalg.norm(np.diff(views, axis=0), axis=1)
    cfg = MindConfig()
    assert float(np.median(consec)) < 0.5 * cfg.place_tau, (
        "a single sprint step must not mint a new place")
    gap = max(1, int(400.0 / per_tick))
    far = np.linalg.norm(views[gap:] - views[:-gap], axis=1)
    assert float(np.median(far)) > cfg.place_tau, (
        "places ~400 units apart must be distinct under place_tau")
    assert cfg.goal_reached_tau < cfg.goal_separation_tau, (
        "arrival tolerance must sit inside the separation tolerance")
    fleet.close()
    print(f"PASS distance regimes (floor 0, step "
          f"{float(np.median(consec)):.3f}, 400u "
          f"{float(np.median(far)):.3f}, tau {cfg.place_tau})")


def test_place_index_identity_and_roundtrip() -> None:
    rng = np.random.default_rng(3)
    index = PlaceIndex(tau=1.0)
    a = rng.random(VIEW_DIM).astype(np.float32)
    pid_a, new_a, _ = index.assign(a, (16, 1))
    assert new_a and pid_a == 0
    # within tau -> same place, visit counted
    pid_b, new_b, dist = index.assign(a + 0.01, (16, 1))
    assert pid_b == pid_a and not new_b and dist < 1.0
    assert index.visits[pid_a] == 2
    # the SAME view in another scene is another place (scenes partition)
    pid_c, new_c, _ = index.assign(a, (5, 1))
    assert new_c and pid_c != pid_a
    # far view -> new place; ids are monotone and never change meaning
    b = a + 1.0
    pid_d, new_d, _ = index.assign(b, (16, 1))
    assert new_d and pid_d == 2
    # lookup never mints
    before = len(index)
    pid, dist = index.lookup(rng.random(VIEW_DIM).astype(np.float32) + 5.0,
                             (16, 1))
    assert len(index) == before and dist > 1.0
    # exact roundtrip
    with tempfile.TemporaryDirectory() as tmp:
        arrays = index.state_arrays()
        np.savez(Path(tmp) / "x.npz", **arrays)
        loaded = PlaceIndex(tau=1.0)
        with np.load(Path(tmp) / "x.npz") as data:
            loaded.load_arrays(data)
        assert len(loaded) == len(index)
        assert loaded.scene_of == index.scene_of
        assert loaded.visits == index.visits
        pid2, _, d2 = loaded.assign(a + 0.01, (16, 1))
        assert pid2 == pid_a and d2 < 1.0
    print("PASS place index identity, scene partition, roundtrip")


def test_place_index_keys_on_a_learned_embedding() -> None:
    """set_embedder moves identity to embedding space: churn dims stop
    minting, the stored raw leaders stay the checkpoint truth."""

    rng = np.random.default_rng(9)

    def embed(views):        # a stand-in embedder: dims 0..1 are place
        return np.asarray(views, dtype=np.float32)[:, :2] * 3.0

    index = PlaceIndex(tau=1.0)
    base = rng.random(VIEW_DIM).astype(np.float32)
    pid0, _, _ = index.assign(base, (16, 1))
    index.set_embedder(embed, tau=1.4, version=7)
    assert index.match_tau == 1.4 and index.embed_version == 7

    # Huge churn outside the embedded dims: raw L2 screams "new place",
    # the embedding keeps it the SAME place.
    ripple = base.copy()
    ripple[100:] += rng.random(VIEW_DIM - 100).astype(np.float32) * 2.0
    assert view_distance(base, ripple) > 1.0
    pid1, new1, dist1 = index.assign(ripple, (16, 1))
    assert pid1 == pid0 and not new1 and dist1 <= 1.4, (pid1, dist1)

    # A small move in the embedded dims IS a new place.
    moved = base.copy()
    moved[:2] += 0.6                      # embeds 1.8 * sqrt(2) away
    pid2, new2, _ = index.assign(moved, (16, 1))
    assert new2 and pid2 != pid0
    # lookup answers in embedding space and never mints.
    pid, dist = index.lookup(ripple, (16, 1))
    assert pid == pid0 and dist <= 1.4 and len(index) == 2

    # Raw views persist; a load under a live embedder re-embeds leaders.
    with tempfile.TemporaryDirectory() as tmp:
        np.savez(Path(tmp) / "x.npz", **index.state_arrays())
        loaded = PlaceIndex(tau=1.0)
        loaded.set_embedder(embed, tau=1.4, version=7)
        with np.load(Path(tmp) / "x.npz") as data:
            loaded.load_arrays(data)
        assert np.allclose(loaded.vecs[:2], index.vecs[:2])
        pid3, new3, _ = loaded.assign(ripple, (16, 1))
        assert pid3 == pid0 and not new3
    print("PASS the place index keys on the embedding, stores raw views")


def test_decks_absorb_poses_not_duplicates() -> None:
    rng = np.random.default_rng(5)
    base = rng.random(VIEW_DIM).astype(np.float32)
    deck = as_deck(base)
    # a near-duplicate earns no slot
    deck = deck_extend(deck, base + 0.01, min_gap=0.25, cap=4)
    assert deck.shape[0] == 1
    # distinct poses accumulate to the cap
    for k in range(1, 6):
        pose = base.copy()
        pose[k] += 1.0
        deck = deck_extend(deck, pose, min_gap=0.25, cap=4)
    assert deck.shape[0] == 4, "the cap bounds the deck"
    # membership: any held pose is at distance 0; a stranger is far
    assert deck_distance(deck[2], deck) == 0.0
    assert deck_distance(base + 3.0, deck) > 1.0
    print("PASS decks absorb poses, refuse duplicates, hold the cap")


if __name__ == "__main__":
    test_view_vec_contract()
    test_distance_regimes_on_the_mock_pipeline()
    test_place_index_identity_and_roundtrip()
    test_place_index_keys_on_a_learned_embedding()
    test_decks_absorb_poses_not_duplicates()
    print("ALL PASS rl view")
