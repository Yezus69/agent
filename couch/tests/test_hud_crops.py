from types import SimpleNamespace

import numpy as np
import pytest

from couch.configs import load
from couch.learn.rewards import hud_batch
from couch.memory import hud_crops, replay
from couch.memory.hud_crops import CropCache
from couch.perception.hud import HudSource, crops
from couch.runtime.actor import Actor

ELEMENTS = [
    dict(name="count", type="counter", box_2d=[25, 70, 165, 600]),
    dict(name="vital", type="bar", box_2d=[700, 100, 900, 200]),
]


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "CHUNK", 8)
    out = CropCache(replay.Table.open(tmp_path, "hud_crops", "w"), 10)
    out.set_schema(ELEMENTS, 0)
    return out


def label(t, slot, value=3, schema_t=0):
    row = np.zeros(1, replay.TABLES["hud_labels"])
    row["t"], row["vals"][0, slot], row["mask"][0, slot] = t, value, 1
    row["schema_t"] = schema_t
    return row


def raw():
    rgb = np.random.default_rng(4).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    return crops(rgb, [e["box_2d"] for e in ELEMENTS])


def test_delayed_label_reuses_exact_live_crop_bytes_and_training_layout(cache):
    pixels, mask = raw()
    expected = pixels.copy()
    cache.push(10, pixels, mask)
    pixels.fill(255)
    cache.push(2400, pixels, mask)
    assert not len(cache.table)
    labels = np.concatenate([label(10, 0), label(10, 1, 0.7)])
    cache.labels(labels)
    assert len(cache.table) == 1 and cache.missed == 0
    assert np.array_equal(cache.table.rows["crops"][0], expected)
    batch = hud_batch(cache.table.rows, labels, ELEMENTS, 2, np.random.default_rng(0), 2400, 18000)
    assert np.array_equal(batch["crops"], np.tile(expected.transpose(0, 3, 1, 2), (2, 1, 1, 1, 1)))
    assert batch["val_mask"][:, :2].all() and not batch["val_mask"][:, 2:].any()


def test_eviction_has_no_fallback_and_saved_tick_is_reused(cache):
    pixels, mask = raw()
    cache.push(0, pixels, mask)
    cache.labels(label(0, 0))
    cache.push(10, pixels, mask)
    cache.push(6000, pixels, mask)
    cache.push(6010, pixels, mask)
    cache.labels(label(0, 1))
    assert len(cache.table) == 1 and cache.missed == 0
    cache.labels(label(10, 0))
    assert len(cache.table) == 1 and cache.missed == 1
    cache.labels(label(6000, 0))
    assert cache.table.rows["t"].tolist() == [0, 6000]


def test_only_one_labeled_source_frame_per_second_is_persisted(cache):
    pixels, mask = raw()
    for t in (1, 9, 10):
        cache.push(t, pixels, mask)
        cache.labels(label(t, 0))
    cache.labels(label(1, 1))
    assert cache.table.rows["t"].tolist() == [1, 10]
    assert cache.limited == 1 and cache.missed == 0


@pytest.mark.parametrize("change", [dict(name="other"), dict(type="bar"), dict(box_2d=[0, 0, 200, 200])])
def test_schema_changes_reject_new_epoch_labels_for_old_crops(cache, change):
    pixels, mask = raw()
    cache.push(0, pixels, mask)
    cache.set_schema([dict(ELEMENTS[0], **change), ELEMENTS[1]], 10)
    cache.labels(label(0, 0, schema_t=10))
    assert len(cache.table) == 0 and cache.missed == 1
    cache.labels(label(0, 0))
    row = cache.table.rows[0]
    assert row["schema_t"] == 0 and row["mask"].tolist() == [1, 1, 0, 0, 0, 0, 0, 0]
    assert np.array_equal(row["crops"], pixels)
    assert row["is_bar"].tolist() == [0, 1, 0, 0, 0, 0, 0, 0]


def test_schema_removal_and_reordering_never_relabel_old_slot_pixels(cache):
    pixels, mask = raw()
    cache.push(0, pixels, mask)
    cache.set_schema([ELEMENTS[1]], 10)
    cache.labels(np.concatenate([label(0, 0, schema_t=10), label(0, 1, schema_t=10)]))
    assert len(cache.table) == 0 and cache.missed == 2


def test_saved_tick_never_bypasses_epoch_and_training_keeps_original_type(cache):
    pixels, mask = raw()
    cache.push(0, pixels, mask)
    old = label(0, 0, 7)
    cache.labels(old)
    changed = [dict(ELEMENTS[0], type="bar")]
    cache.set_schema(changed, 10)
    cache.push(6000, pixels, mask)
    late = label(0, 0, 0.7, 10)
    cache.labels(late)
    assert len(cache.table) == 1 and cache.missed == 1
    cache.labels(old)
    assert cache.missed == 1
    batch = hud_batch(cache.table.rows, np.concatenate([old, late]), changed, 1, np.random.default_rng(0), 6000, 18000)
    assert batch["val_mask"][0, 0] and batch["vals"][0, 0] == 7 and not batch["is_bar"][0, 0]
    assert np.array_equal(batch["crops"][0, 0], pixels[0].transpose(2, 0, 1))
    assert hud_batch(cache.table.rows, late, changed, 1, np.random.default_rng(0), 6000, 18000) is None


@pytest.mark.parametrize("name", ["hud_labels", "hud_crops"])
def test_exact_legacy_hud_layout_is_readable_without_rewriting(cache, tmp_path, name):
    root = tmp_path / "legacy"
    old = replay.Table(root, name, replay.LEGACY_HUD[name], "w")
    old.append(t=30)
    path = root / f"{name}_layout.json"
    before = path.read_bytes()
    reader = replay.Table.open(root, name)
    assert reader.dtype == np.dtype(replay.LEGACY_HUD[name]) and reader.rows["t"].tolist() == [30]
    assert path.read_bytes() == before
    path.write_text(before.decode().replace("<i8", "<i4", 1))
    with pytest.raises(ValueError, match="Incompatible table layout"):
        replay.Table.open(root, name)


def test_legacy_sampler_fallback_requires_both_tables_untagged(cache):
    pixels, mask = raw()
    cache.push(0, pixels, mask)
    labels = label(0, 1, 0.7)
    cache.labels(labels)

    def legacy(rows, name):
        out = np.zeros(len(rows), replay.LEGACY_HUD[name])
        for key in out.dtype.names:
            out[key] = rows[key]
        return out

    cr, lr = legacy(cache.table.rows, "hud_crops"), legacy(labels, "hud_labels")
    batch = hud_batch(cr, lr, ELEMENTS, 1, np.random.default_rng(0), 10, 100)
    assert batch["is_bar"][0, 1] and batch["vals"][0, 1] == np.float32(0.7)
    assert hud_batch(cr, labels, ELEMENTS, 1, np.random.default_rng(0), 10, 100) is None
    assert hud_batch(cache.table.rows, lr, ELEMENTS, 1, np.random.default_rng(0), 10, 100) is None


def test_actor_filters_label_epochs_and_clears_pending_counter_evidence(cache):
    actor, observed, changes = Actor.__new__(Actor), [], []
    actor.cfg, actor.hz = load("sm64"), 10
    actor.raw_hud, actor.elements = cache, ELEMENTS
    actor.hud = HudSource(actor.cfg["perception"]["hud"]["source"], 10)
    actor.hud.schema(ELEMENTS)
    actor.hud.label(0, 0, 7)
    actor.label_last, actor.bar0_t = {(0, 0): (7, 0)}, 15
    actor.forced, actor.result, actor.lf, actor.v_dis = False, None, np.zeros(16), 0
    actor.manager = SimpleNamespace(active=None, kept=None, proposals=lambda *args: False, autonomy=lambda *args: None)
    actor.verifier = SimpleNamespace(
        root_=SimpleNamespace(pending=["old counter"], seen={"old counter"}),
        root_verify=lambda *args: [],
        damage_labels=lambda *args: [],
        claims=lambda *args: None,
        waiting=lambda t: False,
    )
    current = [dict(ELEMENTS[0], name="health", type="bar", polarity="+")]
    actor.json_file = lambda name: dict(t=10, schema_t=10, elements=current) if name == "hud_schema.json" else None
    rows = np.concatenate([label(0, 0, 7), label(20, 0, 0.7, 10)])
    actor.rd = {
        name: SimpleNamespace(new=lambda: [], rows=[])
        for name in ("verify_labels", "macros", "contracts", "clip_labels")
    }
    actor.rd["hud_labels"] = SimpleNamespace(new=lambda: rows)
    actor.change = lambda t, slot, value, node: changes.append((t, slot, value))
    actor.followups = lambda rows, *args: observed.extend(rows["schema_t"].tolist())
    actor.ingest(30, -1)
    assert actor.hud.label_t[0] == 20 and len(actor.hud.chain[0][0]) == 1
    assert changes == [(20, 0, float(np.float32(0.7)))] and observed == [10]
    assert not actor.verifier.root_.pending and not actor.verifier.root_.seen and not actor.label_last
    assert actor.bar0_t < 0 and actor.raw_hud.schema_t == 10


def test_ring_retains_only_active_pixels_and_memory_stays_bounded(cache):
    pixels, mask = raw()
    cache.ring = [None] * 3
    for t in range(20):
        cache.push(t, pixels, mask)
        assert cache.bytes == min(t + 1, 3) * 2 * 64 * 64 * 3
    for t in range(20, 23):
        cache.push(t, pixels, np.zeros_like(mask))
    assert cache.bytes == 0 and not len(cache.table)
    assert cache.stats() == dict(bytes=0, saved=0, missed=0, limited=0)


def test_default_cache_bound_is_ten_minutes_at_ten_hz(cache):
    assert hud_crops.CACHE_SECONDS == 600 and len(cache.ring) == 6000
    assert len(cache.ring) * 8 * 64 * 64 * 3 / 1024**2 == 562.5
