import numpy as np

from couch.configs import load
from couch.perception.hud import GLYPH_AGE, Change, HudSource, crops

CFG = load()["perception"]["hud"]["source"]
COLOR = (200, 90, 200)
ELEMS = [
    dict(name="lives", type="counter", polarity="+", progress=False, lives=True),
    dict(name="stars", type="counter", polarity="+", progress=True, lives=False),
    dict(name="health", type="bar", polarity="+", progress=False, lives=False),
]


def test_crops_letterbox_geometry():
    rgb = np.empty((240, 320, 3), np.uint8)
    rgb[:] = COLOR
    boxes = [[0, 0, 500, 250], [100, 0, 200, 1000], [500, 500, 500, 600], [-100, 900, 1100, 1200]]
    boxes += [[0, 0, 100, 100]] * 6
    out, mask = crops(rgb, boxes)
    assert out.shape == (8, 64, 64, 3) and out.dtype == np.uint8 and mask.tolist() == [1, 1, 0, 1, 1, 1, 1, 1]
    assert (out[0, :, 10:53] == COLOR).all() and not out[0, :, :10].any() and not out[0, :, 53:].any()
    assert (out[1, 29:34] == COLOR).all() and not out[1, :29].any() and not out[1, 34:].any()
    assert not out[2].any()
    assert (out[3, :, 27:36] == COLOR).all() and not out[3, :, :27].any() and not out[3, :, 36:].any()
    assert (out[4, 8:56] == COLOR).all() and not out[4, :8].any() and not out[4, 56:].any()
    out, mask = crops(rgb, [])
    assert not out.any() and not mask.any()


def test_change_fires_on_stable_pixels_only():
    rng = np.random.default_rng(0)
    mask = np.array([1, 1, 0, 1, 1, 1, 1, 1], np.uint8)
    still = np.zeros((8, 64, 64, 3), np.uint8)
    still[:, 10:50, 10:50] = 200
    ch = Change()
    assert not any(ch(still, mask).any() for _ in range(GLYPH_AGE + 5))
    digit, transient = still.copy(), still.copy()
    digit[0, 20:40, 20:40] = 255
    digit[2, 20:40, 20:40] = 255
    transient[0, 20:40, 20:40] = 128
    assert not ch(transient, mask).any() and not ch(digit, mask).any()
    c = ch(digit, mask)
    assert c.dtype == bool and c.tolist() == [True] + [False] * 7
    ch.rereference(digit, [0])
    assert not any(ch(digit, mask).any() for _ in range(5))
    assert not ch(still, mask).any() and ch(still, mask)[0]
    noise = [rng.integers(0, 256, still.shape, np.uint8) for _ in range(4)]
    ch2 = Change()
    assert not any(ch2(x, mask).any() for x in noise + [noise[0]])
    ch3 = Change()
    for _ in range(GLYPH_AGE + 5):
        ch3(still, mask)
    assert not any(ch3(x, mask).any() for x in noise[:2] + noise[:2])
    moving = still.copy()
    for k in range(40):
        moving[0, 55:64, 10:50] = (k * 37) % 256
        assert not ch3(moving, mask).any()
    for _ in range(3):
        c = ch3(digit, mask)
    assert c.tolist() == [True] + [False] * 7


def test_counter_debounce_and_epochs():
    h = HudSource(CFG, 10)
    h.schema(ELEMS)
    for t, v in ((0, 7), (5, 8), (10, 7), (15, 8)):
        h.label(t, 1, v)
    assert h.deltas(1, 0, 15) == 1 and h.current(15)[0][1] == 8 and h.epoch[1] == 0
    for t, v in ((100, 9), (130, 8), (160, 9)):
        h.label(t, 1, v)
    assert h.deltas(1, 0, 160) == 3 and h.deltas(1, 150, 160) == 1
    h.label(200, 1, 0)
    assert h.epoch[1] == 1 and h.deltas(1, 0, 200) == 0
    h.label(230, 1, 3)
    assert h.deltas(1, 0, 230) == 3
    h.label(300, 1, 10)
    h.label(330, 1, 5)
    assert h.epoch[1] == 2 and h.deltas(1, 0, 330) == 0
    h.label(360, 1, 6)
    assert h.deltas(1, 0, 360) == 1
    h.label(400, 1, 0)
    assert h.epoch[1] == 3
    h.label(410, 1, 6)
    assert h.epoch[1] == 2 and h.deltas(1, 0, 410) == 1 and h.current(410)[0][1] == 6
    for t, v in ((0, 8), (30, 0), (60, 8)):
        h.label(t, 2, v)
    assert h.epoch[2] == 0 and h.deltas(2, 0, 60) == 8
    assert h.current(410)[1].tolist() == [0, 1, 0] + [0] * 5 and h.current(70)[1].tolist() == [0, 1, 1] + [0] * 5


def test_head_reads_and_source_switch():
    h = HudSource(CFG, 10)
    h.schema(ELEMS)
    h.head(0, 0, 4, 0.5)
    assert h.current(0)[1][0] == 0
    h.head(1, 0, 4, 0.5)
    vals, mask, src = h.current(1)
    assert (vals[0], mask[0], src[0]) == (4, 1, 1)
    h.head(2, 0, 5, 3.0)
    h.head(3, 0, 5, 0.5)
    assert h.current(3)[0][0] == 4
    h.head(4, 0, 5, 0.5)
    assert h.current(4)[0][0] == 5 and h.deltas(0, 0, 4) == 1
    h.label(5, 0, 9)
    vals, mask, src = h.current(5)
    assert (vals[0], src[0]) == (9, 0) and h.deltas(0, 0, 5) == 0
    assert h.current(304)[2][0] == 0 and h.current(305)[0][0] == 5 and h.current(305)[2][0] == 1
    assert h.deltas(0, 0, 305) == 1
    h.label(310, 0, None)
    assert h.current(310)[2][0] == 1
    h.schema([ELEMS[1]])
    assert h.names == ["stars"] and not h.current(310)[1].any() and not h.epoch.any()


def test_stable_head_reads_confirm_root_at_increment_tick(tmp_path):
    from couch.memory.ledger import Ledger
    from couch.memory.replay import Table
    from couch.memory.topomap import TopoMap
    from couch.runtime.actor import Actor
    from couch.verifier.confirm import Verifier

    cfg = load("sm64")
    actor = Actor.__new__(Actor)
    actor.hz, actor.elements = 10, [ELEMS[1]]
    actor.hud = HudSource(CFG, actor.hz)
    actor.hud.schema(actor.elements)
    actor.root_slots, actor.lives_slot, actor.label_last = [0], -1, {}
    actor.ledger = Ledger(Table.open(tmp_path, "ledger", "w"), actor.hz)
    actor.map = TopoMap(cfg["map"], actor.hz)
    actor.map.calibrate(np.ones(10), np.eye(256, dtype=np.float32)[0], 0)
    actor.verifier = Verifier(
        cfg,
        actor.hz,
        actor.ledger,
        actor.hud,
        None,
        Table.open(tmp_path, "requests", "w"),
        Table.open(tmp_path, "verify_labels", "w"),
        np.random.default_rng(0),
    )
    actor.result = {k: np.zeros(8) for k in ("hud_entropy", "hud_value", "hud_bar")}
    for t in range(6, 127, 10):
        actor.result["hud_value"][0] = float(t >= 26)
        actor.verifier.t = t
        actor.hud_reads(t, 0)
        assert len(actor.ledger.events("root_event")) == int(t >= 96)
    event = actor.ledger.events("root_event")[0]
    assert event["t"] == 36 and event["value_before"] == 0 and event["value_after"] == 1
    assert actor.map.root_events_here[0] == 1
