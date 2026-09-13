import hashlib
import itertools

import numpy as np

from couch.adapter.base import STICK
from couch.adapter.sm64 import SPEC
from couch.configs import load
from couch.memory.schemas import SchemaTable
from couch.teacher.guards import FAMILY, SOURCE, SUCCESS, TYPE, Contract, apply, decode_macro

CFG = load("sm64")
R, C = 15, 20
F = np.arange(R * C * 128, dtype=np.float32).reshape(R * C, 128) / 1000
N = np.array([12] + [0] * 14, np.int16)


def embed(texts):
    out = []
    for t in texts:
        rng = np.random.default_rng(int.from_bytes(hashlib.md5(t.encode()).digest()[:4], "little"))
        v = rng.standard_normal(256).astype(np.float32)
        out.append(v / np.linalg.norm(v))
    return np.stack(out)


def ctx(**over):
    base = dict(
        t=1000,
        hz=10,
        tag=dict(instance=1, t=980),
        embed=embed,
        schemas=SchemaTable(CFG["schemas"]),
        hud=["lives", "stars"],
        hud_boxes=[],
        reject_overlay_frac=CFG["perception"]["tracker"]["reject_overlay_frac"],
        done=[],
        shelved={},
        active=None,
        hops=lambda n: 3,
        hud_vals={"lives": 4.0, "stars": 0.0},
        desc=lambda n: None,
        cur_node=0,
        next_instance_id=itertools.count(1).__next__,
        replay_F=lambda t: F if t == 980 else None,
        R=R,
        C=C,
    )
    base.update(over)
    return base


def js(targets=None, hazards=(), macro=None, **c):
    contract = dict(action="new", text="collect a star", type="collect", timeout_s=60)
    contract["success"] = dict(type="counter", elem="stars", k=1)
    contract.update(c)
    if targets is None:
        st = (contract.get("success") or {}).get("type")
        box = [dict(label="door", box_2d=[300, 300, 700, 700])]
        targets = box if st in ("place_transition", "state_change") else []
    return dict(contract=contract, targets=list(targets), hazards=list(hazards), macro=macro)


def token(reason):
    return reason.split(":")[0]


def row(i=None, v=None):
    r = N.copy()
    if i is not None:
        r[i] = v
    return r


def test_keep_and_new():
    x = ctx()
    assert apply(dict(contract=dict(action="keep")), x) == (None, "keep")
    c, reason = apply(js(), x)
    assert reason == "new" and isinstance(c, Contract)
    assert c.instance_id == 1 and c.schema_id == 1 and c.text == "collect a star"
    assert (c.family, c.type, c.success["type"]) == (0, TYPE.index("collect"), SUCCESS.index("counter"))
    assert (c.source, c.stale, c.target_source, c.parent_instance_id) == (0, 0, 0, -1)
    assert c.args == ("stars", 1, None) and c.ttl_s == 60 and c.hops_at_start == -1 and c.target_node == -1
    assert c.justification == "" and c.macro is None and c.targets == []
    assert c.issued_t == 1000 and c.sent_frame_t == 980
    e = c.encoder_inputs
    assert e.shape == (936,) and e.dtype == np.float32 and np.allclose(e[:256], c.e_g)
    assert abs(np.linalg.norm(c.e_g) - 1) < 1e-5
    assert e[256 + FAMILY.index("text")] == 1 and e[259 + TYPE.index("collect")] == 1
    assert e[267 + SUCCESS.index("counter")] == 1
    assert np.isclose(e[273], np.log1p(1)) and e[274] == 1 and not e[275:931].any()
    assert e[931 + SOURCE.index("teacher")] == 1
    c2, _ = apply(js(text="open the big door", type="interact", success=dict(type="state_change")), x)
    assert c2.instance_id == 2 and c2.schema_id == 2 and c2.args == (None, None, None) and c2.success["elem"] is None
    assert x["schemas"].row(1)["text"] == "collect a star" and x["schemas"].row(1)["elem"] == "stars"
    assert x["schemas"].row(2)["type"] == TYPE.index("interact") and x["schemas"].row(2)["success"] == 3


def test_consistency_elem_requery():
    x = ctx()
    assert token(apply(js(type="collect", success=dict(type="node_reached", node=2)), x)[1]) == "consistency"
    assert token(apply(js(type="navigate", success=dict(type="counter", elem="stars", k=1)), x)[1]) == "consistency"
    assert token(apply(js(type="menu", success=dict(type="counter", elem="stars", k=1)), x)[1]) == "consistency"
    assert apply(js(type="menu", success=dict(type="menu_cleared")), x)[1] == "new"
    assert apply(js(type="navigate", success=dict(type="node_reached", node=7)), x)[1] == "new"
    assert token(apply(js(success=dict(type="counter", elem="coins", k=1)), x)[1]) == "elem"
    assert token(apply(js(type="interact", success=dict(type="state_change", elem="coins")), x)[1]) == "elem"
    assert token(apply(js(type="other", success=None), x)[1]) == "requery"
    assert token(apply(js(type="other", success=dict(type="bogus")), x)[1]) == "requery"
    assert token(apply(js(type="bogus", success=dict(type="teacher_verify")), x)[1]) == "requery"
    assert token(apply(js(success=dict(type="counter", elem="stars")), x)[1]) == "requery"
    assert token(apply(js(success=dict(type="counter", elem="stars", k=0)), x)[1]) == "requery"
    assert token(apply(js(type="navigate", success=dict(type="node_reached")), x)[1]) == "requery"


def test_place_goal_requires_hops_ge_2():
    hops = {5: 1, 6: 2, 7: -1}
    x = ctx(hops=lambda n: hops.get(n, 3))
    nav = dict(type="navigate", text="go to the tree")
    assert token(apply(js(success=dict(type="node_reached", node=5), **nav), x)[1]) == "unreachable"
    assert token(apply(js(success=dict(type="node_reached", node=7), **nav), x)[1]) == "unreachable"
    c, reason = apply(js(success=dict(type="place_transition"), target_node=5, **nav), x)
    assert reason == "new" and c.target_node == 5 and c.hops_at_start == 1
    c, reason = apply(js(success=dict(type="place_transition"), target_node=7, **nav), x)
    assert reason == "new" and c.target_node == -1 and c.hops_at_start == -1
    c, reason = apply(js(success=dict(type="place_transition"), target_node=7, **nav), ctx(hops=lambda n: None))
    assert reason == "new" and c.target_node == -1 and c.hops_at_start == -1
    pre = [dict(at_node=4, counter_elem="lives", counter_min=1)]
    d = np.ones(256, np.float32) / 16
    c, reason = apply(js(success=dict(type="place_transition"), preconditions=pre, **nav), ctx(desc=lambda n: d))
    assert reason == "new" and c.preconditions == pre and c.encoder_inputs[664 + 256] == 1
    assert np.allclose(c.encoder_inputs[664:920], d) and c.encoder_inputs[921] == 1
    c, reason = apply(js(success=dict(type="node_reached", node=6), **nav), x)
    assert reason == "new" and c.family == FAMILY.index("place") and c.target_node == 6 and c.hops_at_start == 2
    assert c.encoder_inputs[256 + FAMILY.index("place")] == 1 and c.args == (None, None, 6)
    c, _ = apply(js(success=dict(type="place_transition"), target_node=6, type="navigate", text="cross the door"), x)
    assert c.family == 0 and c.target_node == 6 and c.hops_at_start == 2


def test_ledger_dedup_and_undone():
    x = ctx()
    door = dict(text="open the big door", type="interact", success=dict(type="state_change"))
    c, _ = apply(js(**door), x)
    entry = dict(schema_id=c.schema_id, args=list(c.args), t=900, node=2, soft=False, undone=False)
    x["done"] = [entry]
    assert apply(js(**door), x) == (None, "dedup: completed at t=90 s, node 2; you are still there")
    entry["undone"] = True
    c3, reason = apply(js(**door), x)
    assert reason == "new" and c3.justification == "completed at t=90 s, node 2; undone" and c3.instance_id == 2
    x["done"] = [dict(entry, soft=True, undone=False)]
    assert token(apply(js(**door), x)[1]) == "dedup"
    star, _ = apply(js(), x)
    x["done"] = [dict(schema_id=star.schema_id, args=list(star.args), t=950, node=1, soft=False, undone=False)]
    c4, reason = apply(js(), x)
    assert reason == "new" and c4.justification == ""


def test_completion_cap_and_shelving():
    x = ctx()
    door = dict(text="open the big door", type="interact", success=dict(type="state_change"))
    c, _ = apply(js(**door), x)
    entry = dict(schema_id=c.schema_id, args=list(c.args), node=2, soft=False, undone=True)
    x["done"] = [dict(entry, t=t) for t in (500, 600, 700)]
    c2, reason = apply(js(**door), x)
    assert c2 is None and token(reason) == "cap" and x["shelved"] == {(c.schema_id, c.args): 37000}
    assert token(apply(js(**door), x)[1]) == "shelved"
    x["t"] = 37000
    assert apply(js(**door), x)[1] == "new"
    x["t"], x["shelved"] = 1000, {}
    x["done"] = [dict(entry, t=t) for t in (500, 600, 1000 - 36001)]
    c5, reason = apply(js(**door), x)
    assert reason == "new" and c5.justification.endswith("undone") and x["shelved"] == {}
    x["shelved"] = {(c.schema_id, c.args): 1001}
    assert token(apply(js(**door), x)[1]) == "shelved"
    x["shelved"] = {(c.schema_id, c.args): 1000}
    assert apply(js(**door), x)[1] == "new"


def test_ttl_macro_and_active_keep():
    x = ctx()
    assert apply(js(timeout_s=500), x)[0].ttl_s == 180
    assert apply(js(timeout_s=5), x)[0].ttl_s == 20
    assert apply(js(timeout_s=None), x)[0].ttl_s == 180
    macro = [dict(control="forward", value="hold", ms=3000), dict(control="A", value="tap", ms=300)]
    assert apply(js(macro=macro), x)[0].macro == macro
    assert apply(js(macro=macro + [dict(control="B", value="hold", ms=2000)]), x)[0].macro is None
    c, _ = apply(js(), x)
    x["active"] = c
    assert apply(js(), x) == (None, "keep")
    assert apply(js(success=dict(type="counter", elem="stars", k=2)), x)[1] == "new"


def test_targets_from_box():
    x = ctx()
    targets = [dict(label="star", box_2d=[0, 0, 1000, 1000]), dict(label="door", box_2d=[0, 0, 66, 50])]
    c, _ = apply(js(targets=targets, hazards=[dict(label="goomba", box_2d=[500, 500, 600, 700])]), x)
    a, b = c.targets
    assert (a["cx"], a["cy"], a["area"], a["valid"]) == (0.5, 0.5, 1.0, 1) and np.allclose(a["tgt_feat"], F.mean(0))
    assert np.allclose(b["tgt_feat"], F[0]) and b["valid"] == 1 and b["box"] == [0, 0, 66, 50]
    assert b["sent_frame_t"] == 980
    assert np.allclose([b["cx"], b["cy"], b["area"]], [0.025, 0.033, 0.0033])
    h = c.hazards[0]
    assert h["label"] == "goomba" and h["valid"] == 1 and np.allclose([h["cx"], h["cy"], h["area"]], [0.6, 0.55, 0.02])
    e = c.encoder_inputs[275:407]
    assert np.allclose(e[:128], F.mean(0)) and e[128:].tolist() == [0.5, 0.5, 1.0, 1.0]
    x["tag"] = dict(instance=1, t=5)
    c, _ = apply(js(targets=[dict(label="star", box_2d=[100, 100, 300, 300])]), x)
    t = c.targets[0]
    assert t["valid"] == 0 and not t["tgt_feat"].any() and t["sent_frame_t"] == 5 and c.sent_frame_t == 5
    assert not c.encoder_inputs[275:403].any() and np.allclose(c.encoder_inputs[403:407], [0.2, 0.2, 0.04, 1.0])
    assert apply(js(targets=[dict(label="x")]), x)[0].targets == []


def test_teacher_boxes_reject_screen_overlays():
    x = ctx(hud_boxes=[[800, 800, 1000, 1000]])
    for key in ("targets", "hazards"):
        for box in ([-1000, -1000, 100, 100], [800, 900, 900, 800], [0, 0, 1001, 1000], [0, 0, 0, 100], []):
            c, reason = apply(js(**{key: [dict(label="object", box_2d=box)]}), x)
            assert c is None and reason.startswith("box:")
        for box in ([800, 800, 900, 900], [700, 800, 900, 1000]):
            c, reason = apply(js(**{key: [dict(label="object", box_2d=box)]}), x)
            assert c is None and reason == "overlay: point to a world object, not a screen overlay"
        assert apply(js(**{key: [dict(label="object", box_2d=[699, 800, 900, 1000])]}), x)[1] == "new"
    assert x["schemas"].next_id == 2


def test_preconditions_encoded():
    x = ctx()
    pre = [dict(at_node=None, counter_elem="lives", counter_min=3), dict(counter_elem="coins", counter_min=1)]
    c, _ = apply(js(preconditions=pre), x)
    e = c.encoder_inputs[921:931]
    assert c.preconditions == pre and e[0] == 1 and not e[1:8].any() and np.isclose(e[8], np.log1p(3)) and e[9] == 1


def test_decode_macro():
    macro = [
        dict(control="forward", value="hold", ms=1000),
        dict(control="A", value="tap", ms=300),
        dict(control="B", value="hold", ms=500),
        dict(control="stick_l", value="half_left", ms=200),
        dict(control="Z", value="release", ms=100),
        dict(control="nothing", value="hold", ms=100),
        dict(control="right", value="release", ms=50),
    ]
    a = decode_macro(macro, SPEC, 10)
    assert a.shape == (23, 15) and a.dtype == np.int16
    assert (a[:10] == row(0, STICK["forward"])).all() and (a[10] == row(1, 1)).all() and (a[11:13] == N).all()
    assert (a[13:18] == row(2, 2)).all() and (a[18:20] == row(0, STICK["half_left"])).all()
    assert (a[20:23] == N).all()
    assert decode_macro(None, SPEC, 10).shape == (0, 15) and decode_macro([], SPEC, 10).shape == (0, 15)
    odd = [
        dict(control="stick_l", value="release", ms=100),
        dict(control="stick_l", value="hold", ms=100),
        dict(control="a", value="press", ms=100),
        dict(control="Forward", value="hold", ms=100),
    ]
    b = decode_macro(odd, SPEC, 10)
    assert (b[:2] == N).all() and (b[2] == row(1, 1)).all() and (b[3] == row(0, STICK["forward"])).all()
    assert decode_macro(macro[:1], SPEC, 20).shape == (20, 15)


def test_schema_table_merge_and_lru(tmp_path):
    cfg = dict(CFG["schemas"], max=3)
    st, rng = SchemaTable(cfg), np.random.default_rng(0)
    e = rng.standard_normal(256).astype(np.float32)
    e /= np.linalg.norm(e)

    def rot(cos):
        q = rng.standard_normal(256).astype(np.float32)
        q -= (q @ e) * e
        return cos * e + np.sqrt(1 - cos**2) * q / np.linalg.norm(q)

    assert st.assign(e, "collect a star", 2, 0, ("stars", 1, None)) == 1
    assert st.assign(rot(0.95), "collect one star") == 1
    assert st.assign(rot(0.8), "cross the moat") == 2
    assert st.row(1)["text"] == "collect a star" and st.row(1)["last_args"] == ("stars", 1, None)
    assert st.stats["n"][0] == 2 and st.assign(rot(-1.0), "enter the castle") == 3
    st.update(2, "success", 12.0, 1.0)
    st.update(2, "timeout", 20.0, 0.0)
    r = st.row(2)
    assert (r["attempts"], r["successes"], r["mean_duration"], r["mean_r_root"]) == (2, 1, 16.0, 0.5)
    assert st.assign(rot(0.0), "avoid the goomba") == 4 and 1 not in st.text
    assert sorted(st.ids[st.ids >= 0].tolist()) == [2, 3, 4] and [i for i, c in st.nearest(e, 2)] == [2, 4]
    st.save(tmp_path / "schemas")
    st2 = SchemaTable(cfg).load(tmp_path / "schemas")
    assert st2.text == st.text and st2.args == st.args and (st2.ids == st.ids).all() and st2.next_id == 5
    assert st2.row(2) == st.row(2) and st2.assign(rot(0.0), "kick the box") == 5
