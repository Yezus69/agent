import json
from dataclasses import dataclass, field

import numpy as np

from couch.memory.schemas import unit
from couch.student.goal_encoder import encode_inputs
from couch.teacher.guards import FAMILY, SOURCE, SUCCESS, TYPE

M_FIXED = np.linalg.qr(np.random.default_rng(0).standard_normal((256, 256)))[0].astype(np.float32)
RECOVER_TTL_S = 60.0
PLACE, RECOVER = FAMILY.index("place"), FAMILY.index("recover")
TEACHER, SELF = SOURCE.index("teacher"), SOURCE.index("self")
COUNTER, NODE_REACHED, STATE_CHANGE, MENU_CLEARED, TEACHER_VERIFY = (
    SUCCESS.index(s) for s in ("counter", "node_reached", "state_change", "menu_cleared", "teacher_verify")
)
NEEDS_TARGET = {SUCCESS.index("place_transition"), SUCCESS.index("state_change")}


@dataclass
class Cand:
    kind: str
    source: int
    schema_id: int
    args: tuple
    text: str
    e_g: np.ndarray
    family: int
    type: int
    success: dict
    encoder_inputs: np.ndarray
    targets: list = field(default_factory=list)
    hazards: list = field(default_factory=list)
    target_node: int = -1
    parent: int = -1
    preconditions: list = field(default_factory=list)
    macro: list | None = None
    ttl_s: float = 60.0
    justification: str = ""
    stale: int = 0
    frontier_rank: float = 0.0
    proposal_id: int = -1
    target_source: int = 0
    hops: int = -1
    menu_verified: bool = False


def success(type_, elem=None, elem_name=None, k=None, node=None, evidence="", target_track=0):
    return dict(
        type=type_, elem=elem, elem_name=elem_name, k=k, node=node, evidence=evidence, target_track=target_track
    )


def place_e_g(desc):
    return unit(M_FIXED @ np.asarray(desc, np.float32))


def place(node, desc, kind, hops, ttl_s, rank=0.0, source=None, text=None):
    e_g, src = place_e_g(desc), SOURCE.index(kind) if source is None else source
    typ = TYPE.index("explore" if kind == "frontier" else "navigate")
    enc = encode_inputs(e_g, PLACE, typ, NODE_REACHED, None, None, 0, 0, 0, desc, None, None, 0, src)
    if text is None:
        text = f"reach place {node}" if kind == "frontier" else f"return to place {node}"
    s = success(NODE_REACHED, node=node)
    c = Cand(kind, src, -1, (None, None, node), text, e_g, PLACE, typ, s, enc, ttl_s=ttl_s, frontier_rank=rank)
    c.target_node, c.hops = node, hops
    return c


def child(parent, node, desc, hops):
    return place(node, desc, "child", hops, RECOVER_TTL_S, 0.0, TEACHER, f"reach place {node} for: {parent.text}")


def recover(e_g):
    typ, src = TYPE.index("menu"), SOURCE.index("recover")
    enc = encode_inputs(e_g, RECOVER, typ, MENU_CLEARED, None, None, 0, 0, 0, None, None, None, 0, src)
    c = Cand("recover", src, -2, ("recover", None, None), "recover", e_g, RECOVER, typ, success(MENU_CLEARED), enc)
    c.ttl_s = RECOVER_TTL_S
    return c


def keep(a):
    c = Cand("keep", a.source, a.schema_id, a.args, a.text, a.e_g, a.family, a.type, a.success, a.encoder_inputs)
    c.stale, c.frontier_rank, c.target_node = a.stale, a.frontier_rank, a.target_node
    c.menu_verified = getattr(a, "menu_verified", False)
    return c


def slot(b, f, v):
    y1, x1, y2, x2 = (int(x) for x in b)
    if not v and (y2 <= y1 or x2 <= x1):
        return None
    feat, area = np.asarray(f, np.float32), max(0, y2 - y1) * max(0, x2 - x1) / 1e6
    return dict(box=[y1, x1, y2, x2], tgt_feat=feat, cx=(x1 + x2) / 2000, cy=(y1 + y2) / 2000, area=area, valid=int(v))


def from_row(r):
    name = r["elem_name"].decode(errors="replace") or None
    elem, k = (int(r["elem"]) if r["elem"] >= 0 else None), (int(r["k"]) or None)
    node = int(r["node"]) if r["node"] >= 0 else None
    slots = [slot(b, f, v) for b, f, v in zip(r["boxes"], r["tgt_feats"], r["tgt_valid"], strict=True)]
    pre = [dict(at_node=int(r["pre_at_node"]))] if r["pre_at_node"] >= 0 else []
    if r["pre_elem"] >= 0:
        pre.append(dict(counter_elem=int(r["pre_elem"]), counter_min=int(r["pre_min"])))
    return Cand(
        "teacher",
        int(r["source"]),
        int(r["schema_id"]),
        (name, k, node) + ((int(r["target_track"]),) if r["success"] == STATE_CHANGE else ()),
        r["text"].decode(errors="replace"),
        np.asarray(r["e_g"], np.float32),
        int(r["family"]),
        int(r["type"]),
        success(int(r["success"]), elem, name, k, node, r["evidence"].decode(errors="replace"), int(r["target_track"])),
        np.asarray(r["encoder_inputs"], np.float32),
        [s for s in slots[:3] if s],
        [s for s in slots[3:] if s],
        int(r["target_node"]),
        int(r["parent"]),
        pre,
        json.loads(r["macro"].decode()) if r["macro"] else None,
        float(r["ttl_s"]),
        r["justification"].decode(errors="replace"),
        int(r["stale"]),
        0.0,
        int(r["proposal_id"]),
        menu_verified=bool(r["menu_verified"]) if "menu_verified" in r.dtype.names else False,
    )


def grounder_target(logits, F, R, C):
    y, x = divmod(int(np.argmax(logits)), C)
    y0, y1, x0, x1 = max(0, y - 1), min(R, y + 2), max(0, x - 1), min(C, x + 2)
    idx = (np.arange(y0, y1)[:, None] * C + np.arange(x0, x1)[None]).ravel()
    box = [y0 * 1000 // R, x0 * 1000 // C, y1 * 1000 // R, x1 * 1000 // C]
    feat = np.asarray(F, np.float32)[idx].mean(0)
    return dict(box=box, tgt_feat=feat, cx=(x + 0.5) / C, cy=(y + 0.5) / R, area=len(idx) / (R * C), valid=1)


def decode(e_g, type_, succ, elem, k, tgt, node, desc, hud, text, schema_id, ttl_s, teacher_on):
    if succ == TEACHER_VERIFY and not teacher_on:
        return None
    if succ in NEEDS_TARGET and tgt is None:
        if node < 0:
            return None
        succ = NODE_REACHED
    if (succ == NODE_REACHED and node < 0) or (succ == COUNTER and elem is None):
        return None
    k = max(1, int(round(k))) if succ == COUNTER else None
    elem = elem if succ == COUNTER else None
    name = hud[elem] if elem is not None else None
    fam = PLACE if succ == NODE_REACHED else FAMILY.index("text")
    enc = encode_inputs(
        e_g,
        fam,
        type_,
        succ,
        k,
        tgt["tgt_feat"] if tgt else None,
        tgt["cx"] if tgt else 0,
        tgt["cy"] if tgt else 0,
        tgt["area"] if tgt else 0,
        desc,
        None,
        None,
        0,
        SELF,
        success_elem=elem,
    )
    arg_node = node if succ == NODE_REACHED else None
    s = success(succ, elem, name, k, arg_node)
    args = (name, k, arg_node) + ((0,) if succ == STATE_CHANGE else ())
    c = Cand("student", SELF, schema_id, args, text, e_g, fam, type_, s, enc, [tgt] if tgt else [])
    c.target_node, c.ttl_s, c.target_source = node, ttl_s, 1
    return c


def eligible(metrics, cfg):
    return (
        metrics.get("intent_cos", 0) >= cfg["intent_cos_min"]
        and metrics.get("intent_switches", 0) >= cfg["min_switches"]
        and metrics.get("contract_type_acc", 0) >= cfg["contract_heads_acc_min"]
        and metrics.get("contract_success_acc", 0) >= cfg["contract_heads_acc_min"]
    )


def student_cands(st, topomap, cur, schemas, teacher_on, done, cfg_self, cfg_ttl, hops, target_eligible):
    e_g_hat, tgt = unit(st["intent_next"]), None
    if target_eligible and st.get("grounder") is not None and st["grounder"][1] >= 0.5:
        tgt = grounder_target(st["grounder"][0], st["F"], *st["grid"])
    alive = np.flatnonzero(topomap.merged_into[: topomap.next_id] == -1)
    node, desc, h = -1, None, -1
    if len(alive):
        cos = topomap.views[alive, 0] @ unit(st["tnode"])
        j = int(alive[cos.argmax()])
        if cos.max() >= cfg_self["decode_cos"] and hops(cur, j) >= 2:
            node, desc, h = j, np.asarray(topomap.views[j, 0], np.float32), hops(cur, j)
    hud, elem = list(st.get("hud", ())), int(np.argmax(st["elem_logits"]))
    elem = elem if elem < len(hud) else None
    near = schemas.nearest(e_g_hat, 1 + cfg_self["nearest_schemas"]) if schemas is not None and schemas.text else []
    lo, hi = cfg_ttl["clip"]

    def ttl(row):
        d = row["mean_duration"] if row else 0.0
        return float(np.clip(cfg_ttl["factor"] * d, lo, hi)) if d > 0 else float(cfg_ttl["default_s"])

    sid, text, row = -1, "self proposal", None
    if near and near[0][1] > schemas.merge_cos:
        sid, row = near[0][0], schemas.row(near[0][0])
        text = row["text"]
    typ, succ = int(np.argmax(st["type_logits"])), int(np.argmax(st["succ_logits"]))
    out = [decode(e_g_hat, typ, succ, elem, float(st["k"]), tgt, node, desc, hud, text, sid, ttl(row), teacher_on)]
    for sid, _ in near[: cfg_self["nearest_schemas"]]:
        r, e_g = schemas.row(sid), schemas.c[schemas.ids == sid][0]
        el, k = (hud.index(r["elem"]) if r["elem"] in hud else None), r["k"] or 1
        args = (e_g, r["type"], r["success"], el, k, tgt, node, desc, hud, r["text"], sid, ttl(r), teacher_on)
        out.append(decode(*args))
    dedup = {(d["schema_id"], tuple(d["args"])) for d in done if not d["undone"]}
    changed = {d["schema_id"] for d in done if d["success"] == STATE_CHANGE}
    out = [
        c
        for c in out
        if c is not None
        and (c.success["type"] != STATE_CHANGE or c.schema_id not in changed)
        and (c.success["type"] == COUNTER or (c.schema_id, c.args) not in dedup)
    ]
    for c in out:
        c.hops = h
    return out
