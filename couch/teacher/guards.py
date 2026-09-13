from dataclasses import dataclass

import numpy as np

from couch.adapter.base import STICK
from couch.configs import load
from couch.runtime.probe import neutral
from couch.student.goal_encoder import encode_inputs

FAMILY = ["text", "place", "recover"]
TYPE = ["navigate", "interact", "collect", "avoid", "survive", "menu", "explore", "other"]
SUCCESS = ["counter", "node_reached", "place_transition", "state_change", "menu_cleared", "teacher_verify"]
SOURCE = ["teacher", "self", "frontier", "return", "recover"]
OUTCOME = ["success", "timeout", "death", "superseded", "reset"]
CONSISTENT = {"collect": ("counter",), "navigate": ("node_reached", "place_transition"), "menu": ("menu_cleared",)}
GUARDS = load("sm64")["teacher"]["guards"]
CAP_N, CAP_S = 3, 3600
LEVEL = {"hold": 2, "pull": 2, "half": 1, "release": 0}


@dataclass
class Contract:
    instance_id: int
    schema_id: int
    text: str
    e_g: np.ndarray
    family: int
    type: int
    targets: list
    hazards: list
    target_node: int
    parent_instance_id: int
    preconditions: list
    success: dict
    macro: list | None
    ttl_s: float
    justification: str
    source: int
    hops_at_start: int
    target_source: int
    stale: int
    encoder_inputs: np.ndarray
    issued_t: int
    sent_frame_t: int
    args: tuple


def overlay(box, boxes, frac):
    y1, x1, y2, x2 = box
    area = max(0, y2 - y1) * max(0, x2 - x1)
    return area > 0 and any(
        max(0, min(y2, b[2]) - max(y1, b[0])) * max(0, min(x2, b[3]) - max(x1, b[1])) >= frac * area for b in boxes
    )


def target(o, F, sent_t, R, C):
    y1, x1, y2, x2 = (int(v) for v in o["box_2d"])
    feat, valid = np.zeros(128, np.float32), 0
    if F is not None:
        ry, rx = (np.arange(R) + 0.5) * 1000 / R, (np.arange(C) + 0.5) * 1000 / C
        inside = ((ry >= y1) & (ry < y2))[:, None] & ((rx >= x1) & (rx < x2))[None]
        idx = np.flatnonzero(inside.ravel())
        if len(idx):
            feat, valid = np.asarray(F, np.float32)[idx].mean(0), 1
    return dict(
        label=o.get("label", ""),
        box=[y1, x1, y2, x2],
        sent_frame_t=sent_t,
        tgt_feat=feat,
        cx=(x1 + x2) / 2000,
        cy=(y1 + y2) / 2000,
        area=max(0, y2 - y1) * max(0, x2 - x1) / 1e6,
        valid=valid,
    )


def apply(js, ctx):
    boxes = [o["box_2d"] for k in ("targets", "hazards") for o in js.get(k) or [] if "box_2d" in o]
    if any(len(b) != 4 or not (0 <= b[0] < b[2] <= 1000 and 0 <= b[1] < b[3] <= 1000) for b in boxes):
        return None, "box: point to a nonempty box within the 0-1000 image grid"
    if any(overlay(b, ctx["hud_boxes"], ctx["reject_overlay_frac"]) for b in boxes):
        return None, "overlay: point to a world object, not a screen overlay"
    c = js["contract"]
    if c["action"] == "keep":
        return None, "keep"
    s = c.get("success") or {}
    type_, st = c.get("type"), s.get("type")
    elem, k, node = s.get("elem"), s.get("k"), s.get("node")
    if type_ not in TYPE or st not in SUCCESS:
        return None, "requery: no checkable success"
    if not c.get("text"):
        return None, "requery: the contract needs a text"
    if type_ in CONSISTENT and st not in CONSISTENT[type_]:
        return None, f"consistency: type {type_} needs success {' or '.join(CONSISTENT[type_])}"
    if elem is not None and elem not in ctx["hud"]:
        return None, f"elem: {elem!r} is not a HUD element of {ctx['hud']}"
    if (st == "counter" and (elem is None or not k or k < 1)) or (st == "node_reached" and node is None):
        return None, f"requery: success {st} lacks its argument"
    tnode = c.get("target_node")
    place = int(node) if st == "node_reached" else -1
    hops = ctx["hops"](place) if place >= 0 else -1
    if place >= 0 and (hops is None or hops < 2):
        return None, f"unreachable: node {place} is {hops} hops away"
    if place < 0 and tnode is not None:
        h = ctx["hops"](int(tnode))
        if h is not None and h >= 0:
            place, hops = int(tnode), h
    pre = c.get("preconditions") or []
    at = next((int(p["at_node"]) for p in pre if p.get("at_node") is not None), None)
    ce = next((p["counter_elem"] for p in pre if p.get("counter_elem") in ctx["hud"]), None)
    cm = next((p.get("counter_min") or 0 for p in pre if p.get("counter_elem") == ce), 0) if ce else 0
    text = c.get("text") or ""
    e_g, args, table = np.asarray(ctx["embed"]([text])[0], np.float32), (elem, k, node), ctx["schemas"]
    near = table.nearest(e_g, 1)
    schema_id = near[0][0] if near and near[0][1] > table.merge_cos else table.next_id
    active = ctx.get("active")
    if active is not None and (active.schema_id, active.args) == (schema_id, args):
        return None, "keep"
    t, hz, g = ctx["t"], ctx["hz"], GUARDS
    until = ctx["shelved"].get((schema_id, args))
    if until is not None and t < until:
        return None, f"shelved: until t={until / hz:.0f} s"
    done = [d for d in ctx["done"] if d["schema_id"] == schema_id and tuple(d["args"]) == args]
    if sum(t - d["t"] < CAP_S * hz for d in done) >= CAP_N:
        ctx["shelved"][(schema_id, args)] = t + CAP_S * hz
        return None, f"cap: completed {CAP_N} times in the last hour; shelved 1 h"
    justification = ""
    if done and st != "counter":
        d = done[-1]
        line = f"completed at t={d['t'] / hz:.0f} s, node {d['node']}"
        if not d["undone"]:
            return None, f"dedup: {line}; you are still there"
        justification = f"{line}; undone"
    lo, hi = g["ttl_s"]
    ttl = float(np.clip(c.get("timeout_s") or hi, lo, hi))
    macro = js.get("macro") or None
    if macro and sum(m["ms"] for m in macro) > g["macro_total_ms"]:
        macro = None
    sent_t = ctx["tag"]["t"]
    F, R, C = ctx["replay_F"](sent_t), ctx["R"], ctx["C"]
    targets = [target(o, F, sent_t, R, C) for o in (js.get("targets") or [])[:3] if o.get("box_2d")]
    hazards = [target(o, F, sent_t, R, C) for o in (js.get("hazards") or [])[:3] if o.get("box_2d")]
    if st in ("place_transition", "state_change") and not targets:
        return None, f"requery: success {st} needs the target's box in targets[0]"
    fam = FAMILY.index("place" if st == "node_reached" else "text")
    tg = targets[0] if targets else None
    enc = encode_inputs(
        e_g,
        fam,
        TYPE.index(type_),
        SUCCESS.index(st),
        k,
        tg["tgt_feat"] if tg else None,
        tg["cx"] if tg else 0,
        tg["cy"] if tg else 0,
        tg["area"] if tg else 0,
        ctx["desc"](place) if place >= 0 else None,
        ctx["desc"](at) if at is not None else None,
        ctx["hud"].index(ce) if ce else None,
        cm,
        SOURCE.index("teacher"),
    )
    parent = c.get("parent")
    contract = Contract(
        instance_id=ctx["next_instance_id"](),
        schema_id=table.assign(e_g, text, TYPE.index(type_), SUCCESS.index(st), args),
        text=text,
        e_g=e_g,
        family=fam,
        type=TYPE.index(type_),
        targets=targets,
        hazards=hazards,
        target_node=place,
        parent_instance_id=-1 if parent is None else int(parent),
        preconditions=pre,
        success=dict(type=SUCCESS.index(st), elem=elem, k=k, node=node, evidence=s.get("completion_evidence") or ""),
        macro=macro,
        ttl_s=ttl,
        justification=justification,
        source=SOURCE.index("teacher"),
        hops_at_start=hops,
        target_source=0,
        stale=0,
        encoder_inputs=enc,
        issued_t=t,
        sent_frame_t=sent_t,
        args=args,
    )
    return contract, "new"


def decode_macro(macro, action_spec, tick_hz):
    base, slot, grids, i = neutral(action_spec), {}, [], 0
    for name, kind, n in action_spec.factors:
        if kind == "grid":
            slot[name], grids = i, grids + [i]
        else:
            slot.update({b: i + j for j, b in enumerate(action_spec.names[name])})
        i += 1 if kind == "grid" else n
    rows = []
    for m in macro or []:
        control, value, n = m["control"], m["value"].lower(), max(1, round(m["ms"] * tick_hz / 1000))
        control = control.upper() if control.upper() in slot else control.lower()
        a = np.tile(base, (n, 1))
        if control in STICK or slot.get(control) in grids:
            cell = STICK["center"] if value == "release" else STICK.get(control, STICK.get(value, STICK["center"]))
            a[:, slot[control] if control in slot else grids[0]] = cell
        elif control in slot:
            if value in ("tap", "press"):
                a[0, slot[control]] = 1
            else:
                a[:, slot[control]] = LEVEL.get(value, 0)
        rows.append(a)
    return np.concatenate(rows).astype(np.int16) if rows else np.zeros((0, len(base)), np.int16)


def stale(tag_ended_t, now, window_s):
    return tag_ended_t is not None and now - tag_ended_t >= window_s
