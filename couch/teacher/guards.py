from dataclasses import dataclass

import cv2
import numpy as np

from couch.adapter.base import STICK
from couch.configs import load
from couch.runtime.probe import neutral
from couch.student.goal_encoder import encode_inputs

FAMILY = ["text", "place", "recover"]
TYPE = ["navigate", "interact", "collect", "avoid", "survive", "menu", "explore", "other"]
SUCCESS = ["counter", "node_reached", "place_transition", "state_change", "menu_cleared", "teacher_verify"]
SOURCE = ["teacher", "self", "frontier", "return", "recover"]
OUTCOME = ["success", "timeout", "death", "superseded", "reset", "unconfirmed"]
CONSISTENT = {
    "collect": ("counter",),
    "navigate": ("node_reached", "place_transition", "teacher_verify"),
    "menu": ("menu_cleared",),
}
GUARDS = load("sm64")["teacher"]["guards"]
TRACKER = load("sm64")["perception"]["tracker"]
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
    target_track: int = 0
    menu_verified: bool = False


def overlay(box, boxes, frac):
    y1, x1, y2, x2 = box
    area = max(0, y2 - y1) * max(0, x2 - x1)
    return area > 0 and any(
        max(0, min(y2, b[2]) - max(y1, b[0])) * max(0, min(x2, b[3]) - max(x1, b[1])) >= frac * area for b in boxes
    )


def active_success(active):
    s = active.success
    return s["type"] if isinstance(s, dict) else s


def same_criterion(evidence, active):
    if active is None or not evidence:
        return False
    s = active.success
    return evidence == (s.get("evidence") if isinstance(s, dict) else getattr(active, "evidence", None))


def same_goal(success, target_node, elem, k, boxes, active, tracked=None, evidence=None):
    if active is None or active.source != SOURCE.index("teacher"):
        return False
    s = active.success
    st = active_success(active)
    if success != st:
        return False
    if success == SUCCESS.index("teacher_verify") and not same_criterion(evidence, active):
        return False
    ae, ak = (
        (s.get("elem_name") or s.get("elem"), s.get("k"))
        if isinstance(s, dict)
        else (active.elem_name or None, active.k or None)
    )
    if success == SUCCESS.index("counter"):
        return (elem, k) == (ae, ak)
    if success == SUCCESS.index("menu_cleared"):
        return True
    if target_node is not None and target_node >= 0 and target_node == active.target_node:
        return True
    old = [t["box"] for t in active.targets] if hasattr(active, "targets") else active.boxes
    old = old + ([tracked] if tracked is not None else [])
    for a in boxes:
        for b in old:
            inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
            union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            if union > 0 and inter / union >= GUARDS["same_goal_keep_iou"]:
                return True
    return False


def repeat_goal(text, type_, success, args, active, evidence=None):
    return (
        active is not None
        and active.source == SOURCE.index("teacher")
        and (
            (type_ == TYPE.index("navigate") and success == SUCCESS.index("place_transition"))
            or (success == SUCCESS.index("teacher_verify") and same_criterion(evidence, active))
        )
        and active.text == text
        and active.type == type_
        and active_success(active) == success
        and active.args == args
    )


def menu_rejected(type_, armed, nocontrol, ctrl, pause_recent, menu_verified=False):
    return (
        type_ == TYPE.index("menu")
        and armed
        and not nocontrol
        and ctrl > GUARDS["menu_reject_ctrl_above"]
        and not pause_recent
        and not menu_verified
    )


def guarded_macro(macro, tracked, motor=False):
    if not macro or sum(m["ms"] for m in macro) > (2000 if motor else GUARDS["macro_total_ms"]):
        return None
    if (
        not motor
        and tracked
        and all(m["control"].lower() in STICK or m["control"].lower().startswith("stick_") for m in macro)
    ):
        return None
    return macro


def macro_controls(spec):
    names = [n for name, kind, _ in spec.factors for n in ([name] if kind == "grid" else spec.names[name])]
    return list(dict.fromkeys(names + (list(STICK) if any(kind == "grid" for _, kind, _ in spec.factors) else [])))


def bind_target(rows, schema_id, box, F, R, C, new_id):
    seen, uncertain = set(), []
    y, x = np.indices((R, C))
    inside = ((y + 0.5) * 1000 / R >= box[0]) & ((y + 0.5) * 1000 / R < box[2])
    inside &= ((x + 0.5) * 1000 / C >= box[1]) & ((x + 0.5) * 1000 / C < box[3])
    Fn = None if F is None else F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-6)
    for r in rows:
        track = int(r["target_track"])
        if r["schema_id"] != schema_id or r["success"] != SUCCESS.index("state_change") or track <= 0 or track in seen:
            continue
        seen.add(track)
        if Fn is None or not r["tgt_valid"][0]:
            uncertain.append(track)
            continue
        template = np.asarray(r["tgt_feats"][0], np.float32)
        sim = (Fn @ (template / max(np.linalg.norm(template), 1e-6))).reshape(R, C)
        peak, rc = np.unravel_index(sim.argmax(), sim.shape), TRACKER["reacquire"]
        outside = (abs(y - peak[0]) > rc["neighbourhood"] // 2) | (abs(x - peak[1]) > rc["neighbourhood"] // 2)
        if sim[peak] < rc["min_sim"] or sim[outside].max(initial=-1) >= sim[peak] - rc["margin"]:
            uncertain.append(track)
            continue
        _, labels = cv2.connectedComponents((sim > TRACKER["area_thresh"]).astype(np.uint8), connectivity=4)
        component = labels[peak]
        if component and np.any(inside & (labels == component)):
            return track, "same"
    return (uncertain[0], "ambiguous") if uncertain else (new_id, "new")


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
    macro = js.get("macro") or []
    for m in [m for stage in macro for m in [stage, *stage.get("with", [])]]:
        if m["control"] not in ctx["macro_controls"]:
            return None, f"requery: unknown macro control {m['control']!r}; use an adapter control name"
    try:
        decode_macro(macro, ctx["action_spec"], ctx["hz"])
    except (ValueError, KeyError) as exc:
        return None, f"requery: {exc}"
    boxes = [o["box_2d"] for k in ("targets", "hazards") for o in js.get(k) or [] if "box_2d" in o]
    if any(len(b) != 4 or not (0 <= b[0] < b[2] <= 1000 and 0 <= b[1] < b[3] <= 1000) for b in boxes):
        return None, "box: point to a nonempty box within the 0-1000 image grid"
    if any(overlay(b, ctx["hud_boxes"], ctx["reject_overlay_frac"]) for b in boxes):
        return None, "overlay: point to a world object, not a screen overlay"
    c = js["contract"]
    if c["action"] == "keep":
        if not ctx["active_instance"]:
            return None, "requery: no active contract to keep; propose a new goal"
        if ctx["tag"]["instance"] != ctx["active_instance"]:
            return None, "requery: the tagged contract is no longer active; propose a new goal"
        return None, "keep"
    s = c.get("success") or {}
    type_, st = c.get("type"), s.get("type")
    elem, k, node = s.get("elem"), s.get("k"), s.get("node")
    if type_ not in TYPE or st not in SUCCESS:
        return None, "requery: no checkable success"
    if menu_rejected(
        TYPE.index(type_),
        ctx.get("idm_armed", False),
        ctx.get("nocontrol", False),
        ctx.get("ctrl", 0),
        ctx.get("pause_recent", False),
        ctx.get("menu_verified", False),
    ):
        return None, "menu: the agent has control and no pause control was recently pressed"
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
    if ctx.get("full_contract") and repeat_goal(
        text, TYPE.index(type_), SUCCESS.index(st), args, active, s.get("completion_evidence")
    ):
        return None, "keep"
    if same_goal(
        SUCCESS.index(st),
        place,
        elem,
        k,
        [o["box_2d"] for o in js.get("targets") or [] if "box_2d" in o],
        active,
        ctx.get("tracked_box"),
        s.get("completion_evidence"),
    ):
        return None, "keep"
    if (
        ctx.get("lost")
        and active is not None
        and active.source == SOURCE.index("teacher")
        and active_success(active) == SUCCESS.index(st)
        and (st != "teacher_verify" or same_criterion(s.get("completion_evidence"), active))
        and float(e_g @ active.e_g) > table.merge_cos
    ):
        return None, "keep"
    sent_t = ctx["tag"]["t"]
    F, R, C = ctx["replay_F"](sent_t), ctx["R"], ctx["C"]
    targets = [target(o, F, sent_t, R, C) for o in (js.get("targets") or [])[:3] if o.get("box_2d")]
    hazards = [target(o, F, sent_t, R, C) for o in (js.get("hazards") or [])[:3] if o.get("box_2d")]
    if st in ("place_transition", "state_change") and not targets:
        return None, f"requery: success {st} needs the target's box in targets[0]"
    track = 0
    if st == "state_change":
        rows = ctx.get("target_rows", [])
        track, binding = bind_target(rows, schema_id, targets[0]["box"], F, R, C, len(rows) + 1)
        completed = [d for d in ctx["done"] if d["schema_id"] == schema_id and tuple(d["args"][:3]) == args]
        if binding == "ambiguous" and completed:
            track = int(completed[-1]["args"][3])
        args += (track,)
        counts = ctx.get("track_counts")
        if counts is not None:
            counts[binding] = counts.get(binding, 0) + 1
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
    macro = guarded_macro(js.get("macro"), ctx.get("tracked", False), ctx.get("motor", False))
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
        ctx["hud"].index(elem) if elem is not None else None,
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
        success=dict(
            type=SUCCESS.index(st),
            elem=elem,
            k=k,
            node=node,
            evidence=s.get("completion_evidence") or "",
            target_track=track,
        ),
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
        target_track=track,
        menu_verified=bool(ctx.get("menu_verified", False)),
    )
    return contract, "new"


def decode_macro(macro, action_spec, tick_hz, isolated=False):
    base, slot, grids, i = neutral(action_spec), {}, [], 0
    for name, kind, n in action_spec.factors:
        if kind == "grid":
            slot[name.lower()], grids = i, grids + [i]
        else:
            slot.update({b.lower(): i + j for j, b in enumerate(action_spec.names[name])})
        i += 1 if kind == "grid" else n
    rows, masks = [], []
    for m in macro or []:
        control, value, n = m["control"], m["value"].lower(), max(1, round(m["ms"] * tick_hz / 1000))
        control = control.lower()
        if control not in slot and not (grids and control in STICK):
            raise ValueError(f"unknown macro control {m['control']!r}")
        a = np.tile(base, (n, 1))
        mask = np.zeros(a.shape, bool)
        grid = slot.get(control) in grids or control not in slot and bool(grids) and control in STICK
        allowed = (*STICK, "hold", "release") if control in slot else ("hold", "release")
        if not grid:
            allowed = (*LEVEL, "tap", "press")
        if value not in allowed:
            raise ValueError(
                f"unsupported macro value {m['value']!r} for control {m['control']!r}; expected {', '.join(allowed)}"
            )
        if grid:
            if control in slot:
                cell = STICK.get(value, STICK["center"])
            else:
                cell = STICK["center"] if value == "release" else STICK[control]
            idx = slot[control] if control in slot else grids[0]
            a[:, idx], mask[:, idx] = cell, True
        elif control in slot:
            mask[:, slot[control]] = True
            if value in ("tap", "press"):
                a[0, slot[control]] = 1
            else:
                a[:, slot[control]] = LEVEL[value]
        for extra in m.get("with", []):
            ea, em = decode_macro([dict(extra, ms=m["ms"])], action_spec, tick_hz)
            if (mask & em).any():
                raise ValueError("macro stage sets the same factor twice")
            a[em], mask[em] = ea[em], True
        rows.append(a)
        masks.append(np.ones_like(mask) if isolated else mask)
    return (
        (np.concatenate(rows).astype(np.int16), np.concatenate(masks))
        if rows
        else (np.zeros((0, len(base)), np.int16), np.zeros((0, len(base)), bool))
    )


def stale(tag_ended_t, now, window_s):
    return tag_ended_t is not None and now - tag_ended_t >= window_s
