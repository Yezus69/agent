import copy
import hashlib
from dataclasses import asdict

from couch.teacher.client import image_part


def messages(current, label, budget=560, image_model=None):
    prompt = (
        f"Find this target in the image: {label}. "
        "For an entrance, identify the actual doorway or walk-through opening. "
        "Inspect the image, not your knowledge of the game. First describe the visible appearance. "
        "visible is false if the target is outside the image or hidden. "
        "Do not substitute a window, decoration, the player character or a HUD icon for the target. "
        "If visible, box_2d is its tight bounding box [ymin,xmin,ymax,xmax] with each coordinate "
        "on a 0 to 1000 scale; otherwise null."
    )
    return [{"role": "user", "content": [image_part(current, budget, image_model), {"type": "text", "text": prompt}]}]


def accepted(reply):
    if not reply.ok or not reply.obj.get("visible"):
        return False
    box = reply.obj.get("box_2d")
    return (
        isinstance(box, list)
        and len(box) == 4
        and all(isinstance(v, int) and 0 <= v <= 1000 for v in box)
        and box[0] < box[2]
        and box[1] < box[3]
    )


def menu_messages(current, budget=560, image_model=None):
    prompt = (
        "Inspect this image for a visible menu or dialogue panel containing readable "
        "choices, instructions or conversation. "
        "Transcribe one short line exactly as it appears inside that panel. "
        "Ignore HUD counters, HUD icons, world objects and decorative writing. "
        "Use only this image. Do not infer a panel from knowledge of the game. "
        "If no readable menu or dialogue panel is visible, return visible false and text null."
    )
    return [{"role": "user", "content": [image_part(current, budget, image_model), {"type": "text", "text": prompt}]}]


def menu_contract(contract):
    return contract.get("type") == "menu" or contract.get("success", {}).get("type") == "menu_cleared"


def refine(client, js, current, config, image_model=None, active=None):
    out, records = copy.deepcopy(js), []
    contract = out.get("contract") or {}
    menu = menu_contract(contract) or contract.get("action") == "keep" and menu_contract(active or {})
    if config.get("menu_check", False) and menu:
        request = menu_messages(current, config.get("image_tokens", 560), image_model)
        reply = client.chat(request, "MENU_VISIBLE")
        ok = reply.ok and not reply.aborted
        obj = reply.obj or {}
        valid = ok and obj.get("visible") is True and isinstance(obj.get("text"), str) and bool(obj["text"].strip())
        absent = ok and obj.get("visible") is False and obj.get("text") is None
        records.append(dict(
            kind="MENU_VISIBLE", source_sha256=hashlib.sha256(current).hexdigest(),
            messages=request, reply=asdict(reply), accepted=valid, explicit_absence=absent,
        ))
        if absent:
            out["macro"] = None
            return out, records
    targets = out.get("targets") or []
    if not targets:
        return out, records
    label = targets[0].get("label", "").strip()
    out["targets"] = []
    if not label:
        return out, records
    request = messages(current, label, config.get("image_tokens", 560), image_model)
    reply = client.chat(request, "GROUND")
    valid = accepted(reply)
    records.append(
        dict(
            kind="GROUND",
            label=label,
            source_sha256=hashlib.sha256(current).hexdigest(),
            messages=request,
            reply=asdict(reply),
            accepted=valid,
        )
    )
    if valid:
        out["targets"] = [dict(label=label, box_2d=reply.obj["box_2d"])]
    return out, records
