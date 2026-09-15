import copy
import hashlib
import re
from dataclasses import asdict

from couch.teacher.client import Reply, image_part
from couch.teacher.schema import valid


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


def menu_messages(current, budget=560, image_model=None, full_text=False):
    transcription = (
        "Transcribe the readable panel text exactly, up to 240 characters, including visible numerical "
        "requirements and controller instructions. Do not complete unreadable words from game knowledge. "
        if full_text
        else "Transcribe one short line exactly as it appears inside that panel. "
    )
    prompt = (
        "Inspect this image for a visible menu or dialogue panel containing readable "
        "choices, instructions or conversation. "
        + transcription
        + "Ignore HUD counters, HUD icons, world objects and decorative writing. "
        "Use only this image. Do not infer a panel from knowledge of the game. "
        "If no readable menu or dialogue panel is visible, return visible false and text null."
    )
    return [{"role": "user", "content": [image_part(current, budget, image_model), {"type": "text", "text": prompt}]}]


def menu_contract(contract):
    return contract.get("type") == "menu" or contract.get("success", {}).get("type") == "menu_cleared"


def semantic_label(label):
    if not isinstance(label, str) or not any(c.isalpha() for c in label):
        return False
    words = re.findall(r"\w+", label.casefold())
    coordinate = "".join(
        w
        for w in words
        if w
        not in {
            "grid",
            "cell",
            "cells",
            "point",
            "points",
            "coordinate",
            "coordinates",
            "and",
        }
    )
    return re.fullmatch(r"(?:[a-z]{1,3}[0-9]{1,3})+", coordinate) is None


def refine(client, js, current, config, image_model=None, active=None):
    out, records = copy.deepcopy(js), []
    contract = out.get("contract") or {}
    menu = menu_contract(contract) or contract.get("action") == "keep" and menu_contract(active or {})
    if config.get("menu_check", False) and menu:
        request = menu_messages(
            current, config.get("image_tokens", 560), image_model, config.get("remember_dialogue", False)
        )
        reply = client.chat(request, "MENU_VISIBLE")
        ok = reply.ok and not reply.aborted
        obj = reply.obj or {}
        valid = ok and obj.get("visible") is True and isinstance(obj.get("text"), str) and bool(obj["text"].strip())
        absent = ok and obj.get("visible") is False and obj.get("text") is None
        records.append(
            dict(
                kind="MENU_VISIBLE",
                source_sha256=hashlib.sha256(current).hexdigest(),
                messages=request,
                reply=asdict(reply),
                accepted=valid,
                explicit_absence=absent,
            )
        )
        if absent or reply.aborted:
            out["macro"] = None
            return out, records
    targets = out.get("targets") or []
    if not targets:
        return out, records
    raw_label = targets[0].get("label", "")
    label = raw_label.strip() if isinstance(raw_label, str) else ""
    out["targets"] = []
    if not semantic_label(label):
        out["macro"] = None
        records.append(
            dict(
                kind="GROUND_LABEL",
                label=label,
                source_sha256=hashlib.sha256(current).hexdigest(),
                messages=[],
                reply=asdict(Reply("", None, False, "not_requested", 0, 0, 0.0, False)),
                accepted=False,
                reason="unusable target label; name the object in label and put coordinates in cell or box_2d",
            )
        )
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


def absent_target(records, current):
    digest = hashlib.sha256(current).hexdigest()
    for record in records:
        reply = record.get("reply") or {}
        obj = reply.get("obj") or {}
        if (
            record.get("kind", "GROUND") == "GROUND"
            and record.get("source_sha256") == digest
            and semantic_label(record.get("label"))
            and reply.get("ok")
            and not reply.get("aborted")
            and valid("GROUND", obj)
            and obj.get("visible") is False
            and obj.get("box_2d") is None
        ):
            return record["label"]
    return None
