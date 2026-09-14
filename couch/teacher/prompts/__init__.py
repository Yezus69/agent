import json
from pathlib import Path

from couch.teacher.client import image_part, som
from couch.teacher.schema import CFG, COLS, ROWS

HERE = Path(__file__).resolve().parent
P = {p.stem: p.read_text().strip() for p in HERE.glob("*.txt")}
SYSTEM = P["system"]
T = CFG["image_tokens"]


def text(s):
    return {"type": "text", "text": s}


def labelled(ctx, label, jpegs, budget):
    return [text(label)] + [image_part(j, budget, ctx.get("image_model")) for j in jpegs]


def clip(ctx, jpegs, budget):
    n = len(jpegs)
    return [
        p for i, j in enumerate(jpegs) for p in labelled(ctx, "now" if i == n - 1 else f"t-{n - 1 - i} s", [j], budget)
    ]


def thumbs(ctx, pairs):
    return [p for nid, j in pairs for p in labelled(ctx, f"node {nid}", [j], T["thumb"])]


def live(ctx):
    parts = [
        text("Brief: " + ctx["brief"]),
        text("Controls: " + (ctx["controls"] or "unknown yet")),
        text("HUD: " + (ctx["hud"] or "no schema yet")),
        text("Completed goals (ledger): " + ("; ".join(ctx["done"]) or "none")),
        text("Active contract: " + (ctx["active"] or "none")),
    ]
    if not ctx.get("current_only"):
        parts.insert(0, text("Narrative: " + (ctx["narrative"] or "none yet")))
        parts += [text("Stats: " + ctx["stats"])] + thumbs(ctx, ctx["thumbs"]) + clip(ctx, ctx["clip"], T["clip"])
    if ctx.get("motor"):
        parts += [text("Recent observed control experiments: " + json.dumps(ctx.get("motor_history", [])))]
        if ctx.get("experiment"):
            ex = ctx["experiment"]
            parts += [text("Previous executed experiment for goal " + ex["goal"] + ": " + ex["actions"])]
            for label, frame in zip(
                ("before previous experiment", "after previous experiment"), ctx["experiment_frames"], strict=True
            ):
                parts += labelled(ctx, label, [frame], T["current"])
    current = som(ctx["current"]) if ctx.get("som") else ctx["current"]
    parts += labelled(ctx, "current frame", [current], ctx.get("current_image_tokens", T["current"]))
    if ctx.get("stuck") and not ctx.get("current_only"):
        parts.append(text("The fast policy is stuck: no new place and no progress for 90 s. Give stuck_diagnosis."))
        for k, c in enumerate(ctx.get("failure_clips") or []):
            parts += labelled(ctx, f"failure clip {k + 1}", c, T["clip"])
    line = P["live"]
    if ctx.get("full_contract"):
        line = line.replace(
            "contract: keep the active one, or new.",
            "contract: action new with complete text, type, success and timeout_s on every reply. "
            "Repeat the full active goal when still appropriate; the manager decides whether to continue or change. "
            "When the visible opportunity differs from the active goal, describe its own goal and success type.",
        )
    if ctx.get("current_only") and not ctx.get("motor"):
        line = (
            "Only the current frame is shown. The active contract and brief describe intentions, not what is visible. "
            "Describe the actual current scene before choosing a goal. A menu or dialog must be visibly present "
            "in this frame; an earlier menu instruction is not evidence that it remains open. "
            "No clip is available: report progress none and damage none "
            "unless the current frame itself establishes them. " + line
        )
    if ctx.get("macro_controls"):
        line += " Allowed macro control names: " + ", ".join(ctx["macro_controls"]) + "."
    if ctx.get("motor"):
        line = line.replace(
            "use button macros to jump, confirm, or attack when useful; the agent steers toward the target box itself.",
            "choose the next short control experiment from the current frame and observed action effects.",
        )
        line += (
            " You control locomotion as well as buttons. Give exactly one macro stage of at most 2000 ms. "
            "The stage releases every unnamed control. "
            "To press buttons simultaneously with a stick stage, "
            "add with: [{control: button_name, value: tap or hold}]. "
            "Use the visible character, reachable ground, and target to choose a direction and duration. "
            "Correct a failed direction using the observed outcomes; do not repeat an ineffective experiment forever. "
            "The two experiment frames are historical; the last frame is current and determines the next action. "
            "Use camera controls when needed to see the path. The goal can be a reachable intermediate waypoint "
            "when the final target is obstructed. Never invent a map node."
            " Allow time for multiple control experiments and their reviews when setting the goal timeout."
        )
    if ctx.get("som"):
        line = line.replace("boxes [y1,x1,y2,x2] on the 0-1000 grid", "cell labels")
        line = (
            line.replace("target box", "target cell")
            .replace("its box", "its cell")
            .replace("boxes of dangers", "cells of dangers")
        )
        line += (
            f" The current frame has columns A to {chr(64 + COLS)} from left to right and rows 1 to {ROWS}"
            " from top to bottom. For each target or hazard, return cell:"
            " the label of the cell holding most of that object."
        )
    line += (
        " For each target or hazard, label is a short object noun phrase describing what to find. "
        "Put coordinates only in cell or box_2d, never in label."
    )
    return parts + [text(line)]


def retro(ctx):
    return (
        labelled(ctx, "Clip A", ctx["A"], T["clip"])
        + labelled(ctx, "Clip B", ctx["B"], T["clip"])
        + [text(P["retro"].replace("{G}", ctx["goal"]))]
    )


def verify(ctx):
    line = P["verify"].replace("{G}", ctx["goal"]).replace("{completion_evidence}", ctx["evidence"])
    if ctx.get("transition"):
        line += (
            " This is a transition criterion: yes requires a change from the source state in Image 1"
            " to the destination state in Image 2 by the requested transition or interaction."
            " If the criterion was already satisfied in Image 1, answer no."
            " Camera movement or a different view alone is insufficient;"
            " if the transition cannot be established, answer unknown."
        )
    return (
        labelled(ctx, "Image 1", [ctx["before"]], T["current"])
        + labelled(ctx, "Image 2", [ctx["after"]], T["current"])
        + [text(line)]
    )


def strategy(ctx):
    parts = [
        text("Narrative: " + (ctx["narrative"] or "none yet")),
        text("Brief: " + ctx["brief"]),
        text("Ledger: " + (ctx["ledger_summary"] or "empty")),
    ] + thumbs(ctx, ctx["thumbs"])
    if ctx.get("avoid"):
        parts.append(
            text(
                "No real progress for 30+ minutes. The first plan item must differ from these recent schemas: "
                + ctx["avoid"]
            )
        )
    for k, c in enumerate(ctx.get("failure_clips") or []):
        parts += labelled(ctx, f"failure clip {k + 1}", c, T["clip"])
    return parts + [text(P["strategy"])]


def strategy_root(ctx):
    head = [text("Brief: " + ctx["brief"]), text("HUD schema: " + ctx["hud"])]
    return head + labelled(ctx, "current frame", [ctx["current"]], T["schema"]) + [text(P["root"])]


def hud_schema(ctx):
    prev = [text("Previous HUD schema: " + ctx["hud"])] if ctx.get("hud") else []
    return prev + labelled(ctx, "current frame", [ctx["current"]], T["schema"]) + [text(P["hud_schema"])]


def hud_change(ctx):
    return [
        image_part(ctx["crop"], T["thumb"], ctx.get("image_model")),
        text(P["hud_change"].format(name=ctx["name"], type=ctx["type"])),
    ]


def hud_followup(ctx):
    line = P["hud_followup"].format(name=ctx["name"], type=ctx["type"], hud=ctx["hud"], gap=ctx["gap"])
    return (
        labelled(ctx, "Image 1", [ctx["before"]], T["hud_read"])
        + labelled(ctx, "Image 2", [ctx["current"]], T["hud_read"])
        + [text(line)]
    )


def controls(ctx):
    ref = ctx.get("reference") or []
    parts = [text("Brief: " + ctx["brief"])] if ctx.get("brief") else []
    if ctx.get("control_hints"):
        parts += [text("Declared control hints (prior): " + json.dumps(ctx["control_hints"]))]
    parts += labelled(ctx, "no input (reference)", ref, T["clip"]) if ref else []
    parts += [p for name, frames in ctx["controls"] for p in labelled(ctx, f"control {name}", frames, T["clip"])]
    names, eff = ctx.get("names") or [name for name, _ in ctx["controls"]], ctx.get("effects")
    head = f"Known effects of every control: {eff}\n" if eff else ""
    if ref:
        head += "The first 4 frames (reference) show the character while no control is held; "
        head += "compare each control's frames with them. "
    return parts + [
        text(P["controls"].format(effects=head, names=", ".join(names), roles=", ".join(ctx.get("role_names", names))))
    ]


def point(ctx):
    if ctx.get("som"):
        grid = P["point_som"].format(cols=f"A to {chr(64 + COLS)}", rows=ROWS)
        return [image_part(som(ctx["current"]), T["current"], ctx.get("image_model")), text(grid)]
    return [image_part(ctx["current"], T["current"], ctx.get("image_model")), text(P["point"])]


BUILD = {
    "LIVE": live,
    "RETRO": retro,
    "VERIFY": verify,
    "STRATEGY": strategy,
    "STRATEGY_ROOT": strategy_root,
    "HUD_SCHEMA": hud_schema,
    "HUD_CHANGE": hud_change,
    "HUD_FOLLOWUP": hud_followup,
    "HUD_READ": hud_followup,
    "CONTROLS": controls,
    "POINT": point,
    "POINT_SOM": lambda ctx: point(ctx | {"som": True}),
}


def messages(kind, ctx):
    system = SYSTEM
    if kind == "LIVE" and ctx.get("current_only"):
        system = (
            "You are the slow planner for an agent playing a video game from the screen with a gamepad. "
            "You see one current frame, the brief, controls, HUD readings, "
            "active contract and verified completed goals.\n"
            "Rules:" + system.split("Rules:", 1)[1]
        )
    if kind == "LIVE" and ctx.get("som"):
        system = system.replace(
            "a bounding box for the target ([y1,x1,y2,x2], 0-1000)", "the label of the cell holding most of the target"
        )
        system = system.replace("Never box HUD", "Never select HUD").replace(
            "toward the box you give", "toward the cell you give"
        )
    if kind == "LIVE" and ctx.get("motor"):
        system = system.replace(
            "Do not give steering advice: the agent steers itself toward the box you give. "
            "A macro is for button presses (jump, confirm, attack) in control names, open-loop, max 5 s; "
            "use one when the policy is stuck.",
            "Propose short controller experiments, including steering, from current visual evidence and observed "
            "action outcomes. Macros are full actions: all unnamed controls are released. "
            "Useful experiments train a fast policy. Describe uncertainty honestly.",
        ).replace(
            "You see one current frame,",
            "You see a current frame and, when available, before/after control experiments,",
        )
    return [{"role": "system", "content": system}, {"role": "user", "content": BUILD[kind](ctx)}]
