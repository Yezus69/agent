from pathlib import Path

from couch.teacher.client import image_part, som
from couch.teacher.schema import CFG, COLS, ROWS

HERE = Path(__file__).resolve().parent
P = {p.stem: p.read_text().strip() for p in HERE.glob("*.txt")}
SYSTEM = P["system"]
T = CFG["image_tokens"]


def text(s):
    return {"type": "text", "text": s}


def labelled(label, jpegs, budget):
    return [text(label)] + [image_part(j, budget) for j in jpegs]


def clip(jpegs, budget):
    n = len(jpegs)
    return [p for i, j in enumerate(jpegs) for p in labelled("now" if i == n - 1 else f"t-{n - 1 - i} s", [j], budget)]


def thumbs(pairs):
    return [p for nid, j in pairs for p in labelled(f"node {nid}", [j], T["thumb"])]


def live(ctx):
    parts = [
        text("Narrative: " + (ctx["narrative"] or "none yet")),
        text("Brief: " + ctx["brief"]),
        text("Controls: " + (ctx["controls"] or "unknown yet")),
        text("HUD: " + (ctx["hud"] or "no schema yet")),
        text("Completed goals (ledger): " + ("; ".join(ctx["done"]) or "none")),
        text("Active contract: " + (ctx["active"] or "none")),
        text("Stats: " + ctx["stats"]),
    ]
    parts += (
        thumbs(ctx["thumbs"]) + clip(ctx["clip"], T["clip"]) + labelled("current frame", [ctx["current"]], T["current"])
    )
    if ctx.get("stuck"):
        parts.append(text("The fast policy is stuck: no new place and no progress for 90 s. Give stuck_diagnosis."))
        for k, c in enumerate(ctx.get("failure_clips") or []):
            parts += labelled(f"failure clip {k + 1}", c, T["clip"])
    return parts + [text(P["live"])]


def retro(ctx):
    return (
        labelled("Clip A", ctx["A"], T["clip"])
        + labelled("Clip B", ctx["B"], T["clip"])
        + [text(P["retro"].replace("{G}", ctx["goal"]))]
    )


def verify(ctx):
    return (
        labelled("Image 1", [ctx["before"]], T["current"])
        + labelled("Image 2", [ctx["after"]], T["current"])
        + [text(P["verify"].replace("{G}", ctx["goal"]).replace("{completion_evidence}", ctx["evidence"]))]
    )


def strategy(ctx):
    parts = [
        text("Narrative: " + (ctx["narrative"] or "none yet")),
        text("Brief: " + ctx["brief"]),
        text("Ledger: " + (ctx["ledger_summary"] or "empty")),
    ] + thumbs(ctx["thumbs"])
    for k, c in enumerate(ctx.get("failure_clips") or []):
        parts += labelled(f"failure clip {k + 1}", c, T["clip"])
    return parts + [text(P["strategy"])]


def strategy_root(ctx):
    head = [text("Brief: " + ctx["brief"]), text("HUD schema: " + ctx["hud"])]
    return head + labelled("current frame", [ctx["current"]], T["schema"]) + [text(P["root"])]


def hud_schema(ctx):
    prev = [text("Previous HUD schema: " + ctx["hud"])] if ctx.get("hud") else []
    return prev + labelled("current frame", [ctx["current"]], T["schema"]) + [text(P["hud_schema"])]


def hud_change(ctx):
    return [image_part(ctx["crop"], T["thumb"]), text(P["hud_change"].format(name=ctx["name"], type=ctx["type"]))]


def hud_followup(ctx):
    line = P["hud_followup"].format(name=ctx["name"], type=ctx["type"], hud=ctx["hud"], gap=ctx["gap"])
    return (
        labelled("Image 1", [ctx["before"]], T["hud_read"])
        + labelled("Image 2", [ctx["current"]], T["hud_read"])
        + [text(line)]
    )


def controls(ctx):
    ref = ctx.get("reference") or []
    parts = labelled("no input (reference)", ref, T["clip"]) if ref else []
    parts += [p for name, frames in ctx["controls"] for p in labelled(f"control {name}", frames, T["clip"])]
    names, eff = ctx.get("names") or [name for name, _ in ctx["controls"]], ctx.get("effects")
    head = f"Known effects of every control: {eff}\n" if eff else ""
    if ref:
        head += "The first 4 frames (reference) show the character while no control is held; "
        head += "compare each control's frames with them. "
    return parts + [text(P["controls"].format(effects=head, names=", ".join(names)))]


def point(ctx):
    if ctx.get("som"):
        grid = P["point_som"].format(cols=f"A to {chr(64 + COLS)}", rows=ROWS)
        return [image_part(som(ctx["current"]), T["current"]), text(grid)]
    return [image_part(ctx["current"], T["current"]), text(P["point"])]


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
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": BUILD[kind](ctx)}]
