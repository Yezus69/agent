import json

import jsonschema

from couch.configs import load

CFG = load()["teacher"]

LIVE = json.loads(
    """{"type":"object","required":["situation","progress","damage","contract","targets","macro","hud_changed","narrative_delta"],
 "properties":{
  "situation":{"type":"string","maxLength":300},
  "progress":{"enum":["regressed","none","partial","achieved"]},
  "damage":{"enum":["none","damage","death"]},
  "stuck_diagnosis":{"type":"string","maxLength":200},
  "contract":{"anyOf":[
     {"type":"object","required":["action"],"properties":{"action":{"const":"keep"}},"additionalProperties":false},
     {"type":"object","required":["action","text","type","success","timeout_s"],"properties":{
        "action":{"const":"new"},
        "text":{"type":"string","minLength":8,"maxLength":120},
        "type":{"enum":["navigate","interact","collect","avoid","survive","menu","explore","other"]},
        "success":{"type":"object","required":["type","completion_evidence"],"properties":{
           "type":{"enum":["counter","node_reached","place_transition","state_change","menu_cleared","teacher_verify"]},
           "elem":{"type":["string","null"]},"k":{"type":["integer","null"]},"node":{"type":["integer","null"]},
           "completion_evidence":{"type":"string","minLength":8,"maxLength":160}}},
        "preconditions":{"type":"array","maxItems":2,"items":{"type":"object","properties":{"at_node":{"type":["integer","null"]},"counter_elem":{"type":["string","null"]},"counter_min":{"type":["integer","null"]}}}},
        "parent":{"type":["integer","null"]},
        "timeout_s":{"type":"integer","minimum":20,"maximum":180},
        "target_node":{"type":["integer","null"]}}}]},
  "targets":{"type":"array","maxItems":3,"items":{"type":"object","properties":{"label":{"type":"string"},"box_2d":{"type":"array","items":{"type":"integer"},"minItems":4,"maxItems":4}}}},
  "hazards":{"type":"array","maxItems":3,"items":{"type":"object","properties":{"label":{"type":"string"},"box_2d":{"type":"array","items":{"type":"integer"},"minItems":4,"maxItems":4}}}},
  "macro":{"type":["array","null"],"maxItems":8,"items":{"type":"object","required":["control","value","ms"],
     "properties":{"control":{"type":"string"},"value":{"type":"string"},"ms":{"type":"integer","minimum":50,"maximum":3000}}}},
  "hud_reads":{"type":"object","additionalProperties":{"type":["number","null"]}},
  "hud_changed":{"type":"boolean"},
  "narrative_delta":{"type":"object","properties":{
     "places_add":{"type":"array","items":{"type":"object","properties":{"node":{"type":"integer"},"name":{"type":"string"},"notes":{"type":"string"}}}},
     "hazards_add":{"type":"array","items":{"type":"object","properties":{"node":{"type":["integer","null"]},"text":{"type":"string"}}}},
     "beliefs":{"type":"string","maxLength":600}}}}}"""
)
NEW = LIVE["properties"]["contract"]["anyOf"][1]
SUCCESS = NEW["properties"]["success"]["properties"]["type"]["enum"]
DAMAGE = LIVE["properties"]["damage"]["enum"]
BOX = {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 1000}, "minItems": 4, "maxItems": 4}
COLS, ROWS = CFG["pointing_probe"]["som_grid"]


def obj(required, **props):
    return {"type": "object", "required": list(required.split()), "properties": props}


def string(n):
    return {"type": "string", "maxLength": n}


def array(items, n=None):
    return {"type": "array", "items": items} | ({"maxItems": n} if n else {})


sp = NEW["properties"]["success"]["properties"]
NEW["properties"]["success"] = {
    "anyOf": [
        obj(
            "type completion_evidence elem k",
            **(
                sp
                | dict(
                    type={"const": "counter"},
                    elem={"type": "string", "minLength": 1},
                    k={"type": "integer", "minimum": 1},
                )
            ),
        ),
        obj(
            "type completion_evidence node",
            **(sp | dict(type={"const": "node_reached"}, node={"type": "integer", "minimum": 0})),
        ),
        obj("type completion_evidence", **(sp | dict(type={"enum": SUCCESS[2:]}))),
    ]
}
NEW["properties"]["target_node"]["minimum"] = 0
CELL = {"type": "string", "pattern": f"^[A-{chr(64 + COLS)}][1-{ROWS}]$"}
LIVE_SOM = json.loads(json.dumps(LIVE))
for key in ("targets", "hazards"):
    LIVE_SOM["properties"][key]["items"] = obj("cell", label=string(40), cell=CELL) | {"additionalProperties": False}


CLIP = obj(
    "within end_state damage caption",
    within={"enum": ["closer", "same", "farther"]},
    end_state={"type": "integer", "minimum": 0, "maximum": 3},
    damage={"enum": DAMAGE},
    caption=string(120),
)
SCHEMA = {
    "LIVE": LIVE,
    "CONTROL_REVIEW": obj(
        "image_a_facts image_b_facts preferred evidence damage",
        image_a_facts=string(200),
        image_b_facts=string(200),
        preferred={"enum": ["A", "B", "equal", "unknown"]},
        evidence=string(160),
        damage={"enum": ["none", "damage", "death", "unknown"]},
    )
    | {"additionalProperties": False},
    "RETRO": obj("A B preferred", A=CLIP, B=CLIP, preferred={"enum": ["A", "B", "equal"]}),
    "VERIFY": obj("achieved evidence", achieved={"enum": ["yes", "no", "unknown"]}, evidence=string(160)),
    "STRATEGY": obj(
        "narrative plan shelve no_progress restart",
        narrative=obj(
            "game controls hud root_schema places hazards beliefs",
            game=string(300),
            controls=string(400),
            hud=string(300),
            root_schema=string(200),
            places=array(obj("node name notes", node={"type": "integer"}, name=string(40), notes=string(120)), 16),
            hazards=array(obj("node text", node={"type": ["integer", "null"]}, text=string(120)), 8),
            beliefs=string(600),
        ),
        plan=array(obj("text success_type", text=string(120), success_type={"enum": SUCCESS}), 3) | {"minItems": 3},
        shelve=array(obj("schema_text reason", schema_text=string(120), reason=string(120)), 8),
        no_progress={"type": "boolean"},
        restart={"type": "boolean"},
    ),
    "STRATEGY_ROOT": obj(
        "root_elems root_verify_text",
        root_elems=array(string(40), 8),
        root_verify_text={"type": ["string", "null"], "maxLength": 160},
    ),
    "HUD_SCHEMA": obj(
        "elements hud_changed",
        elements=array(
            obj(
                "name box_2d type polarity progress lives value",
                name=string(40),
                box_2d=BOX,
                type={"enum": ["counter", "bar", "timer", "text", "icon"]},
                polarity={"enum": ["+", "-"]},
                progress={"type": "boolean"},
                lives={"type": "boolean"},
                value={"type": ["number", "null"]},
            ),
            8,
        ),
        hud_changed={"type": "boolean"},
    ),
    "HUD_CHANGE": obj("changed", changed={"type": "boolean"}) | {"additionalProperties": False},
    "CONTROLS": obj(
        "controls confirm pause camera",
        controls=array(obj("control effect", control=string(24), effect=string(80))),
        confirm={"type": ["string", "null"], "maxLength": 24},
        pause={"type": ["string", "null"], "maxLength": 24},
        back={"type": ["string", "null"], "maxLength": 24},
        camera=array(string(24), 8),
    ),
    "POINT": obj("label box_2d", label=string(40), box_2d=BOX),
    "POINT_SOM": obj("label cell", label=string(40), cell=CELL),
    "GROUND": obj(
        "visible description box_2d",
        visible={"type": "boolean"},
        description=string(180),
        box_2d={"anyOf": [BOX, {"type": "null"}]},
    ),
    "MENU_VISIBLE": obj(
        "visible text",
        visible={"type": "boolean"},
        text={"type": ["string", "null"], "maxLength": 240},
    ),
}
SCHEMA["HUD_READ"] = SCHEMA["HUD_FOLLOWUP"] = obj(
    "before after changed",
    before={"type": ["number", "null"]},
    after={"type": ["number", "null"]},
    changed={"type": "boolean"},
)
THINKING = set()
MAX_TOKENS = {
    "LIVE": 1024,
    "RETRO": 512,
    "VERIFY": 128,
    "STRATEGY": 1536,
    "STRATEGY_ROOT": 128,
    "HUD_SCHEMA": 1024,
    "HUD_CHANGE": 32,
    "HUD_FOLLOWUP": 64,
    "HUD_READ": 64,
    "CONTROLS": 1024,
    "POINT": 64,
    "POINT_SOM": 48,
    "GROUND": 192,
    "MENU_VISIBLE": 160,
    "CONTROL_REVIEW": 384,
}


def enum_schema(kind, names, role_names=None, som=False, full_contract=False, node_ids=None):
    s = json.loads(json.dumps(LIVE_SOM if kind == "LIVE" and som else SCHEMA[kind]))
    if kind == "LIVE":
        s["properties"]["macro"]["items"]["properties"]["control"] = {"enum": list(names)}
        if full_contract:
            s["properties"]["contract"] = s["properties"]["contract"]["anyOf"][1]
        if node_ids is not None:
            contract = s["properties"]["contract"]
            p = (contract if full_contract else contract["anyOf"][1])["properties"]
            branches = p["success"]["anyOf"]
            node_branch = next(b for b in branches if b["properties"]["type"].get("const") == "node_reached")
            if node_ids:
                node_branch["properties"]["node"] = {"enum": list(node_ids)}
            else:
                branches.remove(node_branch)
            p["target_node"] = {"enum": [None, *node_ids]}
            p["preconditions"]["items"]["properties"]["at_node"] = {"enum": [None, *node_ids]}
            narrative = s["properties"]["narrative_delta"]["properties"]
            if node_ids:
                narrative["places_add"]["items"]["properties"]["node"] = {"enum": list(node_ids)}
            else:
                narrative["places_add"]["maxItems"] = 0
            narrative["hazards_add"]["items"]["properties"]["node"] = {"enum": [None, *node_ids]}
    elif kind == "STRATEGY_ROOT":
        s["properties"]["root_elems"]["items"] = {"enum": list(names)}
    else:
        s["properties"]["controls"]["items"]["properties"]["control"] = {"enum": list(names)}
        roles = list(role_names if role_names is not None else names)
        for key in ("confirm", "pause", "back"):
            s["properties"][key] = {"enum": [*roles, None]}
        s["properties"]["camera"]["items"] = {"enum": roles}
    return s


def valid(kind, o, schema=None):
    try:
        jsonschema.validate(o, schema or SCHEMA[kind])
        return True
    except jsonschema.ValidationError:
        return False
