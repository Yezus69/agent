import json, sys
from pathlib import Path
sys.path.insert(0, ".")
from couch.agent.s2 import S2
R = Path("runs/s3")
SCH = {"type": "object", "additionalProperties": False, "required": ["markers", "coins_on_route", "hazards", "notes"],
       "properties": {"markers": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["order", "name", "looks", "where", "verb", "confusable_with"],
                                  "properties": {"order": {"type": "integer"}, "name": {"type": "string"}, "looks": {"type": "string"}, "where": {"type": "string"}, "verb": {"type": "string", "enum": ["go", "jump", "pound"]}, "confusable_with": {"type": "string"}}}},
                      "coins_on_route": {"type": "string"}, "hazards": {"type": "string"}, "notes": {"type": "string"}}}
Q = ("From your knowledge of Super Mario 64, Bob-omb Battlefield (first mission layout): an agent that reaches the Chain Chomp's grassy area must learn to climb the mountain "
     "to the summit. It cannot judge height or follow a dirt path from a single low-resolution frame (it confuses the brown-walled pit's floor with the mountain path), "
     "but it can reliably recognise DISTINCTIVE objects once they are named, and walk, jump or ground-pound to them. List, in route order from the Chain Chomp area to the "
     "summit, the distinctive objects and structures that mark the way (things visible from the previous marker if possible: bridges, gates, fences, specific trees, rolling "
     "iron balls and where they come from, coins or coin lines, signs, the summit's features), how each looks in the game, where it is relative to the previous one, the verb, "
     "and what it could be confused with. Also say which yellow coins lie on or next to the route. Be honest about uncertainty; do not invent objects.")
s2 = S2(log=str(R / "s2_markers.jsonl"), timeout=600.0)
a = s2.ask(Q, [], schema=SCH, key="markers", effort="high").result(700)
(R / "luna_markers.json").write_text(json.dumps(a, indent=1))
print(json.dumps(a, indent=1))
