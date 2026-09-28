import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, ".")
from couch.agent.director import ASK
from couch.agent.s2 import S2

R = Path("runs/s3")
exec(Path(R / "ask.py").read_text().split("DIRECTOR = ")[0].split("TARGET = ")[0])
AGENT = Path(R / "ask.py").read_text().split('AGENT = f"""')[1].split('"""')[0]
share = json.load(open(R / "reach_sheet.json"))
top = sorted(share, key=lambda r: -r["share"])[:6]
AGENT = AGENT.replace('{", ".join(f"#{r[\'k\']} {100 * r[\'share\']:.0f}%" for r in top)}', ", ".join(f"#{r['k']} {100 * r['share']:.0f}%" for r in top))
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["where_path_starts", "targets", "hazards", "progress_cues", "summit_evidence", "task_text"],
          "properties": {"where_path_starts": {"type": "string"},
                         "targets": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["target", "looks", "not_confused_with", "verb"],
                                                                "properties": {"target": {"type": "string"}, "looks": {"type": "string"}, "not_confused_with": {"type": "string"}, "verb": {"type": "string", "enum": ["go", "jump", "pound"]}}}},
                         "hazards": {"type": "string"}, "progress_cues": {"type": "string"}, "summit_evidence": {"type": "string"}, "task_text": {"type": "string"}}}
Q = f"""{AGENT}

THE GAME BRIEF (what System 1's controls do):
{brief}

THE DIRECTOR PROMPT your task text will be inserted into (verbatim, <TASK TEXT> replaced):
---
{ASK.format(task="<TASK TEXT>", notes="", w=640, h=480)}
---
The owner wants ALL stars. You found that climbing Bob-omb Battlefield's mountain is the one capability that unlocks most remaining stars (summit King Bob-omb,
Koopa the Quick's race, the mountain red coins, 100 coins). The agent must LEARN to climb: the Director will point it along the way on live frames, the planner executes,
and the successful climbs are then distilled into System 1's own network so it climbs by itself.
Write the Director task for CLIMBING from where the agent already goes (see the sheets) to the summit, as a chain of targets each visible in one frame: where the uphill
path starts relative to the Chain Chomp's high ground and the pit, what to point at next on any frame (e.g. the farthest visible stretch of the brown dirt path that rises
toward the summit, never a cliff face), verbs (jump over rolling iron balls, gaps), look-alikes to reject, hazards, visible cues that Mario is higher than before, and what
proves the summit. The task text must be under 900 characters and self-contained."""
s2 = S2(log=str(R / "s2_climb.jsonl"), timeout=600.0)
a = s2.ask(Q, [str(R / "reach_a.png"), str(R / "reach_b.png")], schema=SCHEMA, key="climb1", effort="high", scale=1).result(600)
(R / "luna_climb.json").write_text(json.dumps(a, indent=1))
(R / "task_climb.txt").write_text(a["task_text"] if a else "")
print(json.dumps(a, indent=1))
