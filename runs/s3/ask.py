import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, ".")
from couch.agent.director import ASK
from couch.agent.s2 import S2

R = Path("runs/s3")
brief = yaml.safe_load(open("couch/configs/sm64.yaml"))["brief"]
stars = json.load(open("runs/t1/s2_stars.json"))["stars"]
share = json.load(open(R / "reach_sheet.json"))
top = sorted(share, key=lambda r: -r["share"])[:6]

TARGET = {"type": "object", "additionalProperties": False, "required": ["target", "looks", "not_confused_with", "verb", "success"],
          "properties": {"target": {"type": "string"}, "looks": {"type": "string"}, "not_confused_with": {"type": "string"},
                         "verb": {"type": "string", "enum": ["go", "jump", "pound"]}, "success": {"type": "string"}}}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["chosen", "excluded", "task_text", "notes"],
          "properties": {
              "chosen": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                                    "required": ["star", "missions", "first_target_seen_in", "targets", "star_evidence", "risk"],
                                                    "properties": {"star": {"type": "string"}, "missions": {"type": "string"},
                                                                   "first_target_seen_in": {"type": "array", "items": {"type": "integer"}},
                                                                   "targets": {"type": "array", "items": TARGET},
                                                                   "star_evidence": {"type": "string"}, "risk": {"type": "string"}}}},
              "excluded": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["star", "why"],
                                                      "properties": {"star": {"type": "string"}, "why": {"type": "string"}}}},
              "task_text": {"type": "string"}, "notes": {"type": "string"}}}

AGENT = f"""THE AGENT TODAY (facts, not a route):
- System 1 is a frozen policy whose own habits play every tick: from power-on it enters Bob-omb Battlefield in most episodes, crosses the start field,
  spends most of its course time in the brown-walled pit with the yellow-black checkered elevator (moving platform on a wooden pole), and in most visits
  rides up to the grassy high ground of the Chain Chomp. It CANNOT climb the mountain and never has.
- On top of the habits, a planner brings Mario's FEET to a screen point and does a verb there: go (walk/run), jump (arrive by a jump, onto something raised),
  pound (jump, then Z in the air, so the pound lands at the point). Measured: it reaches rough screen goals on the ground about 27% of the time (habits alone 8%);
  approaching and landing an act on a small raised target beside a moving enemy has not worked yet. Big, static targets on the ground work best.
- The Director (you, on live frames): you see ONE current frame at a time, never a map or history; your answer arrives 3-12 s after its frame; your point is carried
  on the world by optical flow and dropped if it leaves the view. When you give no point, the habits keep playing.
- Mistake measured last night: with a task text about the Chain Chomp's post only, the Director called the tall wooden pole with black round hubs of the checkered
  elevator in the brown pit "the Chain Chomp's post" in 133 of 211 asks (only 24 points were on the real post). Every target in the task text must carry the context
  that separates it, in one frame, from look-alikes that appear in the agent's own frames.
- Stars now persist across episodes in the game's own save file; success = the HUD star count rises. Collecting a star exits the course; later episodes may start a
  different mission at the star-select screen (System 1 presses A on whatever is highlighted), which changes which objects and stars are present.
THE SHEETS (two images): 48 views of where this agent actually goes inside the course, clustered from 8,123 own in-course frames of 53 episodes; label = #index and
the share of in-course time spent in views like it. Largest: {", ".join(f"#{r['k']} {100 * r['share']:.0f}%" for r in top)}."""

DIRECTOR = ASK.format(task="<TASK TEXT>", notes="", w=640, h=480)

QUESTION = f"""{AGENT}

THE GAME BRIEF (what System 1's controls do):
{brief}

THE SEVEN BOB-OMB BATTLEFIELD STARS (your own earlier decomposition):
{json.dumps(stars, indent=0)}

THE DIRECTOR PROMPT your task text will be inserted into (verbatim, with <TASK TEXT> replaced):
---
{DIRECTOR}
---

QUESTION. Which of the seven stars can this agent reach by chaining VISIBLE targets from where it already goes (the sheets), each step a thing visible on screen that Mario
walks to, jumps onto or ground-pounds? Choose every star that is reachable this way and no star that needs the mountain climb or anything the planner cannot do
(e.g. steering in flight, aiming a cannon, a race, a boss fight). For each chosen star: the missions in which it can be collected; the sheet indices where its first
target is visible; the ordered visible targets, each nameable in one frame, with what it looks like, what it must not be confused with in these frames, the verb,
and the visible evidence that the step succeeded; the visible evidence of the star itself; the main risk. For every other star: why it is excluded.
Then write ONE task text for the Director prompt above that covers ALL chosen stars at once: the Director sees one live frame at a time and must pick the next visible
target for whichever chosen star is in view, and give point null otherwise. At most 900 characters, plain text, no bullets needed. Be concrete about how each target
looks and what it is next to, so a look-alike gets point null."""


def main(tag, critique=None):
    text = QUESTION
    if critique:
        prev = json.load(open(R / "luna_r1.json"))
        text += f"\n\nYOUR PREVIOUS ANSWER:\n{json.dumps(prev, indent=0)}\n\nREVIEW OF IT (fix these, keep what is right, answer in full again):\n{Path(critique).read_text()}"
    (R / f"prompt_{tag}.txt").write_text(text, encoding="utf-8")
    s2 = S2(log=str(R / "s2.jsonl"), timeout=900, workers=1)
    print("weekly before", s2.weekly, flush=True)
    ans = s2.ask(text, [R / "reach_a.png", R / "reach_b.png"], schema=SCHEMA, effort="high", key=f"stars_{tag}").result(1000)
    json.dump(ans, open(R / f"luna_{tag}.json", "w"), indent=1)
    print("weekly after", s2.meter(), s2.stats(), flush=True)
    s2.close()
    print(json.dumps(ans, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
