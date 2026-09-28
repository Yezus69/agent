import json
import re
import subprocess
import sys
from pathlib import Path

run = sys.argv[1]
plan = json.load(open("runs/t1/plan_chomp2.json"))
table = subprocess.run(["C:/Program Files/Python310/python.exe", "runs/t1/attempts.py", run], capture_output=True, text=True).stdout
prompt = ("You are System 2 of a game-playing agent. System 1 executes your PLAN with generic primitives: goto(object) steers toward the object's detector; do(verb) near object presses the button sequence "
          "when the object's base point is within 'radius' px horizontally of the avatar's feet and at most 'far' px above the feet row (dv, in screen pixels at 320x240; larger dv = farther away); "
          "a 'wait' step holds until the context object shrinks on screen; you judge the frame after the verb. Current plan:\n" + json.dumps(plan, indent=1) +
          "\n\nMeasured outcomes of every attempt in the last run (the distances in game units come from an evaluation-only oracle; System 1 never sees them). Each attempt row: dv/du/r/far are the trigger "
          "geometry in pixels, d_trigger = Mario's distance to the post when the verb started, speed = his forward speed then (units per frame; 32 is a full run), d_land = where the ground pound landed, "
          "on_post = landed on the post (true success), luna = your three verdicts on the frame after. Summary and bins by dv:\n" + table +
          "\nFirst 40 rows:\n" + "\n".join(json.dumps(r) for r in json.load(open(f"{run}/attempts.json"))[:40]) +
          "\n\nRevise the plan so that more pounds land ON the post: choose 'far' and 'radius' ranges per step from the data (which dv bins landed closest?), decide whether the run-up needs speed "
          "(a longer approach before triggering), whether the wait step helps or costs attempts, and whether the check statements or timing should change (the check frame is taken 1.2 s after the "
          "verb ends, when the avatar is visible). Answer JSON only: {\"diagnosis\": str, \"plan\": <full revised plan json in the same language>, \"expected\": str}.")
cmd = ["C:/Program Files/Python310/python.exe", str(Path.home() / ".claude/skills/codex/bridge.py"), "ask", "--model", "gpt-6-luna", "--effort", "high", "--max-weekly", "97", "--no-web", "--tag", "critique2", "--timeout", "8", "--prompt", prompt]
r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
m = re.search(r"\[full answer: (.*?)\]", r.stdout)
txt = open(m.group(1).strip(), encoding="utf-8").read() if m else r.stdout
open(f"{run}/critique2.json", "w", encoding="utf-8").write(txt)
try:
    j = json.loads(txt[txt.index("{"):txt.rindex("}") + 1])
    json.dump(j["plan"], open("runs/t1/plan_chomp3.json", "w"), indent=1)
    print("DIAGNOSIS:", j.get("diagnosis"))
    print("EXPECTED:", j.get("expected"))
    print("steps:", json.dumps(j["plan"].get("steps"))[:1500])
except Exception as e:
    print("could not parse", e, txt[:500])
