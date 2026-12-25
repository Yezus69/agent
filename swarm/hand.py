"""The commands of an agent of `swarm build`: put a slip into the judge's box and wait for the answer. An agent can write nothing else of what all share."""
import json
import os
import sys
import time
import uuid

kind, me, rest = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3:]
if kind == "dry":  # needs nobody
    os.execv(me["python"], [me["python"], "-B", me["dry"], *rest])
room = me["room"] if me["room"].startswith("/") else os.path.dirname(me["inbox"]) + "/rooms/" + me["room"]
if kind == "again":
    ticket = rest[0]
else:
    ticket = uuid.uuid4().hex[:8]
    slip = f"{me['inbox']}/{time.time():.3f}-{ticket}"
    with open(slip + ".part", "w") as f:
        json.dump(dict(kind=kind, who=me["who"], room=me["room"], args=rest, ticket=ticket), f)
    os.rename(slip + ".part", slip + ".json")
answer, end = f"{room}/in/{ticket}", time.time() + 560
while time.time() < end:
    if os.path.exists(answer):
        print(open(answer).read())
        sys.exit()
    time.sleep(0.3)
print(f"no answer yet; ask again with: python3 {os.path.abspath(__file__)} again '{json.dumps(me)}' {ticket}")
