"""What an agent's ./try, ./note and ./board do: put a slip into the judge's box and wait for the answer. An agent can write nothing else of the record."""
import json
import os
import sys
import time
import uuid

kind, who, rest = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3:]
room = os.path.dirname(who["inbox"]) + "/rooms/" + who["room"]
ask = {k: who[k] for k in ("group", "house", "room")} | dict(kind=kind, ticket=uuid.uuid4().hex[:8])
if "--help" in rest or "-h" in rest:
    sys.exit('./try FILE.py "the idea in one line" [--against N]      ./note "what you found out"      ./board')
if kind == "try":
    if "--against" in rest:
        i = rest.index("--against")
        ask["against"] = int(rest[i + 1].strip("#"))
        del rest[i : i + 2]
    if len(rest) < 2:
        sys.exit('./try FILE.py "the idea in one line" [--against N]')
    ask |= dict(file=rest[0], idea=rest[1])
elif kind == "note":
    if not rest:
        sys.exit('./note "what you found out"')
    ask |= dict(text=" ".join(rest))
if kind == "wait":
    answer = f"{room}/in/{rest[0]}"
else:
    slip = f"{who['inbox']}/{time.time():.3f}-{ask['ticket']}"
    with open(slip + ".part", "w") as f:
        json.dump(ask, f)
    os.rename(slip + ".part", slip + ".json")
    answer = f"{room}/in/{ask['ticket']}"
end = time.time() + 540
while time.time() < end:
    if os.path.exists(answer):
        print(open(answer).read())
        sys.exit()
    time.sleep(0.5)
print(f"still in the queue; ask again with: python3 {os.path.abspath(__file__)} wait '{json.dumps(who)}' {ask['ticket']}")
