import json
from collections import Counter
R = [r for r in json.load(open("runs/s3/climb/audit/fires_all_bridge.json")) if r["run"] >= 2 and r["level"] == 9 and r["mario"][1] < 150]
def where(x, z):
    return "spawn_side(x<-2300)" if x < -2300 else "under_bridgeA" if x < -1000 and z > 4800 else "pit_east(x>-1000)" if x >= -1000 else "west_corridor"
print(len(R), Counter(where(r["mario"][0], r["mario"][2]) for r in R))
