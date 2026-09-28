import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "runs/s3/s2prec")
from couch.agent.s2 import S2
from run import D, TASK, evalset, point, true

PICK2 = ("You are System 2 of an agent that plays Super Mario 64 through System 1, which brings Mario's feet to a point on the screen and does a verb there: go, jump (arrive by jumping onto something raised), "
         "pound (ground-pound onto it).\nTHE TASK: {task}\nAnother call looked at the current frame WITHOUT knowing the task and listed what is visible:\n{objs}\n"
         "First write the context: the thing the task says the target is attached to or next to (if the task names none, the target itself). Then give index = the listed object where Mario should go next, "
         "and context_index = the listed object that is that context thing. Each must be the named thing by its listed name AND look; a generic object (a post, a ball, a pole, a platform) is not the named thing "
         "unless its listed look matches what the task says it looks like. If either one is not in the list, both are null. A wrong choice costs more than none.")
PICK2S = {"type": "object", "additionalProperties": False, "required": ["context", "index", "context_index", "verb", "why"],
          "properties": {"context": {"type": "string"}, "index": {"type": ["integer", "null"]}, "context_index": {"type": ["integer", "null"]}, "verb": {"type": "string", "enum": ["go", "jump", "pound"]}, "why": {"type": "string"}}}


def main(src="V4", v="V4b"):
    e = evalset()
    base = [json.loads(l) for l in open(D / "out" / f"{src}.jsonl")]
    out = D / "out" / f"{v}.jsonl"
    done = {json.loads(l)["i"] for l in open(out)} if out.exists() else set()
    base = [r for r in base if r["i"] not in done]
    s2 = S2(log=str(D / "out" / f"{v}_s2.jsonl"), workers=8)

    def job(r):
        objs = (r["inventory"] or {}).get("objects") or []
        txt = "\n".join(f"{k}: {o.get('name')} | looks: {o.get('looks')} | attached to/touching: {o.get('attached_to')}" for k, o in enumerate(objs)) or "(nothing listed)"
        t0 = time.time()
        a = s2.ask(PICK2.format(task=TASK, objs=txt), [], schema=PICK2S).result()
        dt = time.time() - t0
        k, c = (a or {}).get("index"), (a or {}).get("context_index")
        ok = all(isinstance(q, int) and 0 <= q < len(objs) for q in (k, c))
        pt = point(objs[k], 2) if ok else None
        return {"i": r["i"], "set": r["set"], "answer": a, "point": pt, "true": true(e, r["i"], pt), "secs": r["secs_inv"] + dt, "secs_pick": dt}

    with ThreadPoolExecutor(8) as ex, open(out, "a") as fh:
        for n, r in enumerate(ex.map(job, base)):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
    print(v, "done", s2.stats(), flush=True)
    s2.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
