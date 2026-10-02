import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score import EVAL_COURSE, EVAL_NPC_DIALOG, EVAL_POST, EVAL_POUND_LAND

from couch.agent.chain import IDENT, LOOK, RULE, parse_look, read_brief

SEQ = "The image shows {n} frames of the game screen, left to right, taken at {when} relative to a moment of the agent's play; the first is EARLIER and the last is NOW."


def frames(path, ticks):
    with np.load(path) as z:
        tk, jp, off = z["tick"], z["jpg"], z["off"]
        out = []
        for t in ticks:
            j = int(np.argmin(np.abs(tk - t)))
            if abs(int(tk[j]) - t) > 5:
                return None
            out.append(np.asarray(Image.open(__import__("io").BytesIO(jp[off[j]:off[j + 1]].tobytes())).convert("RGB")))
        return out


def strip(ims, labels):
    h, w = ims[0].shape[:2]
    img = Image.new("RGB", (len(ims) * w, h + 14))
    d = ImageDraw.Draw(img)
    for k, (im, label) in enumerate(zip(ims, labels)):
        img.paste(Image.fromarray(im), (k * w, 14))
        d.text((k * w + 4, 1), label, fill=(255, 255, 0))
    return np.asarray(img)


def events(arms, event="release", within=250):
    pos, neg = [], []
    for arm in arms:
        for p in sorted(glob.glob(f"{arm}/eval_trace/*.npz")):
            with np.load(p) as z:
                if "action" not in z.files:
                    continue
                c = z["level"] == EVAL_COURSE
                a = z["action"]
                dd, y = np.hypot(z["x"] - EVAL_POST[0], z["z"] - EVAL_POST[2]), z["y"] - EVAL_POST[1]
                if event == "release":
                    hits = np.flatnonzero((a == EVAL_NPC_DIALOG) & (dd < within) & c)[:1]
                else:
                    land = np.flatnonzero(np.diff((a == EVAL_POUND_LAND).astype(int)) == 1) + 1
                    hits = np.array([k for k in land if dd[k] < 90 and y[k] > 100 and c[k]], int)
                near = np.flatnonzero(c & (dd < 300) & (dd > 0))
            ep = Path(arm) / "episodes" / Path(p).name
            if not ep.exists():
                continue
            for t in hits:
                pos.append((str(ep), int(t)))
            for t in near[(near % 10 == 0)]:
                if all(abs(int(t) - int(h)) > 300 for h in hits):
                    neg.append((str(ep), int(t)))
    return pos, neg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="+")
    p.add_argument("--chain", required=True)
    p.add_argument("--k", type=int, required=True, help="index of the clip condition to test")
    p.add_argument("--model", default="gpt-6-astra")
    p.add_argument("--effort", default="medium")
    p.add_argument("--format", choices=("seq", "pair"), default="seq")
    p.add_argument("--span", default="-10,0,10,20", help="frame offsets in ticks from the event for seq; pair uses the first and last")
    p.add_argument("--controls", type=int, default=100)
    p.add_argument("--event", choices=("release", "pound"), default="release")
    p.add_argument("--text", help="override the condition text")
    p.add_argument("--object", help="override the condition's object")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--brief", default="couch/configs/sm64.yaml")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    from couch.agent.s2 import S2

    c = json.loads(Path(args.chain).read_text())
    q = dict(c["conditions"][args.k])
    if args.text:
        q["text"] = args.text
    if args.object:
        q["object"] = args.object
    context = f"The agent's objective is {json.dumps(c['star'])} in {c['where']}; its steps: " + "; ".join(x["text"] + (f" (object: {x['object']})" if x.get("object") else "") for x in c["conditions"]) + ". "
    offs = [int(x) for x in args.span.split(",")]
    pos, neg = events(args.arms, args.event)
    rng = np.random.default_rng(args.seed)
    neg = [neg[i] for i in rng.choice(len(neg), min(args.controls, len(neg)), replace=False)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s2 = S2(model=args.model, log=str(out / "s2.jsonl"), timeout=240.0, workers=6)
    jobs, rows = [], []
    for label, items in (("release", pos), ("control", neg)):
        for ep, t in items:
            ims = frames(ep, [t + o for o in offs])
            if ims is None:
                rows.append({"label": label, "episode": ep, "tick": t, "answer": None, "skipped": True})
                continue
            if args.format == "pair":
                img = strip([ims[0], ims[-1]], ("EARLIER", "NOW"))
                what, about = "The image shows an EARLIER frame (left) and the frame NOW (right) of the game screen.", "of the change from EARLIER to NOW"
            else:
                img = strip(ims, ["EARLIER"] + [f"{o / 10:+.0f} s" for o in offs[1:-1]] + ["NOW"])
                what, about = SEQ.format(n=len(ims), when=", ".join(f"{o / 10:+.0f} s" for o in offs)), "of the change from EARLIER to NOW"
            text = LOOK.format(game=read_brief(args.brief), context=context, what=what, about=about, text=q["text"], ident=IDENT.format(obj=q["object"]) if q.get("object") else "")
            path = out / f"{label}_{Path(ep).stem}_{t}.jpg"
            Image.fromarray(img).save(path, quality=92)
            jobs.append((label, ep, t, path, s2.ask(text, [path], key=label, effort=args.effort, scale=1)))
    for label, ep, t, path, f in jobs:
        a = f.result(600)
        rows.append({"label": label, "episode": ep, "tick": t, "image": str(path), "answer": a, "true": parse_look(a) == 1})
    s2.close()
    tp = sum(r.get("true") is True for r in rows if r["label"] == "release")
    fp = sum(r.get("true") is True for r in rows if r["label"] == "control")
    n_pos, n_neg = sum(r["label"] == "release" and not r.get("skipped") for r in rows), sum(r["label"] == "control" and not r.get("skipped") for r in rows)
    summary = {"model": args.model, "format": args.format, "event": args.event, "condition": q["text"], "releases": n_pos, "confirmed": tp, "controls": n_neg, "false_positives": fp, "s2": s2.stats()}
    (out / "results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
