import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent import player, two
from couch.agent.hands import HEADS
from couch.agent.motor import Head
from couch.agent.s2 import QUIET, S2
from couch.configs import load as config
from distil import courses, names


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Q3: the parent checkpoint (f5's Dyn, foot and flow, the f5_sol reflex head, fresh chunk and twin heads at weight 0) and the time-zero notebook, one REFLECT call on the brief alone")
    ap.add_argument("--dyn", default="/home/yezus/agent/runs/hands/f5/dyn.pt")
    ap.add_argument("--reflex", default="/home/yezus/agent/runs/lab/Q2-C0c-sol/20261025-215819/head_final.pt")
    ap.add_argument("--bodies", type=int, default=16)
    ap.add_argument("--buttons", default="A,B,Z,C_LEFT,C_RIGHT,C_UP,C_DOWN,START")
    ap.add_argument("--points", type=float, default=1.0)
    ap.add_argument("--model", default=two.MODEL, choices=two.MODELS, help="the thinker model frozen in the manifest (plays and reflects)")
    ap.add_argument("--notebook", default="", help="bind this earlier time-zero notebook (its files, so its hash is unchanged) instead of making a new one; no Codex call")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    brief, buttons = config("sm64")["brief"].strip(), a.buttons.split(",")
    if a.notebook:
        (out / "notebook").mkdir(parents=True, exist_ok=True)
        for name in ("notebook.md", "assign.json", "ledger.json", "notes.jsonl", "places.jsonl", "reflected"):
            if (Path(a.notebook) / name).exists():
                shutil.copy(Path(a.notebook) / name, out / "notebook" / name)
        book = player.Notebook(out / "notebook")
        bind(a, out, brief, buttons, book.text, book.assign, {"notebook_from": a.notebook, "weekly": None})
        return
    book = player.Notebook(out / "notebook")
    if book.text or book.assign:
        raise SystemExit(f"{out / 'notebook'} already holds a notebook")
    s2 = S2(model=a.model, effort=two.EFFORT, workers=2, timeout=600.0, log=str(out / "s2_raw.jsonl"), max_weekly=99, base=player.BASE, instructions=QUIET)
    w0 = s2.weekly
    if w0 is None:
        raise SystemExit("the Codex weekly meter cannot be read")
    s2.max_weekly = w0 + a.points
    text = player.reflect_text(brief, book, [], [[] for _ in range(a.bodies)], [], a.bodies)
    (out / "reflect_prompt.txt").write_text(text)
    ans = s2.ask(text, [], schema=player.REFLECTED, effort=two.EFFORT, key="reflect:time-zero", scale=1, model=a.model, timeout=600.0).result(660)
    w1 = s2.meter()
    s2.close()
    ok = isinstance(ans, dict) and isinstance(ans.get("notebook"), str) and ans["notebook"].strip() and len(ans["notebook"].split()) <= 1400 and isinstance(ans.get("assign"), list)
    if not ok:
        raise SystemExit(f"the time-zero REFLECT failed: {str(ans)[:300]}")
    assign = [str(x)[:160] for x in ans["assign"]][:a.bodies]
    book.rewrite(ans["notebook"], [], [], 0, assign)
    bind(a, out, brief, buttons, ans["notebook"], assign, {"weekly": [w0, w1]})


def bind(a, out, brief, buttons, text, assign, extra):
    cs = courses()
    named = {"notebook": names(text, cs), "assign": [names(x, cs) for x in assign]}
    dyn = torch.load(a.dyn, map_location="cpu", weights_only=False)
    hd = torch.load(a.reflex, map_location="cpu", weights_only=False)
    reflex = Head()
    reflex.load_state_dict(hd.get("state", hd))
    torch.manual_seed(0)
    head = two.Chunk()
    torch.manual_seed(1)
    twin = two.Chunk()
    files = {"dyn": a.dyn, "foot": f"{HEADS}/foot/foot_head.pt", "flow": f"{HEADS}/flow/flow_head.pt", "reflex": a.reflex}
    manifest = two.frozen(two.hint_buttons(buttons), a.model) | {"brief": two.digest(brief), "notebook": two.book_sha(out / "notebook"), "bodies": a.bodies} | {k: sha(v) for k, v in files.items()}
    torch.save({"dyn": dyn.get("dyn", dyn), "foot": torch.load(files["foot"], map_location="cpu"), "flow": torch.load(files["flow"], map_location="cpu"), "reflex": reflex.state_dict(),
                "head": head.state_dict(), "twin": twin.state_dict(), "w": 0.0, "learner": "two", "manifest": manifest, "t": 0}, out / "parent.pt")
    res = {"parent": str(out / "parent.pt"), "sha256": sha(out / "parent.pt"), "manifest": manifest, "words": len(text.split()), "assign": len(assign),
           "sections": [s for s in ("MAP", "CONTROLS", "OBJECTIVES", "WORKED", "FAILED", "OPEN QUESTIONS") if s in text], "names": named} | extra
    (out / "parent.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
