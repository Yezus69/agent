"""What people would call the things of the library: a language model looks at their pictures (lib/sheets) and writes three names for each.
Done once, before any play: python games/play/playroom/name_things.py  -> names.json {id: [short name, the same with its looks, another word]}"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from reflex.mind import ask

LIB, OUT, MANY = HERE.parents[1] / "lib", HERE / "names.json", 12
ROLE = "You name things for a child that learns what words mean. Answer with JSON only, no other text."
TASK = """The pictures show 3D models out of a library; under each stands its id (it may run over two lines) and its size. For each of these ids write three names a person would use who
sees the thing in a game from some distance:
1. "name": the short common name, one or two words, without colour ("star", "wooden box").
2. "looks": the same with the one or two looks that set it apart from others of its kind: colour first, then shape or material ("blue star", "tall red bottle").
3. "other": another common word or a plain description by what it is or does ("treasure box" for a chest, "thing to sit on" only if nothing better exists).
Lower case, no articles, at most four words each. If the picture shows nothing that a person could name (a flat tile, a part of a building, an empty picture), leave the id out.
The ids: {ids}
{{"some/id": {{"name": "...", "looks": "...", "other": "..."}}}}"""
NOT = set("""floor roof ceiling railing pipe pipes cornice foundation ground terrain road street sidewalk kerb crosswalk tile water river handle hook hair beard eyebrows sleeves shirt boots trousers outfit
armour armor hood gloves hatch gutter vent duct cable petals blood socket latch dash lid grip scope stock silencer prototype scaffolding support frame trim wall window path field parts game beam bars line stone
pieces decoration corner crossing grate end top""".split())


def main():
    kinds = {}
    for e in json.loads((LIB / "catalog.json").read_text()):
        k = e["kind"].removeprefix("still ")
        broad = max(e["size"][0], e["size"][2]) if e["what"] == "model" else 0
        if broad and e.get("tris", 0) <= 6000 and not NOT & set(k.split()) and not k.startswith("board game") and e["size"][1] >= 0.18 * broad:
            kinds.setdefault(e["kind"], []).append(e["id"])
    have = json.loads(OUT.read_text()) if OUT.exists() else {}
    jobs, part, width = [], [], 0
    for kind, ids in sorted(kinds.items()):
        ids = [i for i in ids[:MANY] if i not in have]
        sheet = LIB / "sheets" / f"{kind.replace(' ', '_')}.jpg"
        if not ids or not sheet.exists():
            continue
        if part and width + len(ids) > MANY:
            jobs, part, width = jobs + [part], [], 0
        part.append((sheet, ids))
        width += len(ids)
    jobs.append(part)
    print(len(kinds), "kinds,", sum(len(ids) for p in jobs for _, ids in p), "things to name in", len(jobs), "questions", flush=True)

    def one(part):
        pictures = []
        for sheet, ids in part:
            im = np.asarray(Image.open(sheet).convert("RGB"))
            pictures.append(im[:203 * (1 + (len(ids) - 1) // 8 if len(ids) >= 8 else 1) + 203])  # the first rows hold the first ids
        return ask(ROLE, [TASK.format(ids=", ".join(i for _, ids in part for i in ids)), *pictures], "claude-sonnet-5-6", "low")

    dollars = 0.0
    with ThreadPoolExecutor(14) as pool:
        for k, job in enumerate([pool.submit(one, p) for p in jobs if p]):
            try:
                rows, cost = job.result()
                dollars += cost
                have |= {i: list(dict.fromkeys(str(x[n]).lower().strip() for n in ("name", "looks", "other") if x.get(n))) for i, x in rows.items() if isinstance(x, dict) and x.get("name")}
            except Exception as e:
                print("no answer:", repr(e)[:200], flush=True)
            if k % 20 == 19:
                print(k + 1, "asked,", len(have), f"named, ${dollars:.2f}", flush=True)
                OUT.write_text(json.dumps(have))
    OUT.write_text(json.dumps(have, indent=0))
    print(len(have), f"things named, ${dollars:.2f}")


main()
