import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from senses import frame

S, L = 2, 16


def rows(p):
    p = Path(p)
    return [json.loads(x) for x in open(p) if x.strip()] if p.exists() else []


def ring(d, xy, r, col, w=3):
    x, y = S * xy[0], S * xy[1]
    d.ellipse([x - r, y - r, x + r, y + r], outline=col, width=w)


def tile(run, i, t, cache, marks, text):
    im, shown = frame(run, i, t, cache)
    out = Image.new("RGB", (320 * S, 240 * S + 2 * L))
    d = ImageDraw.Draw(out)
    if im is not None:
        out.paste(im.resize((320 * S, 240 * S)), (0, L))
    for xy, r, col, label in marks:
        if xy is None:
            continue
        ring(d, (xy[0], xy[1] + L / S), r, col)
        if label:
            d.text((S * xy[0] + r + 2, S * xy[1] + L - 6), label[:28], fill=col)
    d.text((4, 2), text[:90], fill=(255, 255, 0))
    d.text((4, 240 * S + L + 2), f"b{i} tick {shown if shown is not None else 'none'} (wanted {t})", fill=(255, 255, 255))
    return out


def sheet(tiles, path, cols=2):
    if not tiles:
        return
    w, h = tiles[0].size
    img = Image.new("RGB", (cols * w, -(-len(tiles) // cols) * h))
    for k, t in enumerate(tiles):
        img.paste(t, ((k % cols) * w, (k // cols) * h))
    img.save(path, quality=85)


def main():
    p = argparse.ArgumentParser(description="D026 contact sheets from the filmed bodies: Terra's named things on its ask frame (red, the step's target thick), and on a later frame the pointer's estimate (yellow) and the smoothed steer target (cyan)")
    p.add_argument("run")
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=12)
    p.add_argument("--filmed", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--until", type=int)
    a = p.parse_args()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    b = run / "body"
    ans = {r["did"]: r for r in rows(b / "things.jsonl") if r.get("kind") == "answer" and (a.until is None or r["t"] < a.until)}
    st = [r for r in rows(b / "steer.jsonl") if r["body"] < a.filmed and r.get("did") in ans and (a.until is None or r["t"] < a.until)]
    rng, cache = np.random.default_rng(a.seed), {}
    on = [r for r in st if r["on"]]
    pool = on if len(on) >= a.k else st
    pick = sorted((pool[j] for j in rng.permutation(len(pool))[:a.k]), key=lambda r: (r["body"], r["t"]))
    tiles = []
    for r in pick:
        th = ans[r["did"]]
        tiles.append(tile(str(run), r["body"], th["t"], cache, [((o["x"], o["y"]), 14 if o["name"] == r["target"] else 9, (255, 40, 40), o["name"]) for o in th["things"]],
                          f"ASK t{th['t']} answer {r['did']}: Terra's things; target '{r['target']}'"))
        tiles.append(tile(str(run), r["body"], r["t"], cache, [(r["est"], 10, (255, 255, 0), "estimate"), (r["goal"], 16, (0, 255, 255), "steer target" if r["on"] else "")],
                          f"+{(r['t'] - th['t']) / 10:.1f} s: '{r['target']}' conf {r['conf']:.2f} {'STEERING' if r['on'] else 'not steering'}"))
    sheet(tiles, out / "steer_sheet.jpg")
    filmed = [r for r in ans.values() if r["body"] < a.filmed]
    two = [filmed[j] for j in sorted(rng.permutation(len(filmed))[:a.k])]
    sheet([tile(str(run), r["body"], r["t"], cache, [((o["x"], o["y"]), 10, (255, 40, 40), o["name"]) for o in r["things"]], f"answer {r['did']} t{r['t']}: {len(r['things'])} things")
           for r in two], out / "things_sheet.jpg", cols=4)
    print(json.dumps({"steer_rows_filmed": len(st), "steering_rows_filmed": len(on), "steer_pairs_on_sheet": len(pick), "answers_filmed": len(filmed), "answers_on_sheet": len(two)}))


if __name__ == "__main__":
    main()
