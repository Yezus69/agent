"""A film of one player learning one foe: every try drawn again on the graphics card, with what it wrote into its notebook in between.

python -m reflex.duel_film RUN OUT.mp4 --foe N     (the tries are taken from RUN/lives.jsonl, written by reflex.ring --keep)"""
import argparse
import json
import subprocess
import textwrap

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from reflex.again import H, W, replays
from reflex.yards import ROOT

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def main(a):
    rows = [json.loads(line) for line in open(ROOT / "runs/lab/reflex" / a.run / "lives.jsonl")]
    rows = [r for r in rows if r["way"] == a.way and r["foe"] == a.foe]
    last = {}
    for r in rows:
        last[r["attempt"]] = r
    tries = [last[k] for k in sorted(last)]
    lives = [dict(seed=r["seed"], hard=r["hard"], late=r["late"], pads=r["pads"], moments=range(len(r["pads"]) + 1)) for r in tries]
    drawn = replays("duel", lives, card=a.card, at_once=len(lives))
    w, h, side = 960, 720, 480
    big, small = ImageFont.truetype(FONT, 26), ImageFont.truetype(FONT, 19)
    pipe = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w + side}x{h}", "-r", "10", "-i", "-",
                             "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    written = []
    for r, (pictures, _) in zip(tries, drawn):
        page = Image.new("RGB", (side, h), (18, 20, 28))
        pen = ImageDraw.Draw(page)
        pen.text((18, 16), f"try {r['attempt'] + 1}", font=big, fill=(255, 220, 120))
        y = 60
        for text, color in written or [("nothing in the notebook yet: it has never seen this foe", (170, 175, 190))]:
            for line in textwrap.wrap(text, 42):
                pen.text((18, y), line, font=small, fill=color)
                y += 25
            y += 8
        frame = None
        for p in pictures:
            frame = np.concatenate([np.asarray(Image.fromarray(p).resize((w, h), Image.BILINEAR)), np.asarray(page)], 1)
            pipe.stdin.write(frame.tobytes())
        end = Image.fromarray(frame)
        ImageDraw.Draw(end).text((30, 30), "won" if r["won"] else f"lost, {r['took'] * 100:.0f}% of its life taken", font=ImageFont.truetype(FONT, 44), fill=(120, 255, 140) if r["won"] else (255, 110, 100))
        for _ in range(20):
            pipe.stdin.write(np.asarray(end).tobytes())
        written = [(f"rule: {x}", (150, 220, 255)) for x in r.get("rules", [])] + [(f"at {s / 10:.1f} s: {t}", (225, 225, 230)) for s, t in r.get("notes", [])]
        if r.get("own"):
            written.append((f"its own notes: {r['own'][0]} times hurt, {r['own'][1]} hits that counted, {r['own'][2]} that bounced off", (160, 200, 160)))
    pipe.stdin.close()
    pipe.wait()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("--foe", type=int, required=True)
    p.add_argument("--way", default="mind")
    p.add_argument("--card", type=int, default=0)
    main(p.parse_args())
