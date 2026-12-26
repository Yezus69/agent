"""An exam film with what he told himself (or was told) written under the picture.

python -m reflex.subtitle RUN/EXAM ROW LIFE FILM.mp4 OUT.mp4 [SPEED]      ROW: which line of its exams.jsonl (from 0)"""
import json
import subprocess
import sys

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from reflex.look import HOME


def main(exam, row, life, film, out, speed=1):
    r, life = [json.loads(x) for x in (HOME / exam / "exams.jsonl").read_text().splitlines()][int(row)], int(life)
    said, stars, exe, w, h = r["reached"][life], r["star_times"][life], imageio_ffmpeg.get_ffmpeg_exe(), 480, 360
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
    source = subprocess.Popen([exe, "-loglevel", "error", "-i", str(film), "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    target = subprocess.Popen([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h + 56}", "-r", str(10 * float(speed)), "-i", "-", "-pix_fmt", "yuv420p", "-crf", "24", str(out)], stdin=subprocess.PIPE)
    who = "tells itself" if r.get("alone") else "is told nothing" if r.get("mute") else "has come to"
    t = 0
    while len(raw := source.stdout.read(w * h * 3)) == w * h * 3:
        now = t / 10
        im = Image.new("RGB", (w, h + 56), (16, 16, 20))
        im.paste(Image.frombytes("RGB", (w, h), raw))
        pen, place = ImageDraw.Draw(im), next((n for at, n in reversed(said) if at <= now), "")
        pen.text((8, h + 6), f"{who}: {place.replace('_', ' ')}", font=font, fill=(255, 220, 90))
        pen.text((8, h + 30), f"{now // 60:.0f}:{now % 60:04.1f}   stars taken: {sum(x <= now for x in stars)}", font=font, fill=(230, 230, 230))
        target.stdin.write(np.asarray(im).tobytes())
        t += 1
    target.stdin.close(), target.wait(), source.wait()
    print(out, f"{t / 10:.0f} s")


if __name__ == "__main__":
    main(*sys.argv[1:])
