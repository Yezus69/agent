"""See a game being played. python -m yard.film <game> [--room folder] [--by teacher|chance|nobody] [--seeds 1,2,3] [--hard 0.3] [--seconds 60] [--out sheet.jpg] [--film film.mp4]
Writes a sheet of moments (one row per layout) and, if asked, a film. Prints what happened."""
import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from yard.stage import Gone, HOME, PAD, RUNS, Stage, turn

FONT = cv2.FONT_HERSHEY_SIMPLEX


def play(game, room, card, seed, hard, seconds, by, copies=24, hold=3, keep=1, log=None, watch=None):
    """-> pictures (every `keep` ticks, 640x480 rgb), what happened"""
    s = Stage([game], room, card, twin=by == "teacher" or watch is not None, log=log)
    r, pics, info = np.random.default_rng(seed), [], dict(seed=seed, hard=hard, gains=[], hurts=0.0, deaths=0, apart=None)
    try:
        t0 = time.time()
        o = s.new(seed, hard=hard, copies=copies if by == "teacher" else 0)
        info["built"] = round(time.time() - t0, 1)
        used = [PAD.index(b) for b in s.card.get("about", {}).get("buttons", {}) if b in PAD]
        pad, plan, k, t0, after = np.zeros(len(PAD), np.float32), o["plan"].copy(), 0, time.time(), 0
        for t in range(int(seconds * 10)):
            if t % keep == 0:
                pics.append(o["rgb"].copy())
            if watch:
                watch(s, o)
            if not o["same"] and info["apart"] is None:
                info["apart"], info["out of step"] = t, s.apart()
            if o["gain"]:
                info["gains"].append((t / 10, round(o["gain"], 3)))
            info["hurts"], info["deaths"] = info["hurts"] + o["hurt"], info["deaths"] + int(o["died"])
            if o["ended"]:
                after += 1
                if after > 15:
                    break
            if by == "teacher":
                if k == hold:
                    plan, k = o["plan"].copy(), 0
                pad = plan[k] if not o["ended"] else pad * 0
                k += 1
            elif by == "chance" and t % 5 == 0:
                pad = np.zeros(len(PAD), np.float32)
                pad[:4] = r.uniform(-1, 1, 4) * (1, 1, 0.5, 0.3)
                pad[used] = r.random(len(used)) < 0.2
            o = s.step(pad, copies=copies if by == "teacher" and k == hold else 0)
        info.update(end=["time ran out", "lost", "won"][o["ended"]], seconds=t / 10, progress=round(o["progress"], 3), took=round(time.time() - t0, 1), title=s.card.get("about", {}).get("title", ""))
    except Gone as e:
        info["end"] = f"broke: {e}"
    finally:
        s.close()
    return pics, info


def sheet(rows, n=8, wide=320):
    out = []
    for pics, info in rows:
        if not pics:
            continue
        pick = [pics[i] for i in np.linspace(0, len(pics) - 1, n).astype(int)]
        row = np.hstack([cv2.resize(p, (wide, wide * 3 // 4), interpolation=cv2.INTER_AREA) for p in pick])
        bar = np.zeros((20, row.shape[1], 3), np.uint8)
        cv2.putText(bar, f"layout {info['seed']}  hard {info['hard']}  {info.get('end')}  progress {info.get('progress')}  {info.get('seconds')} s  hurt {info['hurts']:.2f}  deaths {info['deaths']}", (6, 14), FONT, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        out += [bar, row]
    return np.vstack(out) if out else np.zeros((240, 320, 3), np.uint8)


def write(path, pics, rate=10):
    import imageio_ffmpeg

    h, w = pics[0].shape[:2]
    p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(rate), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", str(path)], stdin=subprocess.PIPE)
    for x in pics:
        p.stdin.write(np.ascontiguousarray(x).tobytes())
    p.stdin.close()
    p.wait()


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("game")
    a.add_argument("--room", default=str(HOME))
    a.add_argument("--by", default="teacher")
    a.add_argument("--seeds", default="1,2,3,4")
    a.add_argument("--hard", type=float, default=0.3)
    a.add_argument("--seconds", type=float, default=40)
    a.add_argument("--copies", type=int, default=24)
    a.add_argument("--out", default="sheet.jpg")
    a.add_argument("--film", default="")
    a.add_argument("--card", type=int, default=-1)
    q = a.parse_args()
    seeds = [int(x) for x in q.seeds.split(",")]
    log = str(Path(q.out).with_suffix(".log"))
    open(log, "w").close()
    with turn("film", 7), ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(lambda s: play(q.game, q.room, q.card if q.card >= 0 else s % 3, s, q.hard, q.seconds, q.by, q.copies, log=log), seeds))
    cv2.imwrite(q.out, sheet(rows)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    if q.film:
        write(q.film, [p for pics, _ in rows for p in pics])
    for _, info in rows:
        print(json.dumps(info))
    bad = [l for l in open(log, errors="replace") if "ERROR" in l]
    print(f"{len(bad)} errors in {log}", *sorted(set(bad))[:6])
