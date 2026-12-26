"""The exam: the frozen network plays the untouched game in real time, ten pads a second, from power-on. No language model.

python -m reflex.exam RUN [--game sm64] [--lives 8] [--minutes 4] [--black] [--alone] [--mute] [--film out.mp4]
Without --alone the player leans on two things that the coach has left behind: the list of places on the way (ladder.json) and the eye that names them
(sense.pt); together they tell it where to go next. With --alone there is nothing but its own weights: it tells itself. With --mute nobody tells it
anything. Stars are counted by the game's own memory, for the examiner alone."""
import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch

from reflex.games import game
from reflex.learn import LOOK, OVER, STEPS, SURE, Way
from reflex.net import Grown, Reflex
from reflex.sense import Judge

ROOT = Path(__file__).resolve().parents[1]
W, H = 160, 120


def film(path, w, h):
    return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "10", "-i", "-",
                             "-vf", "scale=iw*3:ih*3:flags=neighbor", "-pix_fmt", "yuv420p", "-crf", "23", str(path)], stdin=subprocess.PIPE)


@torch.no_grad()
def main(a):
    dev = f"cuda:{a.card}"
    torch.manual_seed(a.seed)
    home = ROOT / "runs/lab/reflex" / a.run
    s = torch.load(home / a.weights, map_location=dev, weights_only=True)
    lent = any(".lent." in k for k in s["net"])
    pad = game(a.game).pad
    net = (Grown(pad, lent=lent, finds="things" in s["net"], voice="voice.key.weight" in s["net"]) if "does" in s["net"] else Reflex(pad, s["wide"])).to(dev, memory_format=torch.channels_last).eval()
    net.load_state_dict(s["net"])
    if a.slow:
        net.load_state_dict(s["slow"], strict=False)
    told, ladder = not (a.alone or a.mute), []
    if told:
        judge, way = Judge(home, dev), Way(a.lives)
        judge.refresh()
        ladder = json.loads((home / "ladder.json").read_text())["stars"]
        way.load(ladder)
        way.begin(np.arange(a.lives), a.star)
        sure = np.array([[s["need"].get(y, 1.0) < SURE for y in keys] + [False] * (STEPS + 1 - len(keys)) for keys in way.keys])  # steps that nearly all of its last tries made
        then = {star: next((k for k, x in enumerate(ladder) if x.get("after", -1) == star and x["whole"]), None) for star in range(len(ladder))}  # the star after this one
    elif a.mute:
        net.names[0] = 0  # no word at all
    names = json.loads((home / "names.json").read_text())  # for the report
    n, T = a.lives, a.minutes * 600
    room = Path(tempfile.mkdtemp(prefix="reflex_exam_", dir="/dev/shm"))
    memory, last = torch.zeros(n, net.size, device=dev), torch.zeros(n, len(pad.sizes), dtype=torch.long, device=dev)
    before = torch.zeros(n, H, W, 3, dtype=torch.uint8, device=dev)

    def step(now, before, last, memory, first):
        parts = (judge.tokens(now)[:, 5:], judge.tokens(before)[:, 5:]) if lent else ()
        with torch.autocast("cuda", torch.bfloat16):
            seen = net.see(now, before, *parts)
            goal = torch.from_numpy(way.goal(np.arange(n))).to(dev) if told else net.say(seen, memory).argmax(-1) if a.alone else torch.zeros(n, dtype=torch.long, device=dev)
            logits, memory = net.step(seen, goal, last, memory)
        heat = np.where(sure[way.star, way.at], a.steady, a.heat).astype(np.float32) if told else np.full(n, a.steady, np.float32)  # where it is sure its hands are steady, elsewhere it tries about
        return pad.draw(logits / torch.from_numpy(heat).to(dev)[:, None]), memory.float(), goal

    for _ in range(3):  # wake the card before the clock runs
        step(before, before, last, memory, True), told and judge.look(before)
    save = ladder[a.star].get("save") if told else None  # what the game itself wrote when the star before was taken; none for the whole way from the first power-on
    games = [game(a.game).live(room / f"g{i}", a.seed * 1000 + i, a.card, home / save if save else None) for i in range(n)]
    pipes = [film(f"{a.film}_{i}.mp4", W, H) for i in range(min(n, 12))] if a.film else []
    rng = np.random.default_rng(a.seed)
    wait = rng.integers(0, 20, n)  # each life begins after another short pause
    for g in games:
        g.start()
    for g in games:
        g.ready()
    rows, late, spent, frame = [[] for _ in range(n)], 0, [], [0] * n
    levels, stars, reached = [[] for _ in range(n)], [-1 if save else 0] * n, [[] for _ in range(n)]
    start = time.perf_counter()
    for t in range(T):
        due = start + t * 0.1
        pause = due - time.perf_counter()
        if pause > 0:
            time.sleep(pause)
        late += pause < -0.02
        got = [g.newest() for g in games]
        tick = time.perf_counter()
        rgb = np.stack([x[0] for x in got])
        shown = np.zeros_like(rgb) if a.black else rgb
        now = torch.from_numpy(shown).to(dev)
        if t == 0:
            before = now
        if told and t % LOOK == 0:
            name = judge.look(now, torch.from_numpy(way.expect(np.arange(n))).to(dev))[0].cpu().numpy()
            gain, _ = way.judge(np.arange(n), name)
            for i in np.flatnonzero(gain):
                reached[i].append((round(t / 10, 1), names[way.steps[way.star[i], way.at[i] - 1]]))
            for i in np.flatnonzero(way.top >= way.many[way.star]):  # this star is taken and saved: on to the next one, over the second way that leads to it
                if (new := then[way.star[i] % OVER]) is not None:
                    way.begin(i, OVER + new)
        act, memory, goal = step(now, before, last, memory, t == 0)
        press = act.cpu().numpy()
        if a.alone:  # what it told itself
            for i, y in enumerate(goal.tolist()):
                if not reached[i] or reached[i][-1][1] != names[y]:
                    reached[i].append((round(t / 10, 1), names[y]))
        press[t < wait] = 0
        last, before = torch.from_numpy(press).to(dev), now
        for i, g in enumerate(games):
            g.act(press[i])
            _, count, level = got[i]
            if not levels[i] or levels[i][-1][1] != level:
                levels[i].append((round(t / 10, 1), level))
            if count > stars[i]:
                rows[i] += [round(t / 10, 1)] * (stars[i] >= 0)
                stars[i] = count
            if i < len(pipes):
                pipes[i].stdin.write(rgb[i].tobytes())
        spent.append(time.perf_counter() - tick)
    for g in games:
        g.close()
    for p in pipes:
        p.stdin.close(), p.wait()
    out = dict(run=a.run, weights=a.weights, black=a.black, alone=a.alone, mute=a.mute, slow=a.slow, heat=a.heat, steady=a.steady, lives=n, minutes=a.minutes, seed=a.seed, played=s["played"] * s.get("cards", 1), stars=stars, star_times=rows, reached=reached, levels=levels,
               milliseconds=round(float(np.median(spent)) * 1e3, 1), late_pads=int(late), pads=T)
    with open(home / "exams.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("reached", "levels")}))
    for i in range(n):
        print(i, "stars", stars[i], "|", " ".join(f"{b}@{x:.0f}s" for x, b in reached[i]), "| levels", " ".join(f"{b}@{x:.0f}s" for x, b in levels[i]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--game", default="sm64")
    p.add_argument("--weights", default="last.pt")
    p.add_argument("--film", default="")
    p.add_argument("--black", action="store_true")
    p.add_argument("--alone", action="store_true", help="no list of places and no eye that names them: it tells itself where to go next")
    p.add_argument("--mute", action="store_true", help="nobody tells it anything, not even itself")
    p.add_argument("--slow", action="store_true", help="the mean of its last minutes sits the exam")
    for k, v in dict(lives=8, minutes=4, card=0, seed=1, star=0).items():
        p.add_argument(f"--{k}", type=int, default=v)
    p.add_argument("--heat", type=float, default=1.0)
    p.add_argument("--steady", type=float, default=1.0, help="heat at the steps it is sure of")
    main(p.parse_args())
