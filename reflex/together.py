"""The slow mind and the fast body in one life, by the clock. A language model watches and calls out the next errand whenever it has thought of one; the body
carries it out ten times a second and never waits. The mind says what, never how: no button, no direction, no moment.

python -m reflex.together GAME --body RUN [--lives 4] [--minutes 5] [--model claude-sonnet-5-6 | none] [--film NAME]
--model none: nobody calls out anything, the body is on its own. Shares of the game are counted by the game itself, for the examiner alone."""
import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from reflex.games import game
from reflex.mind import ENV, ROOM, jpeg
from reflex.net import Grown
from reflex.words import Words

ROOT = Path(__file__).resolve().parents[1]
SIZE = 480, 360  # what the mind sees; the body sees a third of it
SYSTEM = """You are the mind of a player in a video game that neither of you has ever seen. Your body is a separate, fast network: ten times a second it looks and presses the buttons.
It learned in other games to carry out errands. You see through its eyes; every message brings the newest pictures and what it has been doing. Your answer reaches it seconds later, and
until then it goes on with the errand it has. So say what is to be done next, never how: no buttons, no left or right, no timing.
An errand is "verb: thing".
- verb: go, look at, take, use, strike, open, put, pour, talk to, climb, jump on, push, wash, light, eat, drink
- thing: what a child would call it, one to three plain words, one thing, preferably one that you see in the newest picture.
- It should be done within ten seconds or so. Is the thing far away or in another room, first send the body to what leads there: go: doorway.
- What it needs is not in any picture: let it search, look at: something at the edge of the picture, or go: to where one would expect it.
- An errand that has brought nothing after two answers will not work: try another thing or another way.
- Read what stands written in the pictures: notes, hints at the bottom, what people say. That tells you what the game wants.
Answer with JSON only: {"see": "in a few words, where you are and what has changed", "plan": "in a few words, the next two or three things to do", "errand": "verb: thing"}"""


class Mind:
    """One language model that watches one life. It answers when it can; nobody waits for it."""

    def __init__(self, model, mean, effort="low"):
        """mean: turns an errand into what the body understands; that takes a moment too, so it happens here and not between two pictures"""
        self.mean = mean
        self.p = subprocess.Popen(["claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose", "--safe-mode", "--tools", "", "--strict-mcp-config",
                                   "--no-session-persistence", "--model", model, "--effort", effort, "--system-prompt", SYSTEM], cwd=ROOM, env=ENV, text=True, bufsize=1,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.busy, self.asked, self.said, self.dollars, self.took = False, 0.0, None, 0.0, []
        threading.Thread(target=self._listen, daemon=True).start()

    def ask(self, parts):
        content = [{"type": "text", "text": x} if isinstance(x, str) else {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": jpeg(x)}} for x in parts]
        self.busy, self.asked = True, time.time()
        self.p.stdin.write(json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n")
        self.p.stdin.flush()

    def _listen(self):
        for line in self.p.stdout:
            if not line.startswith("{") or (x := json.loads(line)).get("type") != "result":
                continue
            self.dollars = float(x.get("total_cost_usd") or self.dollars)
            self.took.append(time.time() - self.asked)
            text = x.get("result") or ""
            try:
                said = json.loads(text[text.index("{"):text.rindex("}") + 1])
                errand = said["errand"].lower()[:60]
                self.said = (errand, self.mean(errand), str(said.get("see", ""))) if ": " in errand else None
            except (ValueError, KeyError, AttributeError):
                self.said = None
            self.busy = False

    def hear(self):
        said, self.said = self.said, None
        return said

    def close(self):
        self.p.kill()


@torch.no_grad()
def main(a):
    g, dev, n = game(a.game), f"cuda:{a.card}", a.lives
    torch.manual_seed(a.seed)
    words, pad, (W, H) = Words("cpu"), g.pad, SIZE
    net = Grown(pad, words.say([pad.meant.get(b, "") for b in range(14)]), finds=True).to(dev, memory_format=torch.channels_last).eval()
    if a.body != "zero":
        net.body.load_state_dict(torch.load(ROOT / "runs/lab/reflex" / a.body / "last.pt", map_location="cpu", weights_only=True)["net"], strict=False)

    lock = threading.Lock()

    def mean(errand):
        with lock:
            return words.say([errand, errand.partition(": ")[2]]).pin_memory()

    def tell(i, both):
        net.names[i], net.things[i] = both[0].to(dev, non_blocking=True), both[1].to(dev, non_blocking=True)

    errands = [[(0.0, "win the game")] for _ in range(n)]
    for i in range(n):
        tell(i, mean("win the game"))
    minds = [Mind(a.model, mean) for _ in range(n)] if a.model != "none" else []
    room = Path("/dev/shm")
    games = [g.live(room, a.seed * 100 + i, a.card, size=SIZE) for i in range(n)]
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    films = [subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H + 60}", "-r", "10", "-i", "-", "-pix_fmt", "yuv420p", "-crf", "26",
                               str(ROOT / "runs/lab/reflex/films" / f"{a.film}_{i}.mp4")], stdin=subprocess.PIPE) for i in range(n)] if a.film else []
    memory, last, goal = torch.zeros(n, net.size, device=dev), torch.zeros(n, len(pad.sizes), dtype=torch.long, device=dev), torch.arange(n, device=dev)
    before, press, past, done, late, thoughts = None, np.zeros((n, len(pad.sizes)), int), [[] for _ in range(n)], [[] for _ in range(n)], 0, [""] * n
    for x in games:
        x.start()
    for x in games:
        x.ready()
    start = time.perf_counter()
    for t in range(a.minutes * 600):
        pause = start + t * 0.1 - time.perf_counter()
        late += pause < -0.02
        time.sleep(max(pause, 0))
        got = [x.newest() for x in games]
        rgb = np.stack([x[0] for x in got])
        now = F.interpolate(torch.from_numpy(rgb).to(dev).permute(0, 3, 1, 2).float(), size=(120, 160), mode="area").permute(0, 2, 3, 1).round().byte()
        for i, (_, won, _) in enumerate(got):
            share = games[i].share()
            if not done[i] or share > done[i][-1][1]:
                done[i].append((t / 10, round(share, 3)))
            past[i] = (past[i] + [rgb[i]])[-31:]
        for i, mind in enumerate(minds):
            if said := mind.hear():
                errand, both, thoughts[i] = said
                if errand != errands[i][-1][1]:
                    errands[i].append((t / 10, errand))
                    tell(i, both)
            if not mind.busy:
                did = "; ".join(f"{e} (since {t / 10 - s:.0f} s)" if (s, e) == errands[i][-1] else e for s, e in errands[i][-6:])
                mind.ask(([g.booklet, "The game begins."] if not mind.took else []) + [f"Errands so far: {did}. Pictures of 3 s ago, 1.5 s ago and now:", past[i][0], past[i][len(past[i]) // 2], past[i][-1]])
        with torch.autocast("cuda", torch.bfloat16):
            logits, memory = net.step(net.see(now, now if before is None else before), goal, last, memory)
        memory, before, last = memory.float(), now, pad.draw(logits.float())
        press = last.cpu().numpy()
        for i, x in enumerate(games):
            x.act(press[i])
        for i, f in enumerate(films):
            im = Image.new("RGB", (W, H + 60), (16, 16, 20))
            im.paste(Image.fromarray(rgb[i]))
            pen = ImageDraw.Draw(im)
            pen.text((8, H + 4), f"mind: {errands[i][-1][1]}", font=font, fill=(255, 220, 90))
            pen.text((8, H + 22), thoughts[i][:58], font=font, fill=(150, 170, 200))
            pen.text((8, H + 40), f"{t // 600}:{t % 600 / 10:04.1f}   {100 * done[i][-1][1]:.0f}% of the game", font=font, fill=(230, 230, 230))
            f.stdin.write(np.asarray(im).tobytes())
    for x in [*games, *minds]:
        x.close()
    for f in films:
        f.stdin.close(), f.wait()
    took = [s for m in minds for s in m.took]
    row = dict(game=a.game, body=a.body, model=a.model, lives=n, minutes=a.minutes, seed=a.seed, share=[d[-1][1] for d in done], when=done, errands=errands, late=int(late), beats=a.minutes * 600,
               answers=len(took), seconds=round(float(np.median(took)), 1) if took else None, dollars=round(sum(m.dollars for m in minds), 2))
    with open(ROOT / "runs/lab/reflex/together.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: v for k, v in row.items() if k not in ("when", "errands")}))
    for i in range(n):
        print(i, f"{100 * done[i][-1][1]:.1f}% |", " ".join(f"{e}@{s:.0f}s" for s, e in errands[i][:40]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("game")
    p.add_argument("--body", default="e1_67M")
    p.add_argument("--model", default="claude-sonnet-5-6")
    p.add_argument("--film", default="")
    for k, v in dict(lives=4, minutes=5, card=1, seed=1).items():
        p.add_argument(f"--{k}", type=int, default=v)
    main(p.parse_args())
