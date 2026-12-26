"""Many copies of our own games: a pad for each goes in; a picture, the truth and what is wanted now come out. They play in lock step, group
by group (go, wait), or each for itself, as fast as there are processors (send, look).

Every life is a copy of a sleeping process: of a game before a life begins, or of a moment in the middle of one. So a
life can begin just before the place where an earlier one went wrong. Real games offer nothing of the kind, and nothing
here is ever used on them (fleet.py). The truth serves the critic and the lessons, never the player."""
import ctypes
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

import numpy as np

from reflex.fleet import GROUPS, HEAD, SLOTS, TICKET

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "runs/lab/worlds/20261223/engine/yardgodot_soft"
GAMES = ROOT / "games"
BUTTONS = ["a", "b", "x", "y", "l", "r", "zl", "zr", "start", "select", "up", "down", "left", "right"]
SEALED = ["drowned_keys", "errand_town", "red_ridge", "sunken_crypts", "grand_workshop"]  # never practised: the last examination
SLOT = np.dtype([("ready", "u4"), ("turn", "u4"), ("from", "u4"), ("group", "u4"), ("seed", "u4"), ("life", "u4"), ("stick", "i4", 2),
                 ("buttons", "u4"), ("keep", "u4"), ("late", "u4"), ("blind", "u4"), ("look", "i4", 2), ("hard", "u4"), ("pid", "u4"), ("steps", "u4"),
                 ("idle", "u4"), ("relive", "u4"), ("stars", "i4"), ("level", "i4"), ("born", "u4"), ("spare1", "u4", 42)])
PAD = np.dtype([("stick", "i1", 2), ("look", "i1", 2), ("buttons", "u2"), ("spare", "u2")])
PAGE = np.dtype([("wishes", "u4"), ("wish", "S252"), ("truth", "f4", 96), ("spare", "u1", 384)])
NAMES = np.dtype([("changes", "u4"), ("bytes", "u4"), ("score", "f4", 5), ("spare", "u4", 9),
                  ("seen", [("name", "u2"), ("dots", "u2"), ("cells", "u4", 10), ("spare", "u4")], 8), ("list", "S3648")])
SLEEPER = np.dtype([("asked", "u4"), ("done", "u4"), ("state", "u4"), ("pid", "u4"), ("spare", "u4", 12), ("ring", "u4", 32)])
# places in `truth`, as in games/yard/fleet.gd
STEP, ENDED, PROGRESS, HEALTH, GAIN, TREAT, HURT, DIED, DONE, LEFT, WANT, LOOKING, PRESS = range(13)
STRUCK = 95  # what the foes have lost


def driver():
    """fleet.c and yard/driver.c, compiled when they are newer than what is there."""
    here = Path(__file__).parent
    sources, made = [here / "fleet.c", here / "yard/driver.c"], ROOT / "runs/lab/reflex/yards.so"
    if not made.exists() or made.stat().st_mtime < max(f.stat().st_mtime for f in [*sources, here / "yard/yard_shm.h"]):
        new = made.with_name(f"yards.{os.getpid()}")
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", new, *sources], check=True)
        new.replace(made)
    return ctypes.CDLL(str(made))


def plain(what):
    """What a thing is called, without the numbers of things and places: those would be new words for ever that mean nothing"""
    what = re.sub(r"^take \(-?\d.*\)$", "take the chest", what)  # last_one knows its chests by their places only
    what = re.sub(r"\([^()]*\d[^()]*\)|\?\d[\d/]*$", " ", what)
    what = re.sub(r"(?<![^\W\d_])[^\W\d_]{0,2}-?\d+([.,]\d+)*(?![^\W\d_])|#?-?\d+", " ", what)
    return re.sub(r"[_\s]+", " ", what).strip(" /:,-")


class Yards:
    def __init__(self, games, n, name, size=(160, 120), groups=2, moments=0, wide=96, boot=None, play=None, warm=1, exe=EXE, logs=None, draws=False, fps=10, role="fleet", more=(),
                 longest=0, names=False):
        """games: their names, and behind a colon what else such a game is told ("playroom:stock=3"); n: how many play at a time; moments: how many sleeping
        moments there is room for; wide: how many may run at once; boot, play: the processors for starting and for playing; draws: with pictures; fps: how often
        a second whatever does not matter to the play is brought up to date; role: the script of games/yard that plays, more: what else it is told; longest: so
        many pads a game may be given beforehand; names: they tell what things are called and where in the picture they are seen."""
        self.games, self.n = list(games), n
        w, h = size
        self.path, line = Path(f"/dev/shm/yards_{name}"), SLOTS + n * SLOT.itemsize
        frames = line + 2 * n * TICKET.itemsize + 4095 & ~4095
        pages = frames + n * w * h * 3 + 4095 & ~4095
        script = pages + n * PAGE.itemsize + (len(self.games) + moments) * SLEEPER.itemsize
        said = script + n * longest * PAD.itemsize + 4095 & ~4095
        self.path.unlink(missing_ok=True)
        with open(self.path, "wb") as f:
            f.truncate(said + names * n * NAMES.itemsize)
        self.map = np.memmap(self.path, np.uint8, "r+")
        self.head = self.map[:HEAD.itemsize].view(HEAD)[0]
        self.slot = self.map[SLOTS:line].view(SLOT)
        self.rgb = self.map[frames:frames + n * w * h * 3].reshape(n, h, w, 3)
        self.page = self.map[pages:pages + n * PAGE.itemsize].view(PAGE)
        self.sleeper = self.map[pages + n * PAGE.itemsize:script].view(SLEEPER)
        self.script = self.map[script:script + n * longest * PAD.itemsize].view(PAD).reshape(n, longest)
        self.names = self.map[said:].view(NAMES)
        self.head["pad1"][0] = said // 4096 if names else 0
        self.truth = self.page["truth"]
        wide = min(wide, n)
        for k, v in dict(n=n, width=w, height=h, frames=frames, line=line, place=wide, script=script, longest=longest).items():
            self.head[k] = v
        self.map[line:line + 2 * n * TICKET.itemsize].view(TICKET)["state"][:wide] = 1
        cuts = np.linspace(0, n, groups + 1).astype(int)
        self.groups = [slice(a, b) for a, b in zip(cuts[:-1], cuts[1:])]
        for g, m in enumerate(self.groups):
            self.slot["group"][m] = g
        self.lib, self.base, self.ticket = driver(), self.map.ctypes.data, 0
        self.waiting, self.went = [], [np.zeros(0, int)] * groups
        self.next, self.out = np.zeros(n, bool), np.zeros(n, bool)  # who has a pad and waits for a place in the line; who is in the line or plays
        self.steps, self.since, self.wide = np.zeros(n, np.uint32), np.zeros(n), wide  # what the counter of each stood at when it went, and when that was
        self.logs = Path(logs or f"/tmp/yards_{name}")
        self.logs.mkdir(parents=True, exist_ok=True)
        env = os.environ | {"GLIBC_TUNABLES": "glibc.malloc.hugetlb=0", "YARD_STORE": f"/dev/shm/yard_store"}
        for key, cpus in (("YARD_BOOT_CPUS", boot), ("YARD_PLAY_CPUS", play)):
            if cpus:
                env[key] = ",".join(map(str, cpus))
        self.roots = []
        for k, game in enumerate(self.games):
            (name, *own), out = game.split(":"), open(self.logs / f"{game}.log", "wb")
            screen = ["--display-driver", "soft", "--rendering-driver", "dummy"] if draws else ["--headless"]
            command = [str(exe), *screen, "--path", str(GAMES), "--fixed-fps", str(fps), "--audio-driver", "Dummy", "--disable-render-loop", "--", f"--role={role}",
                       f"--fleet={self.path}", f"--place={k}", f"--games={name}", f"--card={self.logs / game}.json", *(more or [f"--warm={warm}", "--feel"]), *(f"--{x}" for x in own)]
            self.roots.append(subprocess.Popen(command, stdout=out, stderr=out, env=env, start_new_session=True))

    def card(self, k):
        """What the booklet of game k says: title, manual, buttons, steer."""
        return json.loads((self.logs / f"{self.games[k]}.json").read_text())

    def wish(self, i):
        """What is wanted in game i now: verb, what, button; what somebody who knows would call out now, and what about it as a whole; what the thing is called."""
        wish = self.page["wish"][i].split(b"\0")[0].decode(errors="replace").split("|")
        return [wish[0], plain(wish[1]).removeprefix(wish[0] + " "), *wish[2:]]

    def called(self, i):
        """What the things of game i are called: number k of `names` stands for the one at place k - 1"""
        s = self.names[i]
        return s["list"][:s["bytes"]].decode(errors="replace").split("\n")[:-1]

    def start(self, i, sleeper, seed=0, hard=0.5):
        """A new life in slot i: of game `sleeper`, or from a sleeping moment (its number, counted on after the games)."""
        s = self.slot[i]
        s["ready"], s["seed"], s["hard"], s["keep"], self.since[i] = 0, seed, int(hard * 1000), 0, time.monotonic()
        self.waiting.append((i, sleeper))
        self._hand_out()

    def _hand_out(self):
        left = []
        for i, k in self.waiting:
            z = self.sleeper[k]
            if z["state"] == 1 and int(z["asked"]) - int(z["done"]) < 30:
                self.slot["from"][i] = k + 1
                self.lib.yard_start(ctypes.c_void_p(self.slot[i:].ctypes.data), ctypes.c_void_p(self.sleeper[k:].ctypes.data), int(i))
            else:
                left.append((i, k))
        self.waiting = left

    def keep(self, i, k):
        """With its next pad game i leaves a sleeping copy of this moment as sleeper k."""
        self.forget(k)
        self.slot["keep"][i] = k + 1

    def forget(self, k):
        z = self.sleeper[k]
        if z["state"] == 1 and z["pid"] > 0:
            try:
                os.kill(int(z["pid"]), signal.SIGKILL)
            except ProcessLookupError:
                pass
        z["state"] = z["asked"] = z["done"] = z["pid"] = 0

    def go(self, g, stick, look, buttons, late=0, blind=0, who=True):
        """Hand every ready game of group g (or those of `who`) its pad: stick and look in -127..127, buttons as bits. Returns who plays."""
        self._hand_out()
        m, s = self.groups[g], self.slot
        on = (s["ready"][m] == 1) & who
        s["stick"][m], s["look"][m], s["buttons"][m], s["late"][m], s["blind"][m] = stick, look, buttons, late, blind
        games = (m.start + np.flatnonzero(on)).astype(np.uint32)
        self.went[g] = (games, s["steps"][games].copy())
        self.ticket = self.lib.fleet_go(ctypes.c_void_p(self.base), g, None, 0, games.ctypes, len(games), self.ticket)
        return on

    def wait(self, g, limit=5, last=30):
        """Until every game of the group that plays has its picture. Returns the slots whose game broke down or hung."""
        lost, spent = [], 0
        while not self.lib.fleet_wait(ctypes.c_void_p(self.base), g, limit):
            spent += limit
            games, steps = self.went[g]
            for i in games[self.slot["steps"][games] == steps]:
                if i in lost:
                    continue
                pid = int(self.slot["pid"][i])
                if os.path.exists(f"/proc/{pid}"):
                    if spent < last:
                        continue
                    os.kill(pid, signal.SIGKILL)
                lost.append(i)
                self.slot["ready"][i] = 0
                self.lib.yard_lost(ctypes.c_void_p(self.base), g)
            if spent > 4 * last:
                raise TimeoutError(lost)
        return lost

    def send(self, rank, spare=48):
        """Whoever has a pad (next) gets into the line, the lowest rank first. Only `spare` wait there for a place, so that one who is behind overtakes the others."""
        who = np.flatnonzero(self.next)
        who = who[np.argsort(rank[who], kind="stable")][:max(0, self.wide + spare - int(self.out.sum()))].astype(np.uint32)
        self.next[who], self.out[who], self.steps[who], self.since[who] = False, True, self.slot["steps"][who], time.monotonic()
        self.ticket = self.lib.yard_play(ctypes.c_void_p(self.base), who.ctypes, len(who), self.ticket)

    def look(self, least, limit=0.002):
        """Who has played since the last look; waits for `least` of them, but not longer than the limit (seconds)."""
        self._hand_out()
        base, least = ctypes.c_void_p(self.base), min(least, int(self.out.sum()))
        self.lib.yard_wait(base, 0, least, int(limit * 1e6))
        done = np.flatnonzero(self.out & (self.slot["steps"] != self.steps))
        self.lib.yard_wait(base, 0, len(done) - least, 0)
        self.out[done] = False
        return done

    def lost(self, last=30):
        """The slots whose game broke down or hangs; to be asked now and then by whoever does not wait for groups."""
        lost, base = [], ctypes.c_void_p(self.base)
        for i in np.flatnonzero(self.out & (time.monotonic() - self.since > 5) & (self.slot["steps"] == self.steps)):
            pid = int(self.slot["pid"][i])
            if os.path.exists(f"/proc/{pid}"):
                if time.monotonic() - self.since[i] < last:
                    continue
                os.kill(pid, signal.SIGKILL)
            self.slot["ready"][i], self.out[i] = 0, False
            self.lib.yard_lost(base, 0)
            self.lib.yard_wait(base, 0, 1, 0)
            lost.append(i)
        return lost

    def close(self):
        for p in self.roots:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
        self.path.unlink(missing_ok=True)
