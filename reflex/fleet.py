"""Many copies of Super Mario 64 in lock step: a pad for each goes in, a picture of each comes out.

The training binary offers what the exam binary offers and nothing more: a pad held for a few frames, then the
picture. No restore, no placement. A new life boots from power-on, with a blank save file or with one the game itself
wrote. The fields in TELEMETRY exist for evaluation; no learner, reward or judge ever sees them."""
import ctypes
import math
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "extern/sm64-port/build_fast/us_pc/sm64.us"
SLOTS, GROUPS, BOOT = 4096, 8, 64
PADS = {"A": 0x8000, "B": 0x4000, "Z": 0x2000, "START": 0x1000, "C_UP": 8, "C_DOWN": 4, "C_LEFT": 2, "C_RIGHT": 1, "R": 0x10}
TICKET = np.dtype([("state", "u4"), ("game", "u4")])
HEAD = np.dtype([("n", "u4"), ("width", "u4"), ("height", "u4"), ("boot_steps", "u4"), ("frames", "u8"), ("line", "u8"), ("script", "u8"),
                 ("longest", "u4"), ("pad0", "u4", 5),
                 ("place", "u4"), ("pad1", "u4", 15), ("boot", "u4", (BOOT, 2)), ("groups", "u4", (GROUPS, 16))])
SLOT = np.dtype([("ready", "u4"), ("turn", "u4"), ("restart", "u4"), ("group", "u4"), ("seed", "u4"), ("idle", "u4"), ("stick_x", "i4"),
                 ("stick_y", "i4"), ("buttons", "u4"), ("frames", "u4"), ("late", "u4"), ("blind", "u4"), ("relive", "u4"), ("pad0", "u4", 3), ("level", "i4"), ("area", "i4"), ("stars", "i4"),
                 ("death", "i4"), ("timer", "u4"), ("action", "u4"), ("health", "i4"), ("pos", "f4", 3), ("pad1", "u4", 38)])
TELEMETRY = ("level", "area", "stars", "death", "timer", "action", "health", "pos")
PAD = np.dtype([("stick", "i1", 2), ("buttons", "u2")])
STICK = np.round([(0, 0)] + [(80 * math.sin(k * math.pi / 8), 80 * math.cos(k * math.pi / 8)) for k in range(16)]
                 + [(36 * math.sin(k * math.pi / 4), 36 * math.cos(k * math.pi / 4)) for k in range(8)]).astype(np.int32)
VIEW = np.array([0, PADS["C_LEFT"], PADS["C_RIGHT"]])
STORE, LONGEST = 1 << 30, 6000  # LONGEST: so many pads of a life lived again


def driver():
    """fleet.c, compiled when it is newer than what is there."""
    source, header, made = Path(__file__).with_name("fleet.c"), ROOT / "extern/sm64-port/src/pc/rl_shm.h", EXE.parent / "fleet.so"
    if not made.exists() or made.stat().st_mtime < max(source.stat().st_mtime, header.stat().st_mtime):
        new = made.with_name(f"fleet.{os.getpid()}")
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", new, source], check=True)
        new.replace(made)
    return ctypes.CDLL(str(made))


def shares(k, of, last=64, first=0):
    """This machine's cores first..last for fleet k of several: its driver, the games that boot, the games that play."""
    core, boot = lambda a, b: [c + t for c in range(a, b) for t in (0, 64)], min(16, (last - first) // 4)
    cuts = np.linspace(first + of + boot, last, of + 1).astype(int)
    return core(first + k, first + k + 1), core(first + of, first + of + boot), core(cuts[k], cuts[k + 1])


def press(act):
    """What this game takes for the player's choices [n, 5] (stick, A, B, Z, view): stick [n, 2] and buttons [n]"""
    return STICK[act[:, 0]], act[:, 1] * PADS["A"] | act[:, 2] * PADS["B"] | act[:, 3] * PADS["Z"] | VIEW[act[:, 4]]


def boot_pads():
    steps = yaml.safe_load((ROOT / "couch/adapter/sm64_boot.yaml").read_text())["steps"]
    pads = [(s["action"]["buttons"], s["action"]["chunk_len"]) for s in steps for _ in range(s["repeat"])]
    return pads + [(PADS["A"], 3), (0, 30)] * 3 + [(0, 30)]


class Fleet:
    def __init__(self, n, where, gpus=(None,), size=(160, 120), groups=2, seed=0, save=None, idle=60, exe=EXE, wide=96, boot=None, play=None, store=None):
        """gpus: the cards that draw, taken in turn by the games; None in the list means the processor draws.
        wide: how many games may run at once; boot, play: the processors for starting and for playing games;
        store: a file that several fleets may share, where the games keep what is the same for all."""
        self.n, self.where, self.gpus, self.exe, self.save, self.idle = n, Path(where), gpus, str(exe), save, idle
        self.rng = np.random.default_rng(seed)
        shutil.rmtree(self.where, ignore_errors=True)
        self.where.mkdir(parents=True)
        w, h = size
        wide = min(wide, n)
        path, line = self.where / "fleet.shm", SLOTS + n * SLOT.itemsize
        script = line + 2 * n * TICKET.itemsize
        at = script + n * LONGEST * PAD.itemsize + 4095 & ~4095
        with open(path, "wb") as f:
            f.truncate(at + n * w * h * 3)
        self.map = np.memmap(path, np.uint8, "r+")
        self.head = self.map[:HEAD.itemsize].view(HEAD)[0]
        self.slot = self.map[SLOTS:SLOTS + n * SLOT.itemsize].view(SLOT)
        self.line = self.map[line:line + 2 * n * TICKET.itemsize].view(TICKET)
        self.script = self.map[script:script + n * LONGEST * PAD.itemsize].view(PAD).reshape(n, LONGEST)
        self.rgb = self.map[at:].reshape(n, h, w, 3)
        pads = boot_pads()
        for k, v in dict(n=n, width=w, height=h, frames=at, line=line, script=script, longest=LONGEST, boot_steps=len(pads), place=wide).items():
            self.head[k] = v
        self.head["boot"][:len(pads)] = pads
        cuts = np.linspace(0, n, groups + 1).astype(int)
        self.groups = [slice(a, b) for a, b in zip(cuts[:-1], cuts[1:])]
        for g, m in enumerate(self.groups):
            self.slot["group"][m] = g
        self.env = os.environ | {"SM64_RL": "1", "SM64_RL_HEADLESS": "1", "SM64_RL_FAST": "1", "SM64_RL_PIXELS": "1", "SM64_RL_STRICT_PIXELS": "1",
                                 "SM64_RL_NO_AUDIO": "1", "SM64_RL_WINDOW": f"{w}x{h}", "SM64_RL_SHM": str(path.resolve())}
        store = Path(store or self.where / "store")
        with open(store, "ab") as f:
            f.truncate(STORE)
        self.env["SM64_RL_STORE"] = str(store.resolve())
        for key, cpus in (("SM64_RL_BOOT_CPUS", boot), ("SM64_RL_PLAY_CPUS", play)):
            if cpus:
                self.env[key] = ",".join(map(str, cpus))
        self.boot = boot
        self.line["state"][:wide] = 1
        self.lib, self.base, self.ticket = driver(), ctypes.c_void_p(self.map.ctypes.data), 0
        self.again, self.games = np.zeros(n, bool), [self._power_on(i) for i in range(n)]

    def _new_life(self, i, save, seed=None, idle=None):
        home = self.where / f"g{i}"
        home.mkdir(exist_ok=True)
        (home / "sm64_save_file.bin").unlink(missing_ok=True)
        if save is not None:
            shutil.copyfile(save, home / "sm64_save_file.bin")
        s = self.slot[i]
        s["ready"] = s["relive"] = 0
        s["seed"] = self.rng.integers(1 << 16) if seed is None else seed
        s["idle"] = self.rng.integers(self.idle + 1) if idle is None else idle
        return home

    def _power_on(self, i):
        home, gpu = self._new_life(i, self.save), self.gpus[i % len(self.gpus)]
        draw = {"SM64_RL_SOFT": "1"} if gpu is None else {"SM64_RL_GPU": str(gpu)}
        with open(home / "log", "ab") as log:
            command = ["taskset", "-c", self.env["SM64_RL_BOOT_CPUS"], self.exe] if self.boot else [self.exe]
            return subprocess.Popen(command, cwd=home, stdout=log, stderr=log, close_fds=False, env=self.env | draw | {"SM64_RL_SHM_SLOT": str(i)})

    def restart(self, i, save=None, seed=None, idle=None, late=0, script=None):
        """Switch game i off and on again. It leaves its group with the next go and is ready again after about a tenth of a second.
        script: choices [k, 5] that the game plays first, unseen: 10,000 decisions a second instead of a few. As in any life
        an empty pad comes before them."""
        self._new_life(i, save or self.save, seed, idle)
        self.slot["late"][i], self.slot["frames"][i] = late, 3
        if script is not None:
            n, pad = len(script) + 1, self.script[i]
            pad[0] = ((0, 0), 0)
            pad["stick"][1:n], pad["buttons"][1:n], self.slot["relive"][i] = *press(script), n
        self.again[i] = True

    def go(self, g, act, who=True):
        """Hand every ready game of group g (or those of `who`) its pad, choices [m, 5]; they play on their own from here. Returns who plays."""
        m, s = self.groups[g], self.slot
        stick, buttons = press(act)
        again = self.again[m].copy()
        on = (s["ready"][m] == 1) & ~again & who
        s["stick_x"][m], s["stick_y"][m], s["buttons"][m], s["frames"][m] = stick[:, 0], stick[:, 1], buttons, 3
        s["restart"][m] = again
        self.again[m] = False
        restarts, games = ((m.start + np.flatnonzero(x)).astype(np.uint32) for x in (again, on))
        self.ticket = self.lib.fleet_go(self.base, g, restarts.ctypes, len(restarts), games.ctypes, len(games), self.ticket)
        return on

    def wait(self, g, limit=10):
        """Until every game of the group that plays has its picture. -> the games that hung (a mistake of the game itself): they begin again from power-on"""
        m, hung = self.groups[g], []
        while not self.lib.fleet_wait(self.base, g, limit):
            # one that is still running after all this time will never come back
            new = [i for i in range(m.start, m.stop) if self.slot["ready"][i] and Path(f"/proc/{self.games[i].pid}/stat").read_text().rsplit(")", 1)[1].split()[0] in "RZ"]
            if not new:
                raise TimeoutError("nobody runs, and yet somebody is missing")
            for i in new:
                self.games[i].kill()
                self.games[i].wait()
                self.lib.fleet_free(self.base, g)
                self.games[i] = self._power_on(i)
            hung += new
        return hung

    def saved(self, i):
        """What the game itself has written about this life"""
        return self.where / f"g{i}/sm64_save_file.bin"

    def truth(self, i):
        """For the examiner alone"""
        s = self.slot[i]
        return int(s["level"]), int(s["area"]), *map(float, s["pos"]), int(s["action"]), int(s["stars"])

    def close(self):
        for p in self.games:
            p.kill()
        for p in self.games:
            p.wait()
        shutil.rmtree(self.where, ignore_errors=True)


class Live:
    """The untouched game by the clock: it takes the newest pad and never waits"""

    def __init__(self, room, seed, card, save=None):
        from couch.adapter.sm64_rt import RtGame
        if save:
            room.mkdir()
            shutil.copyfile(save, room / "sm64_save_file.bin")
        self.game = RtGame(room, seed, framebuffer=(160, 120), prefix=(0, 0), gpu=card, start=False)

    def start(self):
        self.game.start(wait=False)

    def ready(self):
        self.game._ready.wait(10)

    def newest(self):
        """-> the newest picture, and for the examiner alone how many stars there are and where he is"""
        rgb, m = self.game.newest()[:2]
        return rgb, m["star_count"], m["level"]

    def act(self, act):
        stick, buttons = press(act[None])
        self.game.act(int(stick[0, 0]), int(stick[0, 1]), int(buttons[0]))

    def close(self):
        self.game.close()
