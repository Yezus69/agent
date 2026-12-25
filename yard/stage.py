"""One running game seen from outside: pictures and the truth come in, a gamepad goes out.
A stage draws (it needs a card); its twin plays the same game without pictures and can look ahead in copies of itself."""
import contextlib
import ctypes
import fcntl
import json
import mmap
import os
import subprocess
import time
from pathlib import Path

import numpy as np

RUNS = Path(os.environ.get("YARD_RUNS", "/home/yezus/agent/runs/lab/worlds/20261223"))
HOME = Path(__file__).resolve().parent.parent / "games"
PAD = ["lx", "ly", "rx", "ry", "a", "b", "x", "y", "l", "r", "zl", "zr", "start", "select", "up", "down", "left", "right"]
READY, GO, TWIN_READY, TWIN_GO, HEAD, PADS, TRUTH, WHERE, PLAN, TEXT, KIDS, FRAME, DEPTH, BLOCK, WISH, NAMES = 0, 64, 128, 192, 256, 512, 1024, 9216, 12288, 24576, 65536, 327680, 1556480, 1638400, 49152, 57344  # as in games/yard/yard.gd
OWN, STOCK = 294912, 322560
THOUGHT, FIXED, HEAD_DRAWN = 224, 14336, 16384
AHEAD, SEG, AFTER, SLOT, W, H = 24, 3, 9, 1024, 640, 480  # AHEAD, SEG, AFTER, SLOT as in games/yard/teacher.gd
C = ctypes.CDLL("libc.so.6", use_errno=True)
PAGES = dict(GLIBC_TUNABLES="glibc.malloc.hugetlb=1")  # big memory pages: copying a running game then takes half the time
SHADERS = dict(__GL_SHADER_DISK_CACHE_PATH=str(RUNS / "shaders"), __GL_SHADER_DISK_CACHE_SIZE="40000000000", __GL_SHADER_DISK_CACHE_SKIP_CLEANUP="1")  # what the card's driver has prepared once stays prepared


class Time(ctypes.Structure):
    _fields_ = [("s", ctypes.c_long), ("n", ctypes.c_long)]


class Gone(RuntimeError):
    pass


@contextlib.contextmanager
def turn(what, places):
    """Many builders share this machine: at most so many of the same heavy thing at once, the others wait."""
    folder = RUNS / "logs/turns"
    folder.mkdir(parents=True, exist_ok=True)
    files, got = [open(folder / f"{what}_{i}", "w") for i in range(places)], None
    while got is None:
        for f in files:
            with contextlib.suppress(BlockingIOError):
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                got = f
                break
        else:
            time.sleep(0.5)
    try:
        yield
    finally:
        [f.close() for f in files]


class Stage:
    def __init__(self, games, room=HOME, card=0, pictures=True, twin=True, display=":77", log=None, engine="yardgodot", extra=()):
        self.games, self.room, self.name, self.log = list(games), Path(room), f"yard_{os.getpid()}_{id(self):x}", log
        fd = os.open(f"/dev/shm/{self.name}", os.O_CREAT | os.O_RDWR | os.O_EXCL, 0o600)
        os.ftruncate(fd, BLOCK)
        self.mem = mmap.mmap(fd, BLOCK)
        os.close(fd)
        self.at = ctypes.addressof(ctypes.c_char.from_buffer(self.mem))
        f = lambda at, n: np.frombuffer(self.mem, np.float32, n, at)
        self.head, self.pads, self._truth, self._plan = f(HEAD, 64), f(PADS, 64), f(TRUTH, 2048), f(PLAN, 2048)
        self._where = np.frombuffer(self.mem, np.float32, 768, WHERE).reshape(2, 384)
        self._frame, self._depth = np.frombuffer(self.mem, np.uint8, W * H * 4, FRAME).reshape(H, W, 4), f(DEPTH, 160 * 120).reshape(120, 160)
        for s in (READY, GO, TWIN_READY, TWIN_GO, THOUGHT):
            C.sem_init(ctypes.c_void_p(self.at + s), 1, 0)
        X = RUNS / "engine/xvfb/usr"
        (RUNS / "shaders").mkdir(exist_ok=True)
        env = dict(os.environ, **PAGES, **SHADERS, DISPLAY=display, LD_LIBRARY_PATH=str(X / "lib/x86_64-linux-gnu"))
        go = [str(RUNS / "bin" / engine), "--path", str(self.room), "--fixed-fps", "10"]
        tail = ["--", f"--shm=/{self.name}", f"--games={','.join(self.games)}", *extra]
        self.question = 0
        self.out, self.jobs = open(log, "ab") if log else subprocess.DEVNULL, {}
        start = lambda cmd: subprocess.Popen(cmd, env=env, stdout=self.out, stderr=self.out, stdin=subprocess.DEVNULL)
        draw = go + ["--display-driver", "x11", "--rendering-driver", "vulkan", "--audio-driver", "Dummy", "--disable-vsync", "--disable-render-loop", "--gpu-index", str(card)] + tail + ["--role=stage"]
        if pictures:
            self.jobs["stage"] = start(draw)
        if twin:
            self.jobs["twin"] = start(go + ["--headless"] + tail + ["--role=twin"])
            self._wait(60, "twin")
        for again in range(8 if pictures else 0):  # the card's driver now and then refuses when many begin at once
            try:
                self._wait(60, "stage")
                break
            except Gone:
                if again == 7:
                    self.close()
                    raise
                time.sleep(1 + 2 * again)
                self.jobs["stage"] = start(draw)
        os.unlink(f"/dev/shm/{self.name}")  # both have it open; so nothing is left behind however this ends

    def _post(self, at):
        C.sem_post(ctypes.c_void_p(self.at + at))

    def _wait(self, limit=60.0, only=None):
        for who, at in (("stage", READY), ("twin", TWIN_READY)):
            if who not in self.jobs or only not in (None, who):
                continue
            end = time.time() + limit
            while True:
                t = time.time() + 0.5
                if C.sem_timedwait(ctypes.c_void_p(self.at + at), ctypes.byref(Time(int(t), int(t % 1 * 1e9)))) == 0:
                    break
                if self.jobs[who].poll() is not None:
                    raise Gone(f"the {who} of {self.games} ended with {self.jobs[who].returncode}")
                if time.time() > end:
                    raise Gone(f"the {who} of {self.games} has not answered for {limit} s")

    def _go(self):
        self.head[63] = 1.0
        self.mem[HEAD_DRAWN : HEAD_DRAWN + 256] = self.mem[HEAD : HEAD + 256]
        if "stage" in self.jobs:
            self._post(GO)
        if "twin" in self.jobs:
            self._post(TWIN_GO)

    def start(self, seed, game=0, hard=0.5, copies=0, aside=False, yes=(4, 5), search=False, before=(), before_yes=(4, 5)):
        """A new game, laid out from seed; begun() says when it stands. yes: which buttons (places in PAD) end a talk. search: every goal has to be looked for. before: what is pressed first of all, tick by tick and without pictures: so a life begins in the middle of a game; before_yes: with which buttons a talk ended then"""
        self.head[:12] = 1, seed, 0, game, copies, hard, 0, 0, aside, 0, *yes
        self.head[14], self.head[19], self.head[20], self.head[21], self.head[22] = 0, search, len(before), *before_yes
        if len(before):  # there is no picture yet: its place is free
            np.frombuffer(self.mem, np.float32, np.size(before), FRAME)[:] = np.ravel(before)
        self.open = {"stage": READY, "twin": TWIN_READY}
        self.open = {who: at for who, at in self.open.items() if who in self.jobs}
        self._go()

    def begun(self):
        for who, at in list(self.open.items()):
            if C.sem_trywait(ctypes.c_void_p(self.at + at)) == 0:
                del self.open[who]
            elif self.jobs[who].poll() is not None:
                raise Gone(f"the {who} of {self.games} ended with {self.jobs[who].returncode}")
        if self.open:
            return False
        self.head[0] = 0
        n = int.from_bytes(self.mem[TEXT : TEXT + 4], "little")
        self.card = json.loads(self.mem[TEXT + 4 : TEXT + 4 + n]) if n and "stage" in self.jobs else {}
        return True

    def new(self, seed, game=0, hard=0.5, copies=0, limit=90.0):
        """The same, waiting for it. -> the first moment"""
        self.start(seed, game, hard, copies)
        end = time.time() + limit
        while not self.begun():
            if time.time() > end:
                raise Gone(f"{self.games} took more than {limit} s to begin")
            time.sleep(0.002)
        return self.now()

    def press(self, pad, copies=0, idea=None, aside=False):
        """Press pad for a tenth of a second. copies: how many copies the twin may split into to find the best way on from the next moment, before it answers. idea: what the pupil would do there, tried among the others.
        aside: nothing is asked now, and what think() finds stays as it is."""
        self.pads[: len(PAD)] = pad
        self._ask(0, copies, idea, aside=aside)
        self._go()

    def think(self, copies, idea=None, fixed=(), gone=0, own=()):
        """The twin looks ahead aside, from the moment it is at now: the game may go on at once, mused() tells when something is found.
        fixed: the pads that will be pressed from there on anyway. gone: the plan now followed is the last one found, and so many of its decisions will have been pressed by then.
        own (k, AHEAD, 18), at most 16: whole ways of going on after that which the pupil has in mind; they are tried as well."""
        self._wait(60, "twin")  # it has come there
        self._ask(3, copies, idea, fixed, True, gone, own)
        self.question += 1
        self.head[12] = self.question
        self._post(TWIN_GO)  # and says when it has understood: until then nothing here may be overwritten

    def errand(self, number=0, thing=0, at=(0, 0, 0)):
        """From the next press on the player is wanted somewhere else than the game wants it: at a thing (its number), or at a place. 0: no more"""
        self.head[14:19] = number, thing, *at

    @property
    def frame(self):
        return self._frame

    def _ask(self, what, copies, idea=None, fixed=(), aside=False, gone=0, own=()):
        n = len(PAD)
        self.head[13] = len(own)
        if len(own):
            np.frombuffer(self.mem, np.float32, len(own) * AHEAD * n, OWN)[:] = np.asarray(own, np.float32).reshape(-1)
        self.head[0], self.head[4], self.head[6], self.head[7], self.head[8], self.head[9] = what, copies, idea is not None, len(fixed), aside, gone
        if idea is not None:
            self.pads[n : 2 * n] = idea
        if len(fixed):
            np.frombuffer(self.mem, np.float32, len(fixed) * n, FIXED)[:] = np.asarray(fixed, np.float32).reshape(-1)

    def mused(self):
        """What was found aside, once it is there: worth of (the best way, the pupil's idea, a middling way), the best way as pads, all that was tried"""
        while True:
            if C.sem_trywait(ctypes.c_void_p(self.at + THOUGHT)):
                return None
            if self._plan[500] == self.question:  # and not the late answer to an older question
                break
        return self._plan[1:4].copy(), self._plan[5 : 5 + AHEAD * len(PAD)].reshape(AHEAD, len(PAD)).copy(), self.tried()

    def tried(self):
        """Every way the last thought tried -> worth (S), pads (S, AHEAD, 18), what had come of it after each stretch (S, AHEAD/SEG, AFTER): way made x y z, metres closer, gained, hurt, died, small good things, how well one saw where to next; how far to the right the view had turned at every decision and at the end (S, AHEAD+1), radians"""
        n, m = int(self._plan[4]), 1 + AHEAD * len(PAD)
        a = np.frombuffer(self.mem, np.float32, n * SLOT, KIDS).reshape(n, SLOT)
        e = m + AFTER * AHEAD // SEG
        return a[:, 0].copy(), a[:, 1:m].reshape(n, AHEAD, len(PAD)).copy(), a[:, m:e].reshape(n, AHEAD // SEG, AFTER).copy(), a[:, e : e + AHEAD + 1].copy()

    def step(self, pad, copies=0, idea=None, limit=60.0):
        self.press(pad, copies, idea)
        self._wait(limit)
        return self.now()

    def same(self):
        """Whether the drawn game and its twin still show the same: who has what, and everything within 5 cm."""
        a, b = self._where
        n = 8 + 4 * int(a[7])
        return not {"stage", "twin"} <= self.jobs.keys() or a[7] == b[7] and np.abs(a[4:n] - b[4:n]).max() < 0.05 and np.abs(a[:4] - b[:4]).max() < 0.02

    def apart(self):
        """What is not the same in them"""
        a, b = self._where.copy()
        kinds, out = dict(self.card.get("things", [])), []
        for i, k in enumerate(("progress", "health", "deaths", "ended")):
            if a[i] != b[i]:
                out.append(f"{k} {a[i]:.3f} / {b[i]:.3f}")
        far = lambda p, q: f"{np.round(p, 2).tolist()} / {np.round(q, 2).tolist()} ({np.linalg.norm(p - q):.3f} m)"
        if (a[4:7] != b[4:7]).any():
            out.append("the player " + far(a[4:7], b[4:7]))
        A, B = ({int(x[4 * i + 8]): x[4 * i + 9 : 4 * i + 12] for i in range(int(x[7]))} for x in (a, b))
        out += [f"{kinds.get(i, 'something made later')} {far(A[i], B[i])}" for i in A if i in B and np.abs(A[i] - B[i]).max() > 0.01]
        out += [f"{kinds.get(i, 'something made later')} is only in the {'drawn game' if i in A else 'twin'}" for i in A.keys() ^ B.keys()]
        return "drawn game / twin: " + "; ".join(out[:8])

    def wish(self):
        n = int.from_bytes(self.mem[WISH : WISH + 4], "little")
        return json.loads(self.mem[WISH + 4 : WISH + 4 + n]) if 0 < n < 4000 else {}

    def names(self):
        """What the things in sight are called, by the number `kind` they have in truth"""
        n = int.from_bytes(self.mem[NAMES : NAMES + 4], "little")
        return json.loads(self.mem[NAMES + 4 : NAMES + 4 + n]) if 0 < n < 8000 else {}

    def stock(self):
        """What else out of the library is in sight, once a second: (its name's number as in names(), 0, where (3), size (3)) for each"""
        a = np.frombuffer(self.mem, np.float32, 512, STOCK)
        return a[8 : 8 + 8 * int(a[0])].reshape(-1, 8).copy()

    def now(self):
        t = self._truth
        return dict(rgb=self._frame[:, :, :3], depth=self._depth, truth=t, step=int(t[0]), ended=int(t[2]), progress=float(t[3]), health=float(t[4]), gain=float(t[5]), hurt=float(t[6]), died=float(t[7]),
                    same=self.same(), worth=self._plan[1:4], plan=self._plan[5 : 5 + AHEAD * len(PAD)].reshape(AHEAD, len(PAD)))

    def close(self):
        for p in self.jobs.values():
            p.kill()
        for p in self.jobs.values():
            p.wait()
        if self.log:
            self.out.close()


def metres(depth, near, far):
    """What the drawn frame holds (1 at the near edge, 0 at the far one) -> metres along the view"""
    return near * far / (depth * (far - near) + near)
