"""The judge of this problem. The solution learns in a locked room; the exam's questions come through a pipe only when its time for learning is over, the answers never.
python judge.py SOLUTION.py [open|sealed] [seconds] [card] [seed]"""
import fcntl
import json
import os
import select
import shutil
import signal
import struct
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("SWARM_DATA", "/dev/shm/swarm/foresee")  # another problem that is asked about the same moments brings its own (../choose/judge.py)
VENV = os.path.expanduser("~/venvs/gpu")
HOME = os.path.expanduser("~")
OUTCOMES = ("way", "events", "worth", "games", "life", "key")
BATCH = 64
LATE, ANSWER = 5, 20  # seconds: how much longer than allowed learning may take; how long all answers together may take
EXAMS = {}
NOISE = 0.007  # two runs that differ by less than this say nothing


def exam(name):
    import torch

    if name not in EXAMS:
        x = torch.load(f"{DATA}/private/{name}.pt", map_location="cpu", mmap=True, weights_only=False)
        lot = torch.randperm(len(x["games"]), generator=torch.Generator().manual_seed(7))
        EXAMS[name] = {k: ([v[i] for i in lot] if isinstance(v, list) else v[lot].numpy()) for k, v in x.items()}
    return EXAMS[name]


def stop(p):
    """The solution and everything it started: they cannot leave its group."""
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait(20)


def judge(solution, name="open", seconds=75, card=0, seed=0, log=None):
    """name: one exam, or "open+sealed" for both after one learning. -> dict(score, lines, off per moment), the second exam under its own name; dict(score=None, lines=why) if it broke"""
    parts, t0 = [exam(k) for k in name.split("+")], time.time()
    asks = {k: np.concatenate([x[k] for x in parts]) for k in parts[0] if k not in OUTCOMES}
    n = sum(len(x["games"]) for x in parts)
    turn = np.random.default_rng(seed).permutation(n)  # the exams' questions come mixed
    room = os.path.dirname(os.path.abspath(solution))
    own = f"{room}/tmp/{time.time_ns()}"  # each run has a folder of its own and sees no other: nothing written in one run is there in the next
    os.makedirs(own)
    shutil.copyfile(solution, own + "/solution.py")
    log = log or room + "/log.txt"
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "LANG", "USER")} | dict(HOME=own, TMPDIR=own, CUDA_VISIBLE_DEVICES=str(card), OMP_NUM_THREADS="6", PYTHONDONTWRITEBYTECODE="1", CUDA_DEVICE_ORDER="PCI_BUS_ID", SWARM_DATA=DATA)
    dev = [f"/dev/{d}" for d in os.listdir("/dev") if d.startswith("nvidia") or d in ("null", "zero", "urandom", "random", "full")]
    cmd = [sys.executable, os.path.join(HERE, "../../room.py"), "--read", VENV, HOME + "/.local/share/uv", HERE + "/judge.py", os.path.realpath(HERE + "/../../room.py"), DATA + "/public", "--write", own, "/proc", *dev, "--", VENV + "/bin/python", "-B", HERE + "/judge.py", "--inside", own + "/solution.py", str(seconds), str(seed)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log, "w"), env=env, cwd=own, start_new_session=True)
    until, out_, in_ = time.time() + 60, p.stdout.fileno(), p.stdin.fileno()  # the clock is on this side: whatever still runs in there, nothing is read after it has run out
    os.set_blocking(in_, False), fcntl.fcntl(in_, fcntl.F_SETPIPE_SZ, 1 << 20), fcntl.fcntl(out_, fcntl.F_SETPIPE_SZ, 1 << 20)

    def wait(read, write):
        left = until - time.time()
        if left <= 0 or not any(select.select(read, write, [], left)):
            raise EOFError

    def take(size):
        got = bytearray()
        while len(got) < size:
            wait([out_], [])
            part = os.read(out_, size - len(got))
            if not part:
                raise EOFError
            got += part
        return bytes(got)

    def give(data):
        data = memoryview(data)
        while len(data):
            wait([], [in_])
            data = data[os.write(in_, data) :]

    way, worth = np.full((n, 16, 8, 3), np.nan, np.float32), np.full((n, 16), np.nan, np.float32)
    step = "waking up"
    try:
        take(2)
        step, begun = "learning", time.time()
        until = begun + seconds + LATE
        take(2)
        step, took = "answering", time.time() - begun
        until = time.time() + ANSWER  # too short to go on learning with the questions in hand
        head = json.dumps([[k, v.dtype.str, v.shape[1:]] for k, v in asks.items()]).encode()
        give(struct.pack("i", len(head)) + head)
        for a in range(0, n, BATCH):
            m = min(BATCH, n - a)
            give(struct.pack("i", m))
            for v in asks.values():
                give(v[turn[a : a + m]].tobytes())
            way[turn[a : a + m]] = np.frombuffer(take(m * 16 * 8 * 3 * 4), np.float32).reshape(m, 16, 8, 3)
            worth[turn[a : a + m]] = np.frombuffer(take(m * 16 * 4), np.float32).reshape(m, 16)
        give(struct.pack("i", 0))
        try:
            p.wait(5)  # lets it write the rest of its log
        except subprocess.TimeoutExpired:
            pass
    except (EOFError, BrokenPipeError):
        spent = time.time() - t0
        stop(p)
        tail = [l for l in open(log, errors="replace").read().splitlines() if l.strip()][-14:]
        why = f"it broke while {step}, after {spent:.0f} s" + (f" (learning must end after {seconds} s; it is stopped {LATE} s later; all answers must be there {ANSWER} s after that)" if not any("Error" in l for l in tail) else "")
        return dict(score=None, lines=[why, *[l[:300] for l in tail]])
    finally:
        stop(p)
    out, a = [], 0
    for x in parts:
        b = a + len(x["games"])
        out.append(marks(x, way[a:b], worth[a:b]) | dict(says=says(x, way[a:b], worth[a:b])))
        a = b
    return out[0] | dict(zip(name.split("+")[1:], out[1:])) | dict(took=round(took), whole=round(time.time() - t0))


def marks(x, way, worth=None):
    """How far beside the truth the foreseen ends are, as a part of how far the ways lead: all misses of a game added up, divided by all its distances. 0 perfect, 1 as if nothing were
    foreseen. Every moment counts, every game counts the same. `off` holds one number for each moment; their mean over a game is the game's mark."""
    y, mine, games = x["way"], x["mine"], np.array(x["games"])
    ends, says = y[:, :, -1], np.nan_to_num(way[:, :, -1], nan=1e3, posinf=1e3, neginf=-1e3)
    k = mine.sum(1).clip(1)
    long = (np.linalg.norm(ends[..., :2], axis=-1) * mine).sum(1) / k
    miss = (np.linalg.norm(says[..., :2] - ends[..., :2], axis=-1) * mine).sum(1) / k
    names = sorted(set(games))
    mark = lambda m, g: miss[m & (games == g)].sum() / long[m & (games == g)].sum()
    all_ = np.ones(len(games), bool)
    each = {g: mark(all_, g) for g in names}
    mean = lambda m: float(np.mean([mark(m, g) for g in names if (m & (games == g)).sum() >= 8 and long[m & (games == g)].mean() > 0.3] or [np.nan]))
    push = np.linalg.norm(x["pads"][..., :2].astype(np.float32).cumsum(2)[:, :, -1] / 100, axis=-1)
    pace = np.linalg.norm(ends[..., :2], axis=-1) / push.clip(2)
    held = ((pace < 0.35 * np.sort(np.where(mine, pace, 0), 1)[:, -2:-1]) & (push > 12) & mine).sum(1) >= 3
    steep = ((np.abs(ends[..., 2]) > 1) & mine).sum(1) >= 3
    fresh, still = x["trail_ok"].sum(1) < 200, (np.linalg.norm(ends[..., :2], axis=-1) * mine).max(1) < 1
    lines = [
        f"off {np.mean(list(each.values())):.4f}  (0 perfect, 1 nothing foreseen)",
        f"  where it is lost: free ground {mean(~held & ~steep & ~still):.3f} | something in the way {mean(held & ~still):.3f} | up or down more than a body height {mean(steep & ~still):.3f} | known this game for less than 20 s {mean(fresh):.3f}"
        f" | where the body hardly moves whatever is pressed ({still.mean():.0%} of moments) it foresees {np.linalg.norm(says[..., :2], axis=-1)[still[:, None] & mine].mean():.2f} body heights of way instead of {np.linalg.norm(ends[..., :2], axis=-1)[still[:, None] & mine].mean():.2f}",
        "  by game, best to worst: " + " ".join(f"{v:.2f}" for v in sorted(each.values())),
    ]
    out = dict(score=float(np.mean(list(each.values()))), off=np.array([m / long[games == g].mean() for m, g in zip(miss, games)], np.float32))
    if worth is not None and np.isfinite(worth).all():
        v, w = np.where(mine, x["worth"], -np.inf), np.where(mine, worth.clip(-1e30, 1e30), -np.inf)  # only a way that was asked can be picked
        gain = (x["events"][..., 0].max(-1) > 0) & mine
        some = (gain.sum(1) > 0) & (gain.sum(1) < mine.sum(1))
        got = np.take_along_axis(x["worth"], w.argmax(1)[:, None], 1)[:, 0]
        low, top = (np.where(mine, x["worth"], 0).sum(1) / k), v.max(1)
        good = (top - low > 0.5) & (low > -50)
        out |= dict(share=float(((got - low) / (top - low).clip(1e-6))[good].clip(-3, 1).mean()), right=float(np.take_along_axis(gain, w.argmax(1)[:, None], 1)[some].mean()), chance=float((gain.sum(1) / k)[some].mean()))
        lines.append(f"  choosing by its 'worth': wins {out['share']:.3f} of what lies between a blind pick and the best way; takes a way that brings the game forward {out['right']:.3f} of {int(some.sum())} times (blind choice {out['chance']:.3f})")
    return out | dict(lines=lines)


def says(x, way, worth):
    """What of an answer can be averaged with another's: here the ends."""
    return np.nan_to_num(way[:, :, -1, :2], nan=1e3, posinf=1e3, neginf=-1e3).astype(np.float16)


def misses(x, said=0):
    """-> how much is lost at each moment, how much there was to lose; a game's mark is the one sum divided by the other"""
    y, mine, said = x["way"][:, :, -1, :2], x["mine"], np.float32(said)
    k = mine.sum(1).clip(1)
    return (np.linalg.norm(said - y, axis=-1) * mine).sum(1) / k, (np.linalg.norm(y, axis=-1) * mine).sum(1) / k


def together(said, name="open"):
    """The marks of several tries' answers joined into one, their mean. said: [what judge gave as `says`]"""
    x = exam(name)
    miss, whole = misses(x, np.mean([s.astype(np.float32) for s in said], 0))
    if "rows" not in x:
        games = np.array(x["games"])
        x["rows"] = [games == g for g in sorted(set(games))]
    off = miss / np.sum([r * whole[r].mean() for r in x["rows"]], 0)
    each = [float(off[r].mean()) for r in x["rows"]]
    return dict(score=float(np.mean(each)), each=each, off=off.astype(np.float32))


def beats(a, b, name, rounds=4000):
    """How sure is it that off a is smaller than off b on this exam? Asked of the same moments; the games are drawn anew each time, and in them the lives: moments of one life hang together."""
    x, lot = exam(name), np.random.default_rng(0)
    lives, games = np.array(x["life"]), np.array(x["games"])
    long = misses(x)[1]
    d = (b - a) * np.array([long[games == g].mean() for g in games])  # how many body heights the one lies nearer than the other
    sums = [np.array([(d[lives == l].sum(), long[lives == l].sum()) for l in sorted(set(lives[games == g]))]) for g in sorted(set(games))]
    draw = lambda s: s[lot.integers(0, len(s), len(s))].sum(0)
    means = [np.mean([t[0] / max(t[1], 1e-3) for t in (draw(sums[i]) for i in lot.integers(0, len(sums), len(sums)))]) for _ in range(rounds)]
    return float(np.mean(np.array(means) > 0))


NEW = ("the five games the old brain never practised", ("errand_town", "sunken_crypts", "drowned_keys", "grand_workshop", "red_ridge"))


def refs():
    """What refs.py marked: {name: {exam: dict(score, off, right)}}"""
    import torch

    return torch.load(DATA + "/private/refs.pt", weights_only=False) if os.path.exists(DATA + "/private/refs.pt") else {}


def inside(solution, seconds, seed):
    pipe_in, pipe_out = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # what the solution prints goes into its log
    os.dup2(os.open("/dev/null", os.O_RDONLY), 0)
    import importlib.util

    import torch

    lessons = torch.load(DATA + "/public/lessons.pt", map_location="cpu", mmap=True, weights_only=False)
    torch.zeros(1, device="cuda")  # the card wants a socket once, when it wakes; after that there are none

    def open_(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        return spec, importlib.util.module_from_spec(spec)

    spec, room = open_("room", os.path.realpath(HERE + "/../../room.py"))
    spec.loader.exec_module(room), room.silence()
    sys.path.insert(0, os.path.dirname(solution))
    spec, m = open_("solution", solution)
    pipe_out.write(b"go"), pipe_out.flush()
    begun = time.time()  # what a file does while it is being read in counts as learning
    spec.loader.exec_module(m)
    predict = m.train(lessons, seconds - (time.time() - begun), seed)
    pipe_out.write(b"ok"), pipe_out.flush()
    fields = json.loads(pipe_in.read(struct.unpack("i", pipe_in.read(4))[0]))
    while n := struct.unpack("i", pipe_in.read(4))[0]:
        ask = {}
        for k, dt, shape in fields:
            size = n * int(np.prod(shape)) * np.dtype(dt).itemsize
            ask[k] = torch.from_numpy(np.frombuffer(bytearray(pipe_in.read(size)), dt).reshape(n, *shape))
        with torch.no_grad():
            a = predict(ask)
        w = a["way"].detach().float().cpu().numpy() if a.get("way") is not None else np.full((n, 16, 8, 3), np.nan, np.float32)
        v = a["worth"].detach().float().cpu().numpy() if a.get("worth") is not None else np.full((n, 16), np.nan, np.float32)
        assert w.shape == (n, 16, 8, 3) and v.shape == (n, 16), (w.shape, v.shape)
        pipe_out.write(np.ascontiguousarray(w).tobytes()), pipe_out.write(np.ascontiguousarray(v).tobytes()), pipe_out.flush()


if __name__ == "__main__":
    if sys.argv[1] == "--inside":
        inside(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]))
    else:
        a = sys.argv[1:] + ["open", "75", "0", "0"][len(sys.argv) - 2 :]
        r = judge(a[0], a[1], float(a[2]), int(a[3]), int(a[4]))
        print("\n".join(r["lines"]), "\nlearned", r.get("took"), "s, whole", r.get("whole"), "s")
