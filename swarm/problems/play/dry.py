"""Does a part run at all? python dry.py PART.py [other parts it needs ..]   on the processor, two bodies, some beats with pictures and words made up; half a minute. brain.py instead of a part: a changed core"""
import fcntl
import glob
import os
import sys
import time
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
PUBLIC = os.path.realpath(HERE + "/../../..") + "/runs/lab/swarm/data/play/public"
os.environ |= dict(PLAY=PUBLIC, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", DRY="1")  # DRY: there is no card here, a part with a big net leaves it out
sys.path.insert(0, PUBLIC)


def dry(files, core=None, beats=24):
    """-> (whether all is well, what there is to say)"""
    import numpy as np
    import torch

    torch.set_num_threads(4)
    plain = torch.autocast
    torch.autocast = lambda dev, *a, **k: plain("cpu", torch.bfloat16)  # the player speaks to a card
    lock = [open(f"{os.path.expanduser('~')}/.cache/swarm-dry/{k}", "w") for k in range(4)]
    while True:  # four at a time, it takes 5 GB
        free = next((l for l in lock if not _held(l)), None)
        if free:
            break
        time.sleep(0.5)
    m = type(sys)("brain")
    m.__file__ = core or HERE + "/brain.py"
    m.PARTS = {os.path.splitext(os.path.basename(f))[0]: open(f).read() for f in files}
    sys.modules["brain"] = m
    said = []

    def print_(*a, **k):
        said.append(" ".join(map(str, a)))

    m.print = print_
    exec(compile(open(m.__file__).read(), "brain.py", "exec"), m.__dict__)
    t = time.time()
    import yard.player
    import yard.reader

    whole = lambda: {f"{x.__name__}.{k}": id(v) for x in (yard.player, yard.reader, yard.player.Player, yard.reader.Signs) for k, v in vars(x).items() if not k.startswith("__")}
    was, leaks = whole(), []
    A = m.Agent(2, "cpu", 0)
    inside = {k: id(v) for k, v in vars(A.P).items() if callable(v)}

    pics, dice = [], np.random.default_rng(0)
    try:
        import cv2

        for f in sorted(glob.glob(PUBLIC + "/looks/*/*.jpg"))[:: 40][:12]:
            pics.append(cv2.resize(cv2.imread(f)[24:204, :240, ::-1], (640, 480)))
    except Exception:
        pass
    pics = pics or [dice.integers(0, 255, (480, 640, 3), np.uint8)]
    words = [("Find LEFT WING", (0.05, 0.05, 0.3, 0.04)), ("LEFT WING", (0.55, 0.5, 0.1, 0.03)), ("[x] Open Chest", (0.4, 0.8, 0.2, 0.04)), ("Hold B to climb", (0.4, 0.86, 0.2, 0.04))]
    A.signs.spell([w for w, _ in words] + ["Open Chest", "to climb"])
    for i in range(2):
        A.begin(i, dict(title="A game", manual="Find the parts and fit them.", buttons=dict(a="jump", x="open, take", b="use"), on=list(m.PARTS) if i == 0 else []))
    sys.path.insert(0, HERE)
    from watch import watch

    caught = watch(A)
    A.signs.got = lambda wait=True: [((i, A.life[i]), A.signs._page(words[: 2 + A.beat // 10 % 3])) for i in range(2)] if A.beat % 10 == 1 else []
    worst = 0
    for b in range(beats):
        t1 = time.time()
        if b == beats // 2:  # a new life for both
            for i in range(2):
                A.begin(i, dict(title="A game", manual="Find the parts and fit them.", buttons=dict(a="jump", x="open, take", b="use"), on=list(m.PARTS) if i == 0 else []))
        out = A.act(np.stack([pics[(b // 6 + i) % len(pics)] for i in range(2)]), np.ones(2, bool))
        worst = max(worst, time.time() - t1)
        if out.shape != (2, 18) or not np.isfinite(out).all():
            return False, f"the pads are not numbers of shape (n, 18) at beat {b}: {out.shape}"
    leaks += [f"{name}: {text}" for name, L in caught.items() for text, flag in L if bool(flag)]  # what its last call did
    leaks += [f"a part changes {k} for all bodies, also where it is off: do it in a hook, for self.on only, or hand in a changed brain.py" for k, v in {**whole(), **{f"P.{k}": id(v) for k, v in vars(A.P).items() if callable(v)}}.items() if v != {**was, **{f"P.{k}": v for k, v in inside.items()}}.get(k, v)]
    bad = list(dict.fromkeys(leaks)) + [l for l in said if " BROKE " in l or " STOPS" in l or "could not be written" in l]
    if bad:
        return False, "\n".join(bad)
    return True, "\n".join([l for l in said if l.startswith("PART")] + [f"runs: {beats} beats with two bodies on the processor in {time.time() - t:.0f} s"])


def _held(f):
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except OSError:
        return True


if __name__ == "__main__":
    F = sys.argv[1:]
    core = next((f for f in F if os.path.basename(f).startswith("brain")), None)
    ok, says = dry([f for f in F if f != core], core)
    print(says)
    sys.stdout.flush()
    os._exit(0 if ok else 1)
