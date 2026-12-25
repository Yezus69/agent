"""A locked room. Whatever runs in it can read and write only what it was given; the kernel (Landlock) sees to it, no root needed.
python room.py --read DIR... --write DIR... -- command args
It keeps honest agents from accidents. An agent that has sockets and means to get out can ask a service of the desktop to act for it: look through its commands (report.py does)."""
import ctypes
import os
import sys

LIBC = ctypes.CDLL(None, use_errno=True)
LOOK, RUN = 1 << 2 | 1 << 3, 1 << 0  # read a file, list a folder; execute
CHANGE = 1 << 1 | sum(1 << i for i in range(4, 15))  # write, remove, make, link, truncate
DEVICE = 1 << 15


class Rules(ctypes.Structure):
    _fields_ = [("fs", ctypes.c_uint64), ("net", ctypes.c_uint64), ("scope", ctypes.c_uint64)]


class Door(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("access", ctypes.c_uint64), ("fd", ctypes.c_int32)]


def lock(read=(), write=()):
    """From here on this process and all it starts are inside. No signal leaves the room either, so no stray pkill."""
    everything = LOOK | RUN | CHANGE | DEVICE
    rules = Rules(everything, 0, 1 << 1)
    room = LIBC.syscall(444, ctypes.byref(rules), ctypes.sizeof(rules), 0)
    if room < 0:
        raise OSError(ctypes.get_errno(), "this kernel has no Landlock")
    for paths, access in ((read, LOOK | RUN), (write, everything)):
        for p in paths:
            if not os.path.exists(p):
                continue
            fd = os.open(p, os.O_PATH | os.O_CLOEXEC)
            may = access if os.path.isdir(p) else access & (1 << 0 | 1 << 1 | 1 << 2 | 1 << 14 | DEVICE)
            if LIBC.syscall(445, room, 1, ctypes.byref(Door(may, fd)), 0):
                raise OSError(ctypes.get_errno(), f"no door for {p}")
            os.close(fd)
    LIBC.prctl(38, 1, 0, 0, 0)
    if LIBC.syscall(446, room, 0):
        raise OSError(ctypes.get_errno(), "could not lock the room")
    os.close(room)


class Step(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint16), ("yes", ctypes.c_uint8), ("no", ctypes.c_uint8), ("k", ctypes.c_uint32)]


class Steps(ctypes.Structure):
    _fields_ = [("n", ctypes.c_uint16), ("first", ctypes.POINTER(Step))]


def silence():
    """From here on no sockets (no net, and no way to ask a service outside the room to do what the room forbids), and no child may leave the group it is stopped with."""
    calls = (41, 425, 426, 427, 109, 112)  # socket, io_uring, setpgid, setsid
    steps = [Step(0x20, 0, 0, 0)] + [Step(0x15, len(calls) - i, 0, c) for i, c in enumerate(calls)] + [Step(0x06, 0, 0, 0x7FFF0000), Step(0x06, 0, 0, 0x00050000 | 13)]
    if LIBC.syscall(317, 1, 1, ctypes.byref(Steps(len(steps), (Step * len(steps))(*steps)))):  # for every thread there is
        raise OSError(ctypes.get_errno(), "could not take the sockets away")


SYSTEM = ["/usr", "/bin", "/lib", "/lib64", "/etc", "/opt", "/proc", "/sys", "/run", "/snap", "/var/lib"]


def around(path, *hide):
    """Everything beneath a folder except what is hidden. A list of doors, since a door opens all that lies behind it."""
    out, hide = [], [os.path.realpath(h) for h in hide]
    for name in sorted(os.listdir(path)):
        p = os.path.join(path, name)
        real = os.path.realpath(p)
        if real in hide:
            continue
        inside = [h for h in hide if h.startswith(real + "/")]
        out += around(p, *inside) if inside and not os.path.islink(p) else [] if inside else [p]
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    cut = a.index("--")
    doors, to = {"--read": [], "--write": []}, None
    for x in a[:cut]:
        if x in doors:
            to = doors[x]
        else:
            to.append(x)
    lock(SYSTEM + doors["--read"], doors["--write"])
    os.execvp(a[cut + 1], a[cut + 1:])
