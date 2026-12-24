"""Local stdio MCP tools. Run with /usr/bin/python3 -I -B from a trusted checkout."""

import base64
import ctypes as c
import errno
import fcntl
import json
import os
import re
import resource
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from select import POLLIN, poll

HOME = Path.home()
GPU = HOME / "venvs/gpu"
HUB = HOME / ".cache/huggingface/hub"
RECORDS = {"lab/decisions.jsonl", "lab/results.jsonl", "docs/STATE.md", "docs/FAILED.md", "RESEARCH.md"}
LIB = c.CDLL(None, use_errno=True)
SC = c.CDLL("libseccomp.so.2")
SC.seccomp_init.restype = c.c_void_p
if SC.seccomp_api_get() < 6:
    raise RuntimeError("libseccomp notification support required")


def checked(n):
    if n < 0:
        e = c.get_errno() if n == -1 else -n
        raise OSError(e, os.strerror(e))
    return n


def restrict(paths):
    # Landlock ABI 6+, x86-64. Mediate filesystem, TCP, abstract Unix sockets and signals.
    if os.uname().machine != "x86_64" or LIB.syscall(444, 0, 0, 1) < 6:
        raise RuntimeError("Landlock ABI 6 required")
    checked(LIB.prctl(38, 1, 0, 0, 0))  # no_new_privs
    rules = checked(LIB.syscall(444, struct.pack("QQQ", 65535, 3, 3), 24, 0))
    try:
        for path, access in paths:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                checked(LIB.syscall(445, rules, 1, struct.pack("=Qi", access, fd), 0))
            finally:
                os.close(fd)
        checked(LIB.syscall(446, rules, 0))
    finally:
        os.close(rules)


class Arg(c.Structure):
    _fields_ = [("arg", c.c_uint), ("op", c.c_int), ("a", c.c_ulonglong), ("b", c.c_ulonglong)]


def filter_calls(channel):
    ctx = c.c_void_p(SC.seccomp_init(0x7FFF0000))
    if not ctx:
        raise RuntimeError("seccomp init failed")
    deny, notify = 0x50000 | errno.EPERM, 0x7FC00000

    def rule(action, names, *args):
        for name in names.split():
            num = SC.seccomp_syscall_resolve_name(name.encode())
            if num < 0:
                raise RuntimeError(name)
            checked(SC.seccomp_rule_add(ctx, action, num, len(args), *args))

    # Restrict metadata operations outside Landlock's remit and alternate IPC/network paths.
    rule(
        deny,
        """ptrace process_vm_readv process_vm_writev pidfd_getfd perf_event_open bpf
        io_uring_setup io_uring_enter io_uring_register keyctl add_key request_key unshare setns
        mount move_mount open_tree fsopen fsmount open_by_handle_at userfaultfd
        chmod fchmod fchmodat fchmodat2 chown fchown lchown fchownat utime utimes futimesat utimensat
        setxattr lsetxattr fsetxattr removexattr lremovexattr fremovexattr
        msgget msgsnd msgrcv msgctl semget semctl semop semtimedop shmget shmat shmctl
        process_madvise process_mrelease kcmp""",
    )
    # libusb's udev listener uses NETLINK_KOBJECT_UEVENT. Keep all other protocols closed.
    rule(deny, "socket", Arg(0, 6, socket.AF_NETLINK))
    for family in range(socket.AF_INET + 1, socket.AF_NETLINK):
        rule(deny, "socket", Arg(0, 4, family))
    rule(deny, "socket", Arg(0, 4, socket.AF_NETLINK), Arg(2, 1, 15))
    rule(
        deny,
        "socket",
        Arg(0, 4, socket.AF_NETLINK),
        Arg(1, 1, socket.SOCK_RAW | socket.SOCK_CLOEXEC | socket.SOCK_NONBLOCK),
    )
    rule(deny, "socket", Arg(0, 4, socket.AF_INET), Arg(1, 7, 15, socket.SOCK_SEQPACKET))
    for kind in range(16):
        if kind not in (socket.SOCK_STREAM, socket.SOCK_SEQPACKET):
            rule(deny, "socket", Arg(0, 2, socket.AF_NETLINK), Arg(1, 7, 15, kind))
    rule(deny, "sendto", Arg(4, 1, 0))
    for name, i in (("sendmsg", 2), ("sendmmsg", 3)):
        rule(deny, name, Arg(i, 7, 0x20000000, 0x20000000))  # MSG_FASTOPEN
    rule(notify, "bind listen connect")
    rule(notify, "openat", Arg(2, 4, os.O_WRONLY | os.O_CREAT | os.O_TRUNC), Arg(3, 4, 0o666))
    rule(notify, "openat", Arg(2, 4, os.O_RDONLY))
    checked(SC.seccomp_load(ctx))
    listener = checked(SC.seccomp_notify_fd(ctx))
    socket.send_fds(channel, [b"x"], [listener])
    channel.close()
    os.close(listener)


def duplicate(pid, fd):
    task = os.pidfd_open(pid, os.O_EXCL)  # PIDFD_THREAD
    try:
        handle = checked(LIB.syscall(438, task, fd, 0))
    finally:
        os.close(task)
    try:
        return socket.socket(fileno=handle)
    except Exception:
        os.close(handle)
        raise


def memory(pid, address, size):
    with open(f"/proc/{pid}/mem", "rb", buffering=0) as mem:
        return os.pread(mem.fileno(), size, address)


def broker(listener, ports):
    # TCP requests use copied addresses and duplicated sockets, never CONTINUE.
    req = c.create_string_buffer(80)
    if SC.seccomp_notify_receive(listener, req) < 0:
        return
    token, pid, _, nr, _, _, fd, arg, length = struct.unpack_from("QIIiIQQQQ", req)
    err, flags, sent = errno.EPERM, 0, False
    try:
        if SC.seccomp_notify_id_valid(listener, c.c_uint64(token)) < 0:
            return
        if nr == 257:
            # CUDA queries /proc and names its threads. Inject only the requesting task's own files.
            path = memory(pid, arg, 64).split(b"\0", 1)[0]
            match = re.fullmatch(rb"/proc/self/task/([0-9]+)/comm", path)
            if match and length != os.O_RDONLY:
                target = os.open(f"/proc/{pid}/task/{int(match[1])}/comm", os.O_WRONLY)
            elif length == os.O_RDONLY and path in (b"/proc/self/maps", b"/proc/self/status", b"/proc/self/cmdline"):
                target = os.open(f"/proc/{pid}/" + os.path.basename(path).decode(), os.O_RDONLY)
            else:
                err, flags = 0, 1  # normal openat under Landlock
                return
            try:
                fcntl.ioctl(listener, 0x40182103, struct.pack("QIIII", token, 2, target, 0, 0))
                sent = True
            finally:
                os.close(target)
            return
        if fd > 2**31 - 1:
            return
        with duplicate(pid, fd) as s:
            if s.family == socket.AF_NETLINK and nr == 49:
                s.bind((0, 2))  # udev broadcast group
                err = 0
                return
            if s.family == socket.AF_UNIX:
                # Let Landlock mediate binds (including CUDA abstract endpoints). No external connects.
                if nr == 49:
                    err, flags = 0, 1
                elif nr == 50:
                    s.listen(min(arg, 4096))
                    err = 0
                return
            if s.family != socket.AF_INET or s.type != socket.SOCK_STREAM:
                return
            if nr == 50:  # listen
                host, port = s.getsockname()
                if host == "127.0.0.1" and port >= 1024:
                    s.listen(min(arg, 4096))
                    ports[port] = (pid, fd)
                    err = 0
            elif length == 16:
                addr = memory(pid, arg, 16)
                if addr[:2] != b"\x02\0" or addr[4:8] != b"\x7f\0\0\1":
                    return
                port = int.from_bytes(addr[2:4], "big")
                dest = ("127.0.0.1", port)
                if nr == 49 and (port == 0 or port >= 1024):
                    s.bind(dest)
                    err = 0
                elif nr == 42 and port in ports:
                    with duplicate(*ports[port]) as peer:
                        if peer.getsockname() == dest and peer.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN):
                            blocking = os.get_blocking(s.fileno())
                            if blocking:
                                s.settimeout(1.0)
                            try:
                                err = s.connect_ex(dest)
                            finally:
                                if blocking:
                                    s.setblocking(True)
    except (OSError, OverflowError, ValueError) as e:
        err = getattr(e, "errno", None) or errno.EPERM
    finally:
        if not sent:
            SC.seccomp_notify_respond(listener, struct.pack("QqiI", token, 0, -err, flags))


def cleanup():
    # As a subreaper we own every direct child, including adopted detached grandchildren.
    while True:
        try:
            if os.waitpid(-1, os.WNOHANG)[0]:
                continue
        except ChildProcessError:
            return
        for pid in Path("/proc/thread-self/children").read_text().split():
            try:
                os.kill(int(pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.01)


def run(args, seconds, limit, paths, env):
    parent, child = socket.socketpair()

    def sandbox():
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        restrict(paths)
        filter_calls(child)

    listener = None
    proc = None
    data = bytearray()
    ports = {}
    deadline = time.monotonic() + seconds
    try:
        proc = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
            pass_fds=(child.fileno(),),
            preexec_fn=sandbox,
        )
        child.close()
        _, (listener,), *_ = socket.recv_fds(parent, 1, 1)
        wait = poll()
        wait.register(listener, POLLIN)
        wait.register(proc.stdout, POLLIN)
        wait.register(SUPERVISOR, POLLIN)
        while proc.poll() is None:
            if time.monotonic() >= deadline:
                return 124, bytes(data), "timeout"
            for fd, flags in wait.poll(100):
                if fd == SUPERVISOR:
                    raise SystemExit
                if fd == listener:
                    if flags & POLLIN:
                        broker(listener, ports)
                    continue
                chunk = os.read(fd, 65536)
                if not chunk:
                    wait.unregister(fd)
                data.extend(chunk[: max(0, limit + 1 - len(data))])
        os.set_blocking(proc.stdout.fileno(), False)
        while len(data) <= limit and (chunk := proc.stdout.read(65536)):
            data.extend(chunk)
        return proc.returncode, bytes(data[:limit]), "truncated" if len(data) > limit else ""
    finally:
        parent.close()
        child.close()
        if listener is not None:
            os.close(listener)
        if proc:
            proc.stdout.close()
        cleanup()


def record_paths(work):
    files = [work / name for name in sorted(RECORDS)]
    if not all(p.is_file() and p.resolve() == p and p.stat().st_nlink == 1 for p in files):
        raise RuntimeError("Unexpected research record path")
    return files


def director_scope(repo, work, out, mode):
    root = repo / "runs/lab/director"
    if not re.fullmatch(r"[\w.-]+/round-\d+/(plan|review|experiment|audit)/evidence", str(out.relative_to(root))):
        raise ValueError("invalid director step")
    current = out.parents[1]
    if (
        work != current / "work"
        or work.resolve() != work
        or out.resolve() != out
        or mode not in ("read", "write")
        or (mode == "write" and out.parent.name != "experiment")
    ):
        raise ValueError("invalid director workspace or mode")
    card, paths = None, []
    if mode == "write":
        grant = current / "contract.json"
        if grant.is_symlink() or not grant.is_file():
            raise ValueError("missing director contract")
        contract = json.loads(grant.read_text())
        resource, card = contract["resource"], contract["card"]
        if resource == "cpu":
            if card is not None:
                raise ValueError("unexpected GPU for CPU task")
        elif resource not in ("gpu", "game") or type(card) is not int or card not in range(3):
            raise ValueError("invalid director resource grant")
        if resource == "game":
            for name, access in (("sm64.us.strict", 5), ("manifest.json", 4)):
                file = repo / "binaries" / name
                if not file.is_file() or file.resolve() != file:
                    raise ValueError("missing strict game binary or manifest")
                paths.append((file, access))
    for folder in current.parent.glob("round-*"):
        if not re.fullmatch(r"round-\d+", folder.name):
            continue
        if folder != current and int(folder.name[6:]) >= int(current.name[6:]):
            continue
        for path in (folder / "work", folder / "experiment/evidence"):
            if path not in (work, out) and path.is_dir() and path.resolve() == path:
                paths.append((path, 13))
    return card, paths


def policy(repo, work, out, mode, temp):
    directed = out.is_relative_to(repo / "runs/lab/director")
    if (
        not out.is_relative_to(repo / "runs")
        or out == repo / "runs"
        or repo.is_relative_to(work)
        or (work.is_relative_to(repo) and not directed)
        or not out.is_dir()
    ):
        raise ValueError("unsafe directories")
    card, paths = director_scope(repo, work, out, mode) if directed else (None, [])
    os.chdir(work)
    for name in (
        "/usr /etc/ld.so.cache /etc/alternatives /etc/passwd /etc/group /etc/fonts /etc/glvnd /etc/OpenCL "
        "/etc/localtime /etc/os-release /sys /proc/cpuinfo /proc/meminfo /proc/driver/nvidia /proc/stat "
        "/proc/devices /proc/version /proc/loadavg /proc/filesystems /proc/sys /proc/self"
    ).split():
        paths.append((name, 13 if Path(name).is_dir() else 4))
    for name in ("null", "zero", "random", "urandom"):
        paths.append((f"/dev/{name}", 6))
    devices = []
    if not directed:
        devices = [*Path("/dev").glob("nvidia*"), *Path("/dev/dri").glob("*")]
    elif card is not None:
        devices = [Path("/dev") / name for name in (f"nvidia{card}", "nvidiactl", "nvidia-modeset", "nvidia-uvm")]
    for dev in devices:
        if dev.is_char_device():
            paths.append((dev, 32774))
    stars = repo / "runs/lab/stars/blank01"
    source = stars if out.is_relative_to(stars) else repo / "runs"
    sources = [] if directed else [source, repo / ".git", repo / "binaries"]
    if directed or out.is_relative_to(stars):
        # Keep assisted gameplay, evaluation histories and saved files outside the learner.
        clean = repo / "runs/lab/independent/20261220"
        for i in range(3):
            probe = clean / f"probe{i}"
            paths.extend(
                (probe / name, 4)
                for name in (
                    "inputs.npy",
                    "rgb.npy",
                    "labels.npy",
                    "actions.npz",
                    "wire.npz",
                    "run.json",
                    "verification.json",
                    "overview.jpg",
                )
                if (probe / name).is_file() and (not directed or (probe / name).resolve() == probe / name)
            )
        for name in ("brain.pt", "goals.json", "protocol.md"):
            path = clean / name
            if not directed or (path.is_file() and path.resolve() == path):
                paths.append((path, 4))
    for path in (GPU, HUB, *sources, work, out):
        paths.append((path, 13))
    for path in [work, out, temp] if mode == "write" else [temp]:
        paths.append((path, 0x77BF))  # regular files, directories, pipes, links and sockets
    if mode == "director":
        paths.extend((path, 2 | 16384) for path in record_paths(work))  # write and truncate in place only
    # multiprocessing.heap otherwise writes to the host-wide /dev/shm even with TMPDIR set.
    (Path(temp) / "sitecustomize.py").write_text("import multiprocessing.heap as h\nh.Arena._dir_candidates = []\n")
    nitrogen = repo / "extern/NitroGen"
    if not directed and (nitrogen / "nitrogen").is_dir():
        paths.append((nitrogen, 8))
        paths.append((nitrogen / "nitrogen", 13))
    env = dict(
        PATH=f"{GPU}/bin:/usr/bin:/bin",
        HOME=temp,
        TMPDIR=temp,
        PYTHONPATH=f"{temp}:{work}" if directed else f"{temp}:{nitrogen}",
        LAB_ROOT=repo,
        LAB_OUT=out,
        LANG="C.UTF-8",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_CACHE=HUB,
        HF_HUB_OFFLINE="1",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        GIT_OPTIONAL_LOCKS="0",
        GIT_TERMINAL_PROMPT="0",
    )
    if directed:
        env.update(
            SELF_PLAY=clean, DIRECTOR_ROUND=out.parents[1], CUDA_VISIBLE_DEVICES="" if card is None else str(card)
        )
    elif out.is_relative_to(stars):
        env.update(STAR_LAB=stars, SELF_PLAY=clean)
        parts = out.relative_to(stars).parts
        if len(parts) >= 3 and (stars / parts[0] / "competition.json").is_file():
            job = stars / parts[0] / parts[1]
            if job.name != "field" or out != job / "evidence":
                paths.remove((repo / "binaries", 13))
                env["CUDA_VISIBLE_DEVICES"] = ""
            if job.name == "audit":
                # Inspect raw play independently before seeing the authors' interpretations.
                paths.remove((stars, 13))
                paths.extend((p, 13) for p in stars.glob("round-*") if p.name < parts[0] and not p.is_symlink())
                paths.append((job, 13))
                field = job.parent / "field/evidence"
                for record in field.rglob("run.json"):
                    if record.resolve() == record:
                        for key in (
                            "inputs.npy",
                            "rgb.npy",
                            "actions.npz",
                            "wire.npz",
                            "verification.json",
                            "run.json",
                        ):
                            f = record.parent / key
                            if f.resolve() == f and f.is_file():
                                paths.append((f, 4))
            if job.name.startswith("build-"):
                gpu = json.loads((job / "state.json").read_text())["gpu"]
                if type(gpu) is not int or gpu not in range(3):
                    raise ValueError("invalid build GPU lease")
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                env["OMP_NUM_THREADS"] = env["OPENBLAS_NUM_THREADS"] = "8"
    return paths, env


def schema(name, description, fields, required):
    return dict(
        name=name,
        description=description,
        inputSchema=dict(type="object", properties=fields, required=[required], additionalProperties=False),
    )


TOOLS = [
    schema(
        "command",
        "Run Bash here. Use python (GPU venv). Evidence goes to $LAB_OUT. No background tasks. "
        "The owner monitors public progress on a live dashboard. Report meaningful checkpoints and uncertainties.",
        dict(cmd=dict(type="string"), timeout_seconds=dict(type="integer", minimum=1, maximum=1500)),
        "cmd",
    ),
    schema("image", "View a PNG, JPEG, GIF or WebP file up to 6 MiB.", dict(path=dict(type="string")), "path"),
]


def call(params, paths, env):
    # Re-evaluate before each call. The first inspection stays available for comparison.
    out = Path(env["LAB_OUT"])
    report = out / "first_read.md"
    if out.parent.name == "audit" and "STAR_LAB" in env:
        archive = (env["STAR_LAB"], 13)
        if archive not in paths and report.resolve() == report and report.is_file() and report.stat().st_size:
            paths.append(archive)
    args = params["arguments"]
    if params["name"] == "command":
        timeout = args.get("timeout_seconds", 120)
        if type(timeout) is not int or not 1 <= timeout <= 1500 or not isinstance(args["cmd"], str):
            raise ValueError("invalid command or timeout")
        code, raw, status = run(["/bin/bash", "--noprofile", "--norc", "-c", args["cmd"]], timeout, 65536, paths, env)
        text = f"exit {code} {status}\n" + raw.decode("utf-8", "replace")
        return dict(content=[dict(type="text", text=text)], isError=code != 0)
    if params["name"] == "image" and isinstance(args["path"], str):
        limit = 6 << 20
        code, raw, status = run(["/usr/bin/head", "-c", str(limit + 1), "--", args["path"]], 15, limit, paths, env)
        for prefix, mime in [
            (b"\x89PNG\r\n\x1a\n", "png"),
            (b"\xff\xd8\xff", "jpeg"),
            (b"GIF8", "gif"),
            (b"RIFF", "webp"),
        ]:
            if code == 0 and not status and raw.startswith(prefix) and (mime != "webp" or raw[8:12] == b"WEBP"):
                return dict(content=[dict(type="image", mimeType="image/" + mime, data=base64.b64encode(raw).decode())])
        raise ValueError("image unavailable, oversized or unsupported")
    raise ValueError("unknown tool")


def review_notice(out, seen):
    """Point the implementer at a new, supervisor-owned comment before the lock."""
    if (out / "protocol.sha256").exists():
        return []
    result = []
    for note in sorted(out.parent.glob("review-[0-9][0-9].md")):
        if note.name not in seen and note.is_file() and not note.is_symlink():
            seen.add(note.name)
            result.append(
                dict(
                    type="text",
                    text=f"New pre-lock review at $LAB_OUT/../{note.name}. "
                    "Read before locking. Advisory only. Do not change a locked experiment.",
                )
            )
    return result


def main():
    if len(sys.argv) != 5 or sys.argv[4] not in ("read", "write", "director", "neon"):
        raise SystemExit("usage: lab_tools.py REPO WORKSPACE OUTPUT read|write|director|neon")
    previews = None
    seen_reviews = set()
    if sys.argv[4] == "neon":
        # The Google CLI offloads MCP image content. Let its read_file see only copies in the empty CLI workspace.
        previews = Path.cwd() / "previews"
        previews.mkdir(exist_ok=True)
        TOOLS[1]["description"] += " Returns a private preview path. Open it with read_file."
        TOOLS.append(
            schema(
                "progress",
                "Send a brief public progress update to the owner dashboard.",
                dict(message=dict(type="string", maxLength=1200)),
                "message",
            )
        )
    if sys.argv[4] == "director" and (Path(sys.argv[3]).parent / "postlock.md").is_file():
        TOOLS[0]["description"] += (
            " A public peer review is available at $LAB_OUT/../postlock.md. Consider it after the independent "
            "audit as optional input for future work only. It cannot change the study or its outcome."
        )
    checked(LIB.prctl(36, 1, 0, 0, 0))  # PR_SET_CHILD_SUBREAPER
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    with tempfile.TemporaryDirectory(prefix="lab-tools-", dir="/tmp") as temp:
        mode = "write" if previews else sys.argv[4]
        paths, env = policy(*(Path(x).resolve(strict=True) for x in sys.argv[1:4]), mode, temp)
        for line in sys.stdin.buffer:
            req = json.loads(line)
            if "id" not in req:
                continue
            rep = dict(jsonrpc="2.0", id=req["id"])
            try:
                match req["method"]:
                    case "initialize":
                        result = dict(
                            protocolVersion=req["params"]["protocolVersion"],
                            capabilities={"tools": {}},
                            serverInfo=dict(name="lab-tools", version="1"),
                        )
                    case "tools/list":
                        result = dict(tools=TOOLS)
                    case "tools/call":
                        params = req["params"]
                        if previews and params["name"] == "progress":
                            result = dict(content=[dict(type="text", text="Update received.")])
                        else:
                            result = call(params, paths, env)
                        if previews and params["name"] == "image":
                            picture = result["content"][0]
                            ext = picture["mimeType"].split("/")[-1]
                            with tempfile.NamedTemporaryFile(dir=previews, suffix="." + ext, delete=False) as f:
                                f.write(base64.b64decode(picture["data"]))
                            result = dict(content=[dict(type="text", text=f.name)])
                        elif previews:
                            result["content"].extend(review_notice(Path(sys.argv[3]), seen_reviews))
                    case "ping":
                        result = {}
                    case _:
                        raise ValueError("unknown method")
                rep["result"] = result
            except Exception as e:
                rep["error"] = dict(code=-32603, message=str(e))
            print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    SUPERVISOR = os.pidfd_open(os.getppid())
    main()
