"""Clips for the exam outside the code worlds: a real robot camera, a real hand-held camera and Unreal scenes, all with known positions.

    clips_outside.py fetch                the Unreal camera paths and pictures, member by member through range requests
    clips_outside.py build tum unreal     raw files -> clips/<name>.npz and clips/clips.json
    clips_outside.py check                is the geometry right: tracked points against poses and depth

The TUM archives come from https://cvg.cit.tum.de/rgbd/dataset/<freiburg2|freiburg3>/rgbd_dataset_<name>.tgz and are unpacked into raw/tum beforehand.
"""
import io
import json
import struct
import sys
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

OUT = Path("/home/yezus/agent/runs/lab/worlds/20261222/outside")
T, H, W = 200, 240, 320
HF_URL = "https://huggingface.co/datasets/theairlabcmu/tartanair2/resolve/main/"
TUM = ["freiburg2_pioneer_360", "freiburg2_pioneer_slam", "freiburg2_pioneer_slam2", "freiburg3_long_office_household", "freiburg3_walking_halfsphere"]
LENS = {"freiburg2": (520.9, 521.0, 325.1, 249.7, (0.2312, -0.7849, -0.0033, -0.0001, 0.9172)), "freiburg3": (535.4, 539.2, 320.1, 247.6, (0, 0, 0, 0, 0))}  # colour camera, 640x480, as the makers measured it
UNREAL = {"CastleFortress": ("castle", 2), "GothicIsland": ("gothic", 1), "Ruins": ("ruins", 1), "ForestEnv": ("forest", 2), "Downtown": ("city", 2)}  # short name, paths taken
DARK = {"GothicIsland/P006": (519, 567), "CastleFortress/P010": (1542, 1566)}  # frames that are black for seconds, found by looking
TUM_LICENCE = "CC BY 4.0 (TUM RGB-D benchmark, Sturm et al. 2012)"
UNREAL_LICENCE = "BSD-3-Clause on the dataset card, CC BY 4.0 on the project page (TartanAir V2, AirLab CMU)"


def turned(q):
    """Quaternions (n,4) x y z w -> rotation matrices."""
    x, y, z, w = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def halve(d):
    """Depth at half size: the mean of four where they lie on one surface, the nearest one otherwise, 0 where one is unknown."""
    b = np.stack([d[i::2, j::2] for i in (0, 1) for j in (0, 1)])
    lo, hi = b.min(0), b.max(0)
    return np.where(lo <= 0, 0, np.where(hi < 1.1 * lo, b.mean(0), lo)).astype(np.float16)


def save(name, rgb, depth, pos, rot, lens, **words):
    fx, fy, cx, cy = lens
    np.savez(OUT / "clips" / f"{name}.npz", rgb=np.stack(rgb), depth=np.stack(depth), pos=pos.astype(np.float32), rot=rot.astype(np.float32), fx=fx, fy=fy, cx=cx, cy=cy, **words)
    print(name, words["raw"], "lens", np.round(lens, 1), flush=True)


# ---- TUM RGB-D
def tum_lens(cam, lens=None):
    """Maps that take the lens' bending out and bring its middle, 5 pixels low as built, to the middle of the picture, as in a game: eyes are not told where it is.
    Zoomed in just enough that no border shows."""
    fx, fy, cx, cy, bend = lens or LENS[cam]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    for zoom in np.arange(1, 1.3, 0.004):
        K2 = np.array([[zoom * fx, 0, 319.5], [0, zoom * fy, 239.5], [0, 0, 1]])
        mx, my = cv2.initUndistortRectifyMap(K, np.array(bend, float), None, K2, (640, 480), cv2.CV_32FC1)
        if mx.min() > -0.5 and my.min() > -0.5 and mx.max() < 639.5 and my.max() < 479.5:
            break
    return mx, my, (zoom * fx / 2, zoom * fy / 2, 160, 120)


def path_at(g, t):
    """The measured path (rows: time, place, quaternion) at the times t."""
    k = np.searchsorted(g[:, 0], t).clip(1, len(g) - 1)
    s = ((t - g[k - 1, 0]) / (g[k, 0] - g[k - 1, 0])).clip(0, 1)[:, None]
    q1 = g[k, 4:] * np.sign((g[k, 4:] * g[k - 1, 4:]).sum(1, keepdims=True))
    return g[k - 1, 1:4] * (1 - s) + g[k, 1:4] * s, turned(g[k - 1, 4:] * (1 - s) + q1 * s)


def clock(c, g, times, gaps=(1, 3, 6)):
    """The robot's pictures carry times that are tens of ms late, unevenly, while its path is known at 300 Hz.
    For every picture the shift of its time at which points tracked to the pictures around it fit the path best; where it hardly moves, the clip's common shift."""
    shifts, grey = np.arange(-0.14, 0.061, 0.01), [cv2.cvtColor(p, cv2.COLOR_RGB2GRAY) for p in c["rgb"]]
    S = len(shifts)
    pos, rot = path_at(g, (times[:, None] + shifts).ravel())
    pos, rot, cost = pos.reshape(T, S, 3), rot.reshape(T, S, 3, 3), {}

    def one(t):
        for q0, q1, k in tracks(grey, t, smooth(c["depth"][t]), [k for k in gaps if t + k < T]):
            z = c["depth"][t][q0[:, 1].astype(int), q0[:, 0].astype(int)].astype(np.float64)
            X = np.stack([(q0[:, 0] - c["cx"]) / c["fx"] * z, (q0[:, 1] - c["cy"]) / c["fy"] * z, z], 1)
            X = np.einsum("aij,nj->ani", rot[t], X) + pos[t][:, None]
            p = np.einsum("bij,abni->abnj", rot[t + k], X[:, None] - pos[t + k][None, :, None])
            z = np.maximum(p[..., 2], 0.05)
            e = np.hypot(p[..., 0] / z * c["fx"] + c["cx"] - q1[:, 0], p[..., 1] / z * c["fy"] + c["cy"] - q1[:, 1])
            cost[t, t + k] = np.minimum(np.median(e, 2), 10)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, range(T - 1)))
    common = int(sum(np.diag(m) for m in cost.values()).argmin())
    at, lean = np.full(T, common), 0.03 * np.abs(np.arange(S) - common)
    for _ in range(30):
        was = at.copy()
        for t in range(T):
            at[t] = (lean + sum(m[:, at[b]] for (a, b), m in cost.items() if a == t) + sum(m[at[a]] for (a, b), m in cost.items() if b == t)).argmin()
        if (at == was).all():
            break
    return shifts[at], shifts[common]


def tum(seq):
    d, short = OUT / "raw/tum" / f"rgbd_dataset_{seq}", seq.replace("freiburg", "fr")
    read = lambda f: list(zip(*((float(a), b) for a, b in (l.split() for l in open(d / f) if l[0] != "#"))))
    (tr, fr), (td, fd), g = read("rgb.txt"), read("depth.txt"), np.loadtxt(d / "groundtruth.txt")
    tr, td = np.array(tr), np.array(td)
    near = np.abs(td[None] - tr[:, None])
    j, off = near.argmin(1), near.min(1)
    grid = np.arange(tr[0], tr[-1], 0.1)
    i = (np.abs(tr[None] - grid[:, None]) + 0.5 * off[None]).argmin(1)  # the picture nearest to the tick, rather one that has depth of the same moment
    k = np.searchsorted(g[:, 0], tr[i]).clip(1, len(g) - 1)
    ok = (np.abs(tr[i] - grid) < 0.07) & (np.diff(i, prepend=-1) > 0) & (g[k, 0] - g[k - 1, 0] < 0.15) & (g[k - 1, 0] <= tr[i]) & (tr[i] <= g[k, 0])
    mx, my, lens = tum_lens(seq.split("_")[0])

    def one(n):
        rgb = cv2.remap(cv2.imread(str(d / fr[i[n]])), mx, my, cv2.INTER_LINEAR)
        rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)[..., ::-1]
        if off[i[n]] > 0.02:
            return rgb, np.zeros((H, W), np.float16)
        return rgb, halve(cv2.remap(cv2.imread(str(d / fd[j[i[n]]]), cv2.IMREAD_UNCHANGED), mx, my, cv2.INTER_NEAREST) / 5000)

    at, made = 0, 0
    while at + T <= len(ok):
        if not ok[at:at + T].all():
            at += int(np.flatnonzero(~ok[at:at + T])[-1]) + 1
            continue
        n = np.arange(at, at + T)
        with ThreadPoolExecutor(8) as pool:
            rgb, depth = zip(*pool.map(one, n))
        lens4 = dict(zip(("fx", "fy", "cx", "cy"), lens))
        shift, common = clock(dict(rgb=rgb, depth=depth, **lens4), g, tr[i[n]])
        pos, rot = path_at(g, tr[i[n]] + shift)
        save(f"tum_{short}_{made}", rgb, depth, pos, rot, lens, source="TUM RGB-D " + seq, licence=TUM_LICENCE, time=tr[i[n]] + shift - tr[0],
             raw=f"{seq} {grid[at] - tr[0]:.1f} to {grid[at + T - 1] - tr[0]:.1f} s, no depth on {int((off[i[n]] > 0.02).sum())} ticks, pictures' clock off by {1000 * common:.0f} ms, 5 to 95% of pictures {1000 * np.percentile(shift, 5):.0f} to {1000 * np.percentile(shift, 95):.0f} ms")
        at, made = at + T, made + 1


# ---- TartanAir V2
class Far(io.RawIOBase):
    """A far file, read in blocks through range requests."""

    def __init__(self, url, block=1 << 20):
        import requests
        self.s, self.block, self.at, self.kept = requests.Session(), block, 0, {}
        self.s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=32, max_retries=5))
        r = self.s.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
        r.raise_for_status()
        self.url, self.size = r.url, int(r.headers["Content-Range"].split("/")[1])  # asked for once: the host counts look-ups, not reads

    def span(self, a, b):
        r = self.s.get(self.url, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=120)
        r.raise_for_status()
        assert r.status_code == 206 and len(r.content) == b - a
        return r.content

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.at

    def seek(self, o, how=0):
        self.at = (0, self.at, self.size)[how] + o
        return self.at

    def read(self, n=-1):
        n = min(n if n >= 0 else self.size, self.size - self.at)
        if n <= 0:
            return b""
        lo, hi = self.at // self.block, (self.at + n - 1) // self.block
        if any(i not in self.kept for i in range(lo, hi + 1)):
            raw = self.span(lo * self.block, min((hi + 1) * self.block, self.size))
            self.kept.update({i: raw[(i - lo) * self.block:(i - lo + 1) * self.block] for i in range(lo, hi + 1)})
        out = b"".join(self.kept[i] for i in range(lo, hi + 1))[self.at - lo * self.block:][:n]
        self.at += n
        return out

    def member(self, info):
        """One zip member in one request."""
        raw = self.span(info.header_offset, min(self.size, info.header_offset + info.compress_size + 30 + len(info.filename.encode()) + 400))
        a = 30 + sum(struct.unpack("<HH", raw[26:30]))
        raw = raw[a:a + info.compress_size]
        raw = zlib.decompressobj(-15).decompress(raw) if info.compress_type == 8 else raw
        assert raw[:4] == b"\x89PNG" and zlib.crc32(raw) == info.CRC
        return raw


def unreal_path(p):
    """Camera places and turns in a frame with z up. Theirs is north east down, their camera looks along its x with y right and z down."""
    x = np.loadtxt(p / "pose_lcam_front.txt")
    flip = np.array([1, -1, -1])
    pos, rot = x[:, :3] * flip, flip[:, None] * turned(x[:, 3:])[:, :, [1, 2, 0]]
    ahead = rot[:, :, 2]
    right = np.cross(ahead, [0, 0, 1])
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    level = np.stack([right, np.cross(ahead, right), ahead], 2)  # the same view without the roll
    return pos, rot, level


def unreal_windows():
    """The two levelest stretches of the levelest paths of every scene."""
    out = []
    for e, (_, most) in UNREAL.items():
        paths = []
        for p in sorted((OUT / "raw/tartanair2" / e / "Data_easy").glob("P*")):
            pos, rot, level = unreal_path(p)
            roll, pitch = np.degrees(np.arcsin(np.abs(rot[:, 2, 0]))), np.degrees(np.arcsin(np.abs(rot[:, 2, 2])))
            lo, hi = DARK.get(f"{e}/{p.name}", (0, 0))
            s = [(roll[a:a + T].max() + np.percentile(pitch[a:a + T], 95) / 2, a) for a in range(0, len(pos) - T + 1, 10) if a >= hi or a + T <= lo]
            one = min(s)
            two = min([k for k in s if abs(k[1] - one[1]) >= T] or [(1e9, 0)])
            paths.append((one[0] + two[0], p, sorted([one[1], two[1]])))
        for _, p, starts in sorted(paths, key=lambda k: k[0])[:most]:
            out += [(e, p, a) for a in starts]
    return out


def fetch():
    for e in UNREAL:
        if not list((OUT / "raw/tartanair2" / e / "Data_easy").glob("P*/pose_lcam_front.txt")):
            z = zipfile.ZipFile(Far(f"{HF_URL}{e}/Data_easy/imu.zip", 1 << 18))
            for n in z.namelist():
                if n.endswith("/pose_lcam_front.txt"):
                    to = OUT / "raw/tartanair2" / n
                    to.parent.mkdir(parents=True, exist_ok=True)
                    to.write_bytes(z.read(n))
    want = {}
    for e, p, a in unreal_windows():
        for kind, end in (("image", ""), ("depth", "_depth")):
            want.setdefault(f"{e}/Data_easy/{kind}_lcam_front.zip", []).extend(f"{e}/Data_easy/{p.name}/{kind}_lcam_front/{n:06d}_lcam_front{end}.png" for n in range(a, a + T))

    def zipped(item):
        far = Far(HF_URL + item[0])
        info, bytes_ = {i.filename: i for i in zipfile.ZipFile(far).infolist()}, 0
        def one(name):
            to = OUT / "raw/tartanair2" / name
            if not to.exists():
                to.parent.mkdir(parents=True, exist_ok=True)
                to.write_bytes(far.member(info[name]))
            return to.stat().st_size
        with ThreadPoolExecutor(8) as pool:
            print(item[0], len(item[1]), "members", round(sum(pool.map(one, item[1])) / 1e6), "MB", flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(zipped, want.items()))


def unreal():
    made = {}
    for e, p, a in unreal_windows():
        pos, rot, level = (x[a:a + T] for x in unreal_path(p))
        spin = np.einsum("tji,tjk->tik", rot, level)  # the level camera's axes in the real one: a turn within the picture
        worst = np.arcsin(np.abs(spin[:, 0, 1]).max())
        half = 320 / (np.cos(worst) + 0.75 * np.sin(worst))  # the widest 4:3 view that stays inside the square picture on every tick
        u, v = np.meshgrid((np.arange(640) + 0.5 - 320) * half / 320, (np.arange(480) + 0.5 - 240) * half / 320)

        def one(n):
            f = f"{a + n:06d}_lcam_front"
            mx, my = ((spin[n, r, 0] * u + spin[n, r, 1] * v + 319.5).astype(np.float32) for r in (0, 1))
            rgb = cv2.remap(cv2.imread(str(p / "image_lcam_front" / f"{f}.png")), mx, my, cv2.INTER_LINEAR)
            z = cv2.imread(str(p / "depth_lcam_front" / f"{f}_depth.png"), cv2.IMREAD_UNCHANGED)
            z = np.ascontiguousarray(z).view("<f4")[..., 0]
            return cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)[..., ::-1], halve(np.minimum(cv2.remap(z, mx, my, cv2.INTER_NEAREST), 1000))

        with ThreadPoolExecutor(8) as pool:
            rgb, depth = zip(*pool.map(one, range(T)))
        n = made[e] = made.get(e, -1) + 1
        f = 160 * 320 / half
        save(f"unreal_{UNREAL[e][0]}_{n}", rgb, depth, pos, level, (f, f, 160, 120), source="TartanAir V2 " + e, licence=UNREAL_LICENCE, raw=f"{e}/Data_easy/{p.name} frames {a} to {a + T - 1}, one frame a tick, roll of up to {np.degrees(worst):.0f} degrees taken out")


# ---- is it right?
def load(f):
    z = np.load(f)
    return {k: z[k] if z[k].ndim else z[k].item() for k in z.files}


def smooth(d, r=4, most=1.08):
    """Where the depth is known all around and has no edge."""
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    d = d.astype(np.float32)
    lo, hi = cv2.erode(d, k), cv2.dilate(d, k)
    ok = (lo > 0) & (hi < most * lo)
    ok[:r + 2], ok[-r - 2:], ok[:, :r + 2], ok[:, -r - 2:] = False, False, False, False
    return ok


def lift(c, t, uv):
    """Pixels (n,2) on picture t -> places in the clip's frame."""
    z = c["depth"][t][uv[:, 1].astype(int), uv[:, 0].astype(int)].astype(np.float64)
    p = np.stack([(uv[:, 0] - c["cx"]) / c["fx"] * z, (uv[:, 1] - c["cy"]) / c["fy"] * z, z], 1)
    return p @ c["rot"][t].T.astype(np.float64) + c["pos"][t]


def land(c, t, X):
    """Places (n,3) -> pixels on picture t and how far along its forward axis."""
    p = (X - c["pos"][t]) @ c["rot"][t].astype(np.float64)
    z = np.where(np.abs(p[:, 2:]) < 1e-6, 1e-6, p[:, 2:])
    return p[:, :2] / z * [c["fx"], c["fy"]] + [c["cx"], c["cy"]], p[:, 2]


def tracks(grey, t, where, gaps, most=0.3):
    """Corners of picture t followed from picture to picture, there and back. -> for every gap: where they were, where they are."""
    p0 = cv2.goodFeaturesToTrack(grey[t], 300, 0.01, 5, mask=where.astype(np.uint8))
    if p0 is None or not gaps:
        return []
    how, p, ok, out = dict(winSize=(15, 15), maxLevel=3, criteria=(3, 30, 0.01)), p0, np.ones(len(p0), bool), []
    for g in range(1, max(gaps) + 1):
        n, s, _ = cv2.calcOpticalFlowPyrLK(grey[t + g - 1], grey[t + g], p, None, **how)
        b, s2, _ = cv2.calcOpticalFlowPyrLK(grey[t + g], grey[t + g - 1], n, None, **how)
        ok, p = ok & (s[:, 0] > 0) & (s2[:, 0] > 0) & (np.linalg.norm(b - p, axis=2)[:, 0] < most), n
        ok &= ((n[:, 0] > 4) & (n[:, 0] < [W - 5, H - 5])).all(1)
        if g in gaps and ok.sum() > 4:
            out.append((p0[ok, 0] + 0.5, p[ok, 0] + 0.5, g))
    return out


def against_tracks(c, gaps=(10, 20, 30), every=10):
    """Points tracked through the pictures alone, against where poses and depth say they went. Rows: gap, pixel error, depth seen / depth told, how far from the middle."""
    grey, rows = [cv2.cvtColor(p, cv2.COLOR_RGB2GRAY) for p in c["rgb"]], []
    for t in range(0, T - max(gaps), every):
        for uv, q, g in tracks(grey, t, smooth(c["depth"][t]), gaps):
            to, z = land(c, t + g, lift(c, t, uv))
            ok = (z > 0.1) & (to > 4).all(1) & (to < [W - 4, H - 4]).all(1)
            uv, q, to, z = uv[ok], q[ok], to[ok], z[ok]
            seen = c["depth"][t + g][to[:, 1].astype(int), to[:, 0].astype(int)] / z
            rows.append(np.stack([np.full(len(z), g), np.linalg.norm(to - q, axis=1), seen, np.linalg.norm(uv - [160, 120], axis=1)], 1))
    return np.concatenate(rows) if rows else np.zeros((0, 4))


def table(rows, head):
    print(head)
    for g in (10, 20, 30):
        r = rows[rows[:, 0] == g]
        if len(r):
            s = r[(r[:, 2] > 0.8) & (r[:, 2] < 1.25), 2]
            print(f"   {g:2d} ticks apart: {len(r):6d} points, pixel error median {np.median(r[:, 1]):.2f} p75 {np.percentile(r[:, 1], 75):.2f}, outer third of the picture {np.median(r[r[:, 3] > 130, 1]) if (r[:, 3] > 130).any() else np.nan:.2f}"
                  f" | depth seen / told median {np.median(s):.3f}, off by median {100 * np.median(np.abs(s - 1)):.1f}%, within 5% {100 * np.mean(np.abs(s - 1) < 0.05):.0f}%")


if __name__ == "__main__":
    (OUT / "clips").mkdir(exist_ok=True)
    if sys.argv[1] == "fetch":
        fetch()
    if sys.argv[1] == "build":
        if "tum" in sys.argv[2:]:
            for seq in TUM:
                tum(seq)
        if "unreal" in sys.argv[2:]:
            unreal()
        index = {f.stem: {k: v for k, v in load(f).items() if k in ("source", "licence", "raw", "fx", "fy", "cx", "cy")} for f in sorted((OUT / "clips").glob("*.npz"))}
        json.dump(index, open(OUT / "clips/clips.json", "w"), indent=1)
    if sys.argv[1] == "check":
        by = {}
        with ThreadPoolExecutor(6) as pool:
            files = sorted((OUT / "clips").glob((sys.argv[2:] or ["*"])[0] + ".npz"))
            for f, r in zip(files, pool.map(lambda f: against_tracks(load(f)), files)):
                table(r, f.stem)
                by.setdefault(f.stem.rsplit("_", 1)[0], []).append(r)
        print("\nper source")
        for k, v in by.items():
            table(np.concatenate(v), k)
