from collections import deque
import hashlib
import multiprocessing as mp
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch

from couch.adapter.base import CELLS
from couch.adapter.doom import BUTTONS, FAILS, TELEM, Doom, action as doom_action
from couch.adapter.sm64_process import kill_children_with_parent
from couch.agent.one import EVENTS, NSC, weights_hash
from couch.configs import load

REPO = Path(__file__).resolve().parents[2]
CFG = load("doom")
STICK = CELLS
STILL = 12
NB = len(BUTTONS)
ACTION_MASK = np.array([b in CFG.get("action_buttons", BUTTONS) for b in BUTTONS], bool)
META_MASK = np.array([b in CFG.get("meta_buttons", ()) for b in BUTTONS], bool)
ROLE = {role: name for name, role in CFG["counters"].items()}
OBJECTIVE, PROGRESS, HURT = (EVENTS.index(k) for k in ("objective", "progress", "hurt"))
PERIOD = 6000.0  # 10-minute deathmatch at 10 Hz
UNREAD_FRAGS = -999
CTX = mp.get_context("spawn")

# Freedoom 320x240 status bar geometry (y=208..239) and 4-level visual glyph bitmaps ('.':0, ':':1, 'o':2, '#':3).
# Strictly visual font shapes read off the rendered RGB screen (H1: zero telemetry used to build or run the reader).
BAR_Y0 = 208
STATIC_ROWS = np.array([0, 1, 2, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31], dtype=np.int64)
BAR_PROFILE = np.array(
    [0.074, -0.263, -0.197, -0.088, -0.126, 0.675, 0.310, 0.015,
     0.101, 0.102, 0.141, 0.102, 0.005, -0.281, -0.188, -0.382],
    dtype=np.float32,
)
BAR_PROFILE = BAR_PROFILE / np.linalg.norm(BAR_PROFILE)

_GLYPH_CHARS = {".": 0.0, ":": 1.0, "o": 2.0, "#": 3.0}
_GLYPHS_RAW = {
    0: ":::.::::..:./::::o###:.../.::o#####:../::##o#####:./.o##oooo##o./:###oo:o###:/:#o#o::o#oo:/:oo#o::o#oo:/:o###::o#oo:/:o#o#oo##oo:/.:o######o:./.:oo####oo:./..:ooo#oo:../...::oo::..:/..::::::..::",
    1: ":::..::::::./:::.:o###:../.:.:#####:../:.:######:../...:o###o:.:/....:o##o:../...::o##o:../:..::o##o:.:/....:o##o:.:/....:o#oo:.:/....:o#oo:.:/...::o##o:.:/....:oo#o:.:/....:oooo:.:/..::::::::.:",
    2: ":::::::...:./:######o:.../:o#######:../:ooooo####:./:::::oo####:/.....::o###:/...::::o###:/:..:::oo##o:/....::o##oo:/....:o##oo:./...:o##o#o:./..:o#######:/.:o########:/:oooooooooo:/::::::::::::",
    3: "::::::::..:./:#######o:../:o########:./:oooo######:/::::::o#o##:/.:::::o###o:/.:o######oo:/::o#######o./.:ooooo###o:/.:::::oo###:/:::::o####o:/:######o#oo:/:o#o###oo::./:ooo:o::::../::::::::...:",
    4: ":::::.:::::./:####:####:./:o#oo:####:./:oooo:o###:./:oooo:o##o:./:o#oo:o##o:./:o#o#ooo#oo:/::ooo#oo###:/.::oooo##oo:/..:::oo##oo:/...:::o##o::/...:.:o#oo:./.....:oooo:./....::o:oo:./..:::::::::.",
    5: "::::::::::::/:##########:/:#o####o###:/:###oooooo#:/:o###:::::::/:o######o.../:o##o####:../:oooooo###::/:::::::o##o:/......ooo#o:/:::::o##oo::/:o######o::./:oo##ooo::../::o:oo:::..:/:::::::...::",
    6: ":::..::::::./::::o#####:./.::o######:./::##oooooo:./.o#ooo:::::./:####::::.../:########:../:o####o###o:/:o###ooo###:/:o#oo::o#oo:/:ooooo:o#oo:/.:oo####ooo:/.::oo#ooo::./..::oo::::../..:::::::..:",
    7: "::::::::::::/:##########:/:###o#oo###:/:ooooooo###:/:::::::o##o:/......:o#oo:/...:::#o##o:/:..::##o#o::/...:####oo:./..:####oo:../.:##ooo::..:/.:##oo::..::/.:o#oo:..:::/.:oooo:.::::/.::::::.::::",
    8: ":::::::::.:./:::######:../.:o##ooo##:./:###oooo###:/:o##o::o###:/::o##oo###o:/.:o#o###oo:./:.o#o####o../.:#oooo###::/:###o::o###:/:oo##o:oo##:/::oo###oooo:/.::o##o#oo:./..:::ooo::../..:::::::..:",
    9: ":::::::::.:./:::######:../.:########:./:o###oooo#o./:o##oo:ooo#:/:o###oooo##:/:o######o##:/::oo#####oo:/..::ooo##oo:/...:::o#oo:./....oo#ooo:./...:oo#o::../..:o##o::..:/.:oooo::..::/.::::::..:::",
    "-": "............/............/............/............/............/::::::::::../:########:../:oooooooo:../::::::::::../............/............/............/............/............/............",
}


def _decode_glyph(spec: str) -> np.ndarray:
    rows = [[_GLYPH_CHARS[c] for c in line] for line in spec.split("/")]
    arr = np.asarray(rows, dtype=np.float32).ravel()
    arr = arr - arr.mean()
    return arr / np.linalg.norm(arr)


_DIGIT_TEMPLATES = np.stack([_decode_glyph(_GLYPHS_RAW[d]) for d in range(10)], axis=0)  # (10, 180)
_MINUS_TEMPLATE = _decode_glyph(_GLYPHS_RAW["-"])  # (180,)
HUD_READER_HASH = hashlib.sha256(
    _DIGIT_TEMPLATES.tobytes() + _MINUS_TEMPLATE.tobytes() + BAR_PROFILE.tobytes()
).hexdigest()


def _resolve_asset(rel: str | Path) -> Path:
    """Resolve an untracked asset path inside this repo or, for git worktrees, the shared parent repo."""
    rel = Path(rel)
    if rel.is_absolute():
        return rel
    local = REPO / rel
    if local.exists():
        return local
    git_marker = REPO / ".git"
    if git_marker.is_file():
        line = git_marker.read_text().strip()
        if line.startswith("gitdir:"):
            gitdir = Path(line.split(":", 1)[1].strip())
            if not gitdir.is_absolute():
                gitdir = (REPO / gitdir).resolve()
            # <main_repo>/.git/worktrees/<name> -> parents[2] is <main_repo>
            for ancestor in gitdir.parents:
                if ancestor.name == ".git":
                    cand = ancestor.parent / rel
                    if cand.exists():
                        return cand
    return local


class DoomHudReader:
    """100% pixel-only Doom 320x240 RGB HUD, palette-flash, and death-screen reader (H1 strict).

    Reads AMMO, HEALTH, FRAGS, ARMOR from the rendered bottom status bar using palette-invariant
    zero-mean unit-norm template correlation on the red channel, and decomposes the neutral-grey
    status bar top bevel (y=208) into orthogonal red pain tint and gold pickup tint signals.
    """

    AMMO_XS = (5, 18, 31)
    HEALTH_XS = (51, 64, 77)
    FRAG_XS = (112, 125)
    FRAG_MINUS_X = 109
    ARMOR_XS = (182, 195, 208)

    def _read_slot(self, r_bar: np.ndarray, bg: np.ndarray, x0: int):
        patch = r_bar[:, 3:18, x0:x0 + 12].reshape(len(r_bar), -1)  # (N, 180)
        strength = np.percentile(patch - bg, 92, axis=1)
        p_zm = patch - patch.mean(axis=1, keepdims=True)
        p_norm = np.linalg.norm(p_zm, axis=1, keepdims=True)
        scores = (p_zm / np.maximum(p_norm, 1e-6)) @ _DIGIT_TEMPLATES.T
        best = scores.argmax(axis=1)
        best_s = scores[np.arange(len(r_bar)), best]
        present = (strength >= 4.0) & (best_s >= 0.65)
        return np.where(present, best, -1), best_s, strength

    def _read_uint(self, r_bar: np.ndarray, bg: np.ndarray, xs: tuple[int, ...], bar_ok: np.ndarray) -> np.ndarray:
        cols = [self._read_slot(r_bar, bg, x)[0] for x in xs]
        out = np.full(len(r_bar), -1, dtype=np.int32)
        for i in np.flatnonzero(bar_ok):
            digs = [int(c[i]) for c in cols]
            while digs and digs[0] == -1:
                digs.pop(0)
            if digs and all(d >= 0 for d in digs):
                val = 0
                for d in digs:
                    val = val * 10 + d
                out[i] = val
        return out

    def _read_frags(self, r_bar: np.ndarray, bg: np.ndarray, bar_ok: np.ndarray) -> np.ndarray:
        d1, _, _ = self._read_slot(r_bar, bg, self.FRAG_XS[1])
        d0, s0, _ = self._read_slot(r_bar, bg, self.FRAG_XS[0])
        pm = r_bar[:, 3:18, self.FRAG_MINUS_X:self.FRAG_MINUS_X + 12].reshape(len(r_bar), -1)
        pm_zm = pm - pm.mean(axis=1, keepdims=True)
        m_score = (pm_zm / np.maximum(np.linalg.norm(pm_zm, axis=1, keepdims=True), 1e-6)) @ _MINUS_TEMPLATE
        m_str = np.percentile(pm - bg, 92, axis=1)
        is_minus = (m_str >= 4.0) & (m_score >= 0.65) & (m_score > s0)
        out = np.full(len(r_bar), UNREAD_FRAGS, dtype=np.int32)
        for i in np.flatnonzero(bar_ok):
            if d1[i] < 0:
                continue
            if is_minus[i]:
                out[i] = -int(d1[i])
            elif d0[i] >= 0:
                out[i] = int(d0[i]) * 10 + int(d1[i])
            else:
                out[i] = int(d1[i])
        return out

    def __call__(self, frames: np.ndarray) -> dict[str, np.ndarray]:
        arr = np.asarray(frames, dtype=np.uint8)
        if arr.ndim == 3:
            arr = arr[None]
        if arr.ndim != 4 or arr.shape[1:] != (240, 320, 3):
            raise ValueError(f"DoomHudReader expects (N, 240, 320, 3) uint8 RGB frames, got {arr.shape}")
        n = len(arr)
        lum = arr[:, ::4, ::4].reshape(n, -1).mean(1)
        extreme_lum = (lum < 12.0) | (lum > 250.0)

        bar = arr[:, BAR_Y0:240, :, :]
        r_bar = bar[:, :, :, 0].astype(np.float32)

        # Verify status bar structural presence via its 16 static (digit-free) rows
        prof = r_bar[:, STATIC_ROWS, :140].mean(axis=2)
        prof_zm = prof - prof.mean(axis=1, keepdims=True)
        prof_std = prof.std(axis=1)
        bar_corr = (prof_zm / np.maximum(np.linalg.norm(prof_zm, axis=1, keepdims=True), 1e-6)) @ BAR_PROFILE
        bar_ok = (~extreme_lum) & (bar_corr > 0.85) & (prof_std > 1.0)
        dark = ~bar_ok

        # Recessed panel local backgrounds (row 2 of status bar = y=210, always empty panel interior)
        bg_ammo = np.median(r_bar[:, 2, 5:43], axis=1, keepdims=True)
        bg_hp = np.median(r_bar[:, 2, 51:89], axis=1, keepdims=True)
        bg_frag = np.median(r_bar[:, 2, 108:138], axis=1, keepdims=True)
        bg_arm = np.median(r_bar[:, 2, 182:220], axis=1, keepdims=True)

        ammo = self._read_uint(r_bar, bg_ammo, self.AMMO_XS, bar_ok)
        health = self._read_uint(r_bar, bg_hp, self.HEALTH_XS, bar_ok)
        armor = self._read_uint(r_bar, bg_arm, self.ARMOR_XS, bar_ok)
        frags = self._read_frags(r_bar, bg_frag, bar_ok)

        # Orthogonal RGB palette tint decomposition on the neutral-grey status bar top border (y=208):
        # pure red pain flash keeps G==B while raising R-G; pure gold pickup flash raises G-B with small R-G (~0.26*(G-B)).
        y208 = bar[:, 0, :, :].astype(np.float32).mean(axis=1)  # (N, 3)
        gold = np.where(bar_ok, np.maximum(0.0, y208[:, 1] - y208[:, 2]), 0.0).astype(np.float32)
        pain = np.where(bar_ok, np.maximum(0.0, (y208[:, 0] - y208[:, 1]) - 0.26 * gold), 0.0).astype(np.float32)

        dead = bar_ok & (health == 0)
        return dict(
            bar_ok=bar_ok,
            dark=dark,
            health=health,
            armor=armor,
            ammo=ammo,
            frags=frags,
            pain=pain,
            gold=gold,
            dead=dead,
        )


class DoomEventTracker:
    """Temporal state machine turning pure-pixel HUD readings into deaths, objective, progress, and hurt events."""

    def __init__(self, n: int, death_hold: int = 2, frag_hold: int = 2, frag_step_max: int = 5):
        self.n = int(n)
        self.death_hold = int(death_hold)
        self.frag_hold = int(frag_hold)
        self.frag_step_max = int(frag_step_max)
        self.seen_alive = np.zeros(self.n, bool)
        self.was_dead = np.zeros(self.n, bool)
        self.dead_since = np.full(self.n, -1, np.int64)
        self.dead_run = np.zeros(self.n, np.int64)
        self.death_emitted = np.zeros(self.n, bool)
        self.prev_pain = np.zeros(self.n, np.float32)
        self.prev_gold = np.zeros(self.n, np.float32)
        self.prev_vital = np.full(self.n, -1, np.int32)
        self.last_pain_tick = np.full(self.n, -999, np.int64)
        self.frag_ref = np.full(self.n, UNREAD_FRAGS, np.int64)
        self.frag_hist = [deque(maxlen=self.frag_hold) for _ in range(self.n)]
        self.progress = np.zeros(self.n, np.float32)

    def reset(self, mask: np.ndarray):
        for i in np.flatnonzero(np.asarray(mask, bool)):
            self.seen_alive[i] = False
            self.was_dead[i] = False
            self.dead_since[i] = -1
            self.dead_run[i] = 0
            self.death_emitted[i] = False
            self.prev_pain[i] = 0.0
            self.prev_gold[i] = 0.0
            self.prev_vital[i] = -1
            self.last_pain_tick[i] = -999
            self.frag_ref[i] = UNREAD_FRAGS
            self.frag_hist[i].clear()
            self.progress[i] = 0.0

    def step(self, t: int, rd: dict[str, np.ndarray], first: np.ndarray) -> dict:
        first = np.asarray(first, bool)
        self.reset(first)
        obj_before = np.where(self.frag_ref == UNREAD_FRAGS, -1, self.frag_ref).astype(np.int64)
        deaths, events, levels = [], [], []

        for i in range(self.n):
            bar_ok = bool(rd["bar_ok"][i])
            is_dead = bool(rd["dead"][i])
            hp = int(rd["health"][i])
            arm = int(rd["armor"][i])
            frag = int(rd["frags"][i])
            pain = float(rd["pain"][i])
            gold = float(rd["gold"][i])

            # 1. Death detection purely from RGB HUD (health == 0 transition after alive play)
            if bar_ok:
                if not is_dead and hp > 0:
                    self.seen_alive[i] = True
                    self.dead_since[i] = -1
                    self.dead_run[i] = 0
                    self.death_emitted[i] = False
                elif is_dead and self.seen_alive[i]:
                    if self.dead_since[i] < 0:
                        self.dead_since[i] = t
                        self.dead_run[i] = 1
                    else:
                        self.dead_run[i] += 1
                    if self.dead_run[i] >= self.death_hold and not self.death_emitted[i]:
                        deaths.append((int(self.dead_since[i]), int(i)))
                        self.death_emitted[i] = True

            # 2. Hurt detection (red pain flash rising edge while alive or on fatal hit; fallback to HUD drop)
            vital = (hp + max(0, arm)) if (bar_ok and hp >= 0) else -1
            if bar_ok and not first[i]:
                pain_jump = (not self.was_dead[i]) and (pain > 8.0) and (pain > self.prev_pain[i] + 1.0)
                if pain_jump:
                    delta_p = max(1.0, pain - self.prev_pain[i])
                    amt = float(np.clip(delta_p / 30.0, 0.25, 4.0))
                    events.append((int(t), int(i), HURT, amt))
                    self.last_pain_tick[i] = t
                elif (
                    not self.was_dead[i]
                    and vital >= 0
                    and self.prev_vital[i] > vital
                    and (t - self.last_pain_tick[i]) > 1
                ):
                    drop = self.prev_vital[i] - vital
                    events.append((int(t), int(i), HURT, float(np.clip(drop / 25.0, 0.2, 4.0))))

            # 3. Progress detection (gold pickup flash rising/sustained peak while alive)
            if bar_ok and not first[i] and not is_dead and not self.was_dead[i]:
                picked = (gold > 5.0) and (
                    (gold > self.prev_gold[i] + 3.0) or (gold >= 18.0 and gold >= self.prev_gold[i] - 1.0)
                )
                if picked:
                    events.append((int(t), int(i), PROGRESS, 1.0))
                    self.progress[i] += 1.0

            # 4. Objective detection (confirmed frag counter rise)
            self.frag_hist[i].append((int(t), frag if (bar_ok and frag != UNREAD_FRAGS) else UNREAD_FRAGS))
            if len(self.frag_hist[i]) == self.frag_hold:
                vals = [v for _, v in self.frag_hist[i]]
                if vals[0] != UNREAD_FRAGS and all(v == vals[0] for v in vals):
                    v = vals[0]
                    src_t = self.frag_hist[i][0][0]
                    if self.frag_ref[i] == UNREAD_FRAGS:
                        self.frag_ref[i] = v
                    elif 1 <= v - self.frag_ref[i] <= self.frag_step_max:
                        delta = int(v - self.frag_ref[i])
                        events.append((int(src_t), int(i), OBJECTIVE, float(delta)))
                        levels.append((int(src_t), int(i), int(v)))
                        self.frag_ref[i] = v
                    elif v != self.frag_ref[i]:
                        # Suicide drop or -10 wrap display quirk: re-anchor without emitting objective
                        self.frag_ref[i] = v

            if bar_ok:
                self.was_dead[i] = is_dead
                self.prev_pain[i] = pain
                self.prev_gold[i] = gold
                if vital >= 0:
                    self.prev_vital[i] = vital

        obj_after = np.where(self.frag_ref == UNREAD_FRAGS, -1, self.frag_ref).astype(np.int64)
        return dict(
            deaths=deaths,
            events=events,
            levels=levels,
            progress=self.progress.copy(),
            frags=self.frag_ref.copy(),
            obj_before=obj_before,
            obj_after=obj_after,
        )

    def settled(self, t: int, oldest: int, start: np.ndarray) -> list[int]:
        lag = max(self.death_hold, self.frag_hold)
        latest = max(0, int(t) + 2 - lag)
        out = []
        for i in range(self.n):
            u = latest
            if self.dead_since[i] >= max(int(oldest), int(start[i])) and not self.death_emitted[i]:
                u = min(u, int(self.dead_since[i]))
            out.append(int(u))
        return out

    def pending(self) -> list[dict]:
        return []


class Gauges:
    """Game-agnostic 8-slot HUD gauges [N, 8], finite and symlog-safe (H1/H6)."""

    def __init__(self, n: int):
        self.n = int(n)
        self.health = np.full(self.n, -1.0, np.float32)
        self.armor = np.full(self.n, -1.0, np.float32)
        self.ammo = np.full(self.n, -1.0, np.float32)
        self.t_restart = np.zeros(self.n, np.float64)
        self.life0 = np.full(self.n, -1, np.int64)

    def step(self, t, first, dark, health, armor, ammo, progress, frags, start) -> np.ndarray:
        first = np.asarray(first, bool)
        dark = np.asarray(dark, bool)
        start = np.asarray(start, np.int64)
        self.t_restart[first] = t
        new = first | (start != self.life0)
        self.health[new] = -1.0
        self.armor[new] = -1.0
        self.ammo[new] = -1.0
        self.life0 = start.copy()

        hp = np.asarray(health, np.float32)
        ar = np.asarray(armor, np.float32)
        am = np.asarray(ammo, np.float32)
        self.health = np.where((hp >= 0) & ~dark, hp, self.health)
        self.armor = np.where((ar >= 0) & ~dark, ar, self.armor)
        # Keep -1.0 when fists/blank ammo are shown on an illuminated status bar
        self.ammo = np.where(~dark, am, self.ammo)

        fr = np.asarray(frags, np.float32)
        fr_ok = fr != UNREAD_FRAGS

        sc = np.zeros((self.n, NSC), np.float32)
        sc[:, 0] = np.where(self.health >= 0, np.clip(self.health, 0.0, 200.0) / 100.0, 0.0)
        sc[:, 1] = (self.health >= 0).astype(np.float32)
        sc[:, 2] = np.where(self.armor >= 0, np.clip(self.armor, 0.0, 200.0) / 100.0, 0.0)
        sc[:, 3] = np.where(self.ammo >= 0, np.clip(self.ammo, 0.0, 400.0) / 100.0, -1.0)
        sc[:, 4] = np.clip(np.asarray(progress, np.float32), 0.0, 1000.0) / 10.0
        sc[:, 5] = np.where(fr_ok, np.clip(fr, -99.0, 99.0) / 20.0, 0.0)
        sc[:, 6] = np.clip(t - self.t_restart, 0.0, PERIOD) / PERIOD
        sc[:, 7] = np.clip(t - start, 0.0, PERIOD) / PERIOD
        return sc


class Senses:
    """Pixel-only Doom senses matching couch.adapter.sm64_senses.Senses (H1/H6 strict).

    Produces (N, 15, 20, 64) int8 DINOv3 frame tokens via the shared projection, plus
    8 symlog-safe HUD gauges and (objective, progress, hurt, death) events read strictly
    from 320x240 RGB pixels. Never accepts or touches game telemetry.
    """

    def __init__(self, n: int, dev, *, tokens_path=None, load_eyes: bool = True):
        self.n = int(n)
        self.dev = torch.device(dev)
        self.hud = DoomHudReader()
        self.tracker = DoomEventTracker(self.n)
        self.gauges = Gauges(self.n)
        self.objective = (None, None)
        self.eyes = None
        self.tokens = None
        if load_eyes:
            from couch.agent.replay import Tokens
            from couch.perception.encoder import Eyes

            scfg = CFG["senses"]
            tpath = Path(tokens_path) if tokens_path is not None else _resolve_asset(Path(scfg["dir"]) / scfg["tokens"])
            if not tpath.is_file():
                raise FileNotFoundError(f"Shared DINOv3 token projection not found at {tpath}")
            self.eyes = Eyes(self.dev, batch_size=self.n)
            self.tokens = Tokens().to(self.dev)
            sd = torch.load(tpath, map_location="cpu", weights_only=False)
            net_sd = sd["net"] if isinstance(sd, dict) and "net" in sd else sd
            self.tokens.load_state_dict({(k[7:] if k.startswith("tokens.") else k): v for k, v in net_sd.items() if k.startswith("tokens.") or k in ("mean", "proj", "ready")})
            encoder = self.eyes.encoder.model.config
            self.identity = [
                encoder.name_or_path,
                getattr(encoder, "_commit_hash", None),
                weights_hash(self.tokens.state_dict()),
                HUD_READER_HASH,
            ]
        else:
            self.identity = ["pixel-only-no-eyes", None, None, HUD_READER_HASH]

    @torch.no_grad()
    def step(self, rgb: np.ndarray) -> dict:
        """Pure-pixel single-step read taking ONLY RGB frames (physically excludes telemetry)."""
        rd = self.hud(rgb)
        if self.eyes is not None and self.tokens is not None:
            arr = np.asarray(rgb, dtype=np.uint8)
            if arr.ndim == 3:
                arr = arr[None]
            rd["tok"] = self.tokens.encode(self.eyes(arr)[0])
        return rd

    @torch.no_grad()
    def observe(self, frames: np.ndarray):
        tok = self.tokens.encode(self.eyes(frames)[0]) if self.eyes is not None else torch.zeros((self.n, 15, 20, 64), dtype=torch.int8, device=self.dev)
        rd = self.hud(frames)
        return tok, rd

    def warm(self, frame_hw=(240, 320)):
        return self.observe(np.full((self.n, *frame_hw, 3), 127, np.uint8))[0]

    def look(self, t: int, frames: np.ndarray, first: np.ndarray, start: np.ndarray) -> dict:
        tok, rd = self.observe(frames)
        tr = self.tracker.step(t, rd, first)
        sc = self.gauges.step(
            t, first, rd["dark"], rd["health"], rd["armor"], rd["ammo"],
            tr["progress"], tr["frags"], start,
        ).astype(np.float16)
        self.objective = (tr["obj_before"], tr["obj_after"])
        lit = (~rd["dark"]) & (~rd["dead"])
        return dict(
            tok=tok,
            lit=lit,
            sc=sc,
            deaths=tr["deaths"],
            events=tr["events"],
            levels=tr["levels"],
            unreadable=~rd["bar_ok"],
        )

    def late(self, t: int) -> list:
        return []

    def settled(self, t: int, oldest: int, start: np.ndarray) -> list[int]:
        return self.tracker.settled(t, oldest, start)

    def pending(self) -> list[dict]:
        return self.tracker.pending()


DoomSenses = Senses


class Saves:
    """No-op save manager matching sm64_senses.Saves (Doom deathmatch has no save file)."""

    def __init__(self, sims, n: int, lineage: str = ""):
        self.sims, self.n, self.lineage = Path(sims), int(n), lineage

    def start(self) -> list:
        return [None] * self.n

    def merge(self):
        return None


class Judge:
    """Evaluation-only telemetry archive & sealed deathmatch reporter (H1: never read by senses/agent)."""

    def __init__(self, run):
        self.dir = Path(run) / "telem"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.rows, self.k0 = [], 0
        self._ticks = 0
        self._alive_ticks = 0
        self._dist = 0.0
        self._prev_pos = None
        self._prev_match = None
        self._prev_dead = None
        self._prev_row = None
        self._totals = dict(frags=0, kills=0, deaths=0, hits=0, hits_taken=0, damage=0, damage_taken=0)

    def add(self, t: int, tel: np.ndarray):
        if not self.rows:
            self.k0 = int(t)
        pos = np.stack([tel["x"], tel["y"], tel["z"]], 1).astype(np.float32)
        vel = np.stack([tel["vx"], tel["vy"], tel["vz"]], 1).astype(np.float32)
        row = dict(
            tick=tel["tick"].astype(np.uint32),
            match=tel["match"].astype(np.uint16),
            life=tel["life"].astype(np.uint16),
            pos=pos,
            vel=vel,
            angle=tel["angle"].astype(np.float32),
            pitch=tel["pitch"].astype(np.float32),
            health=tel["health"].astype(np.int32),
            armor=tel["armor"].astype(np.int32),
            frags=tel["frags"].astype(np.int32),
            kills=tel["kills"].astype(np.int32),
            deaths=tel["deaths"].astype(np.int32),
            hits=tel["hits"].astype(np.int32),
            hits_taken=tel["hits_taken"].astype(np.int32),
            damage=tel["damage"].astype(np.int32),
            damage_taken=tel["damage_taken"].astype(np.int32),
            weapon=tel["weapon"].astype(np.int16),
            ammo=tel["ammo"].astype(np.int32),
            dead=tel["dead"].astype(np.uint8),
            foes=tel["foes"].astype(np.uint8),
        )
        self.rows.append(row)

        n = len(tel)
        alive = tel["dead"] == 0
        self._ticks += n
        self._alive_ticks += int(alive.sum())
        if self._prev_row is not None:
            same_match = tel["match"] == self._prev_match
            same_life = same_match & (tel["life"] == self._prev_row["life"]) & alive & (~self._prev_dead)
            if same_life.any():
                dxy = np.hypot(pos[same_life, 0] - self._prev_pos[same_life, 0], pos[same_life, 1] - self._prev_pos[same_life, 1])
                # Ignore teleport jumps (> 300 map units in 0.1s)
                self._dist += float(dxy[dxy < 300.0].sum())
            for k in ("kills", "deaths", "hits", "hits_taken", "damage", "damage_taken"):
                cur = tel[k].astype(np.int64)
                prv = self._prev_row[k].astype(np.int64)
                inc = np.where(same_match, np.maximum(0, cur - prv), np.maximum(0, cur))
                self._totals[k] += int(inc.sum())
            cur_f = tel["frags"].astype(np.int64)
            prv_f = self._prev_row["frags"].astype(np.int64)
            self._totals["frags"] += int(np.where(same_match, cur_f - prv_f, cur_f).sum())
        else:
            for k in ("frags", "kills", "deaths", "hits", "hits_taken", "damage", "damage_taken"):
                self._totals[k] += int(tel[k].astype(np.int64).sum())

        self._prev_pos = pos.copy()
        self._prev_match = tel["match"].copy()
        self._prev_dead = tel["dead"] > 0
        self._prev_row = {k: tel[k].copy() for k in ("life", "frags", "kills", "deaths", "hits", "hits_taken", "damage", "damage_taken")}

        if len(self.rows) >= 600:
            self.flush()

    def flush(self):
        if self.rows:
            np.savez(
                self.dir / f"t{self.k0:08d}.npz",
                **{k: np.stack([r[k] for r in self.rows]) for k in self.rows[0]},
            )
            self.rows = []

    def report(self) -> dict:
        alive_s = self._alive_ticks / 10.0
        return {
            "body_ticks": self._ticks,
            "alive_ticks": self._alive_ticks,
            "alive_frac": round(self._alive_ticks / max(1, self._ticks), 4),
            "mean_speed_ups": round(self._dist / max(0.1, alive_s), 2),
            **self._totals,
        }


DoomJudge = Judge


class _PlayDoom(Doom):
    """ViZDoom instance whose step() reports match-boundary dones ONLY (never leaks is_player_dead into first)."""

    def step(self, pad):
        was_dead = self.g.is_player_dead()
        self.g.make_action(doom_action(pad, self.buttons), (self.k + 1) * 35 // 10 - self.k * 35 // 10)
        self.k += 1
        if self.g.is_episode_finished():
            self.g.new_episode()
            self.match, self.life = self.match + 1, self.life + 1
            self.add_bots()
            return True
        self.state = self.g.get_state() or self.state
        if was_dead and not self.g.is_player_dead():
            self.life += 1  # eval telemetry counter only; does NOT set first/done
        return False


def _play_views(fb, tb, ab, db, wb, hb, n):
    return (
        np.frombuffer(fb, np.uint8).reshape(n, 240, 320, 3),
        np.frombuffer(tb, TELEM),
        np.frombuffer(ab, np.int32).reshape(n, -1),
        np.frombuffer(db, np.bool_),
        np.frombuffer(wb, np.bool_),
        np.frombuffer(hb, np.bool_),
    )


def _play_worker(lo, hi, n, run_dir, seed, cfg, buttons, bufs, conn, every=0):
    kill_children_with_parent(signal.SIGTERM)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    frames, telem, acts, dones, want, hold = _play_views(*bufs, n)
    t0, games = time.perf_counter(), []
    restarts = np.zeros(hi - lo, np.int64)
    since = np.zeros(hi - lo, np.int64)
    try:
        for i in range(lo, hi):
            games.append(_PlayDoom(seed + (i << 16), cfg, buttons, Path(run_dir) / f"sim{i}" / "_vizdoom.ini"))
        for i, g in zip(range(lo, hi), games):
            frames[i], telem[i], dones[i] = g.frame(), g.row(), True
        conn.send(time.perf_counter() - t0)
        while conn.recv() is not None:
            now = time.perf_counter()
            for j, i in enumerate(range(lo, hi)):
                need_restart = bool(want[i]) or (every > 0 and since[j] >= every and not bool(hold[i]))
                if need_restart:
                    old = games[j]
                    try:
                        old.close()
                    except Exception:
                        pass
                    restarts[j] += 1
                    since[j] = 0
                    games[j] = _PlayDoom(seed + (i << 16) + int(restarts[j]), cfg, buttons, Path(run_dir) / f"sim{i}" / "_vizdoom.ini")
                    games[j].match, games[j].life = old.match + 1, old.life + 1
                    frames[i], telem[i], dones[i], want[i] = games[j].frame(), games[j].row(), True, False
                    continue
                try:
                    dones[i] = games[j].step(acts[i])
                    since[j] = 0 if dones[i] else since[j] + 1
                    frames[i], telem[i] = games[j].frame(), games[j].row()
                except FAILS as error:
                    print(f"doom game {i} failed ({error!r}); restarting in place", flush=True)
                    old = games[j]
                    try:
                        old.close()
                    except Exception:
                        pass
                    restarts[j] += 1
                    since[j] = 0
                    games[j] = _PlayDoom(seed + (i << 16) + int(restarts[j]), cfg, buttons, Path(run_dir) / f"sim{i}" / "_vizdoom.ini")
                    games[j].match, games[j].life = old.match + 1, old.life + 1
                    frames[i], telem[i], dones[i] = games[j].frame(), games[j].row(), True
            conn.send(time.perf_counter() - now)
    finally:
        for g in games:
            try:
                g.close()
            except Exception:
                pass


class DoomPlayFleet:
    """Lock-step sharded ViZDoom fleet matching SM64 ShardedFleet API (STICK=41, NB=8)."""

    def __init__(self, n, run_dir, seed, shards=8, buttons=BUTTONS, gpus=None, framebuffer=(320, 240), restart_every=0, **over):
        if tuple(framebuffer) != (320, 240):
            raise ValueError("the Doom adapter renders 320x240")
        cfg = load("doom")["adapter"] | over
        self.n = int(n)
        self.buttons = tuple(buttons)
        self.factors = [CELLS] + [2] * len(self.buttons)
        self.frame_hw = (240, 320)
        bufs = (
            mp.RawArray("B", self.n * 240 * 320 * 3),
            mp.RawArray("B", self.n * TELEM.itemsize),
            mp.RawArray("i", self.n * (1 + len(self.buttons))),
            mp.RawArray("B", self.n),
            mp.RawArray("B", self.n),
            mp.RawArray("B", self.n),
        )
        self.frames, self._telem, self._acts, self._dones, self._want, self._hold = _play_views(*bufs, self.n)
        cuts = np.linspace(0, self.n, min(max(1, int(shards)), self.n) + 1).astype(int)
        self.conns, self.procs = [], []
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            a, b = mp.Pipe()
            p = CTX.Process(
                target=_play_worker,
                args=(int(lo), int(hi), self.n, str(run_dir), int(seed), cfg, self.buttons, bufs, b, int(restart_every)),
                daemon=True,
            )
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        self.boot_s = self._recv()
        self._closed = False

    def _recv(self):
        out = []
        for c in self.conns:
            if not c.poll(300):
                raise TimeoutError("Doom shard did not answer in 300 s")
            out.append(c.recv())
        return out

    def initial_frames(self):
        return self.frames

    def send(self, actions):
        self._acts[:] = actions
        for c in self.conns:
            c.send(-1)

    def recv(self):
        self.work_s = self._recv()
        return self.frames

    def step(self, actions):
        self.send(actions)
        return self.recv()

    def dones(self):
        return self._dones.copy()

    def restart(self, mask):
        self._want[np.asarray(mask, bool)] = True

    def hold(self, mask):
        self._hold[:] = np.asarray(mask, bool)

    def live(self):
        return np.ones(self.n, bool)

    def telem(self):
        return self._telem.copy()

    def latency_ms(self):
        return None

    def close(self):
        if self._closed:
            return
        self._closed = True
        for c in self.conns:
            try:
                c.send(None)
            except OSError:
                pass
        for p in self.procs:
            p.join(30)
            if p.is_alive():
                p.kill()
                p.join()


class DoomRtFleet:
    """Real-time 10 Hz ViZDoom fleet matching sm64_rt.RtFleet API & H5 latency accounting."""

    def __init__(self, n, run_dir, seed, tick_hz=10, shards=8, buttons=BUTTONS, gpus=None, framebuffer=(320, 240), restart_every=0, **over):
        if n < 1 or int(n) != n or not 10 <= tick_hz <= 35:
            raise ValueError("need n >= 1 and 10 <= tick_hz <= 35")
        self._hz = int(tick_hz)
        self._inner = DoomPlayFleet(n, run_dir, seed, shards=shards, buttons=buttons, gpus=gpus, framebuffer=framebuffer, restart_every=restart_every, **over)
        self.n = self._inner.n
        self.buttons = self._inner.buttons
        self.factors = list(self._inner.factors)
        self.frame_hw = self._inner.frame_hw
        self.frames = self._inner.frames
        self._closed = False
        self._epoch = None
        self._boundary = 0
        self._deadline = None
        self._capture_ns = np.zeros(self.n, np.int64)
        self._frame_seq = np.zeros(self.n, np.uint64)
        self._seq = np.ones(self.n, np.int64)
        self._applied_seq = np.ones(self.n, np.int64)
        self._executed = np.zeros((self.n, len(self.factors)), np.int64)
        self._executed[:, 0] = STILL
        self._submitted = self._executed.copy()
        self._latency = np.full(self.n, np.nan, np.float64)
        self._late = np.zeros(self.n, bool)
        self._decisions = np.zeros(self.n, np.int64)
        self._late_total = np.zeros(self.n, np.int64)
        self._intervals = np.zeros(self.n, np.int64)
        self._held = np.zeros(self.n, np.int64)
        self._ages = np.zeros(self.n, np.float64)

    def _start(self):
        now = time.perf_counter_ns()
        self._epoch = now
        self._boundary = 0
        self._capture_ns[:] = now
        self._frame_seq[:] = 1
        self._ages[:] = 0.0

    def initial_frames(self):
        if self._epoch is None:
            self._start()
        return self.frames

    def submit(self, actions):
        if self._closed:
            raise RuntimeError("real-time fleet is closed")
        if self._deadline is not None:
            raise RuntimeError("real-time action already pending")
        actions = np.asarray(actions)
        if (
            actions.shape != (self.n, len(self.factors))
            or not np.issubdtype(actions.dtype, np.integer)
            or np.any(actions < 0)
            or np.any(actions >= self.factors)
        ):
            raise ValueError("actions must be integer [n, 1+nb] within the action factors")
        if self._epoch is None:
            self._start()
        now = time.perf_counter_ns()
        previous_boundary = self._boundary
        due = self._epoch + round((previous_boundary + 1) * 1_000_000_000 / self._hz)
        boundary = int((now - self._epoch) * self._hz // 1_000_000_000)
        self._boundary = max(previous_boundary + 1, boundary + (now > self._epoch + round(boundary * 1_000_000_000 / self._hz)))
        elapsed = self._boundary - previous_boundary
        self._deadline = self._epoch + round(self._boundary * 1_000_000_000 / self._hz)

        is_late = now > due
        self._late[:] = is_late
        if not is_late:
            self._submitted[:] = actions
        sent = time.perf_counter_ns()
        self._inner.send(self._submitted)
        self._seq += 1
        self._latency[:] = (sent - self._capture_ns) / 1e6
        self._decisions += 1
        self._late_total += int(is_late)
        self._intervals += elapsed
        self._held += elapsed - 1 + int(is_late)

    def step(self, actions):
        if self._closed:
            raise RuntimeError("real-time fleet is closed")
        if self._deadline is None:
            self.submit(actions)
        self._inner.recv()
        while (left := self._deadline - time.perf_counter_ns()) > 0:
            time.sleep(left / 1e9)
        now = time.perf_counter_ns()
        self._capture_ns[:] = now
        self._frame_seq += 1
        self._executed[:] = self._submitted
        self._applied_seq[:] = self._seq
        self._ages[:] = 0.0
        self._deadline = None
        return self.frames

    def send(self, actions):
        self.submit(actions)

    def recv(self):
        return self.step(None)

    def latency_ms(self):
        return self._latency.copy()

    def executed_actions(self):
        return self._executed.copy()

    def submitted_sequences(self):
        return self._seq.copy()

    def applied_sequences(self):
        return self._applied_seq.copy()

    def frame_times_ns(self):
        return self._capture_ns.copy()

    def late_actions(self):
        return self._late.copy()

    def deadline_stats(self):
        return {
            "clock": "scheduled_controller_boundary",
            "tick_hz": self._hz,
            "decisions": int(self._decisions.sum()),
            "late_decisions": int(self._late_total.sum()),
            "controller_intervals": int(self._intervals.sum()),
            "held_intervals": int(self._held.sum()),
        }

    def stats(self):
        return {
            "frame_seq": self._frame_seq.copy(),
            "applied_action_seq": self._applied_seq.astype(np.uint64),
            "frame_age_ms": self._ages.copy(),
        }

    def dones(self):
        return self._inner.dones()

    def restart(self, mask):
        self._inner.restart(mask)

    def hold(self, mask):
        self._inner.hold(mask)

    def live(self):
        return self._inner.live()

    def telem(self):
        return self._inner.telem()

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._inner.close()


def fleet(n, sims, seed, rt=False, gpus=(0,), shards=8, restart_every=0, **over):
    if rt:
        return DoomRtFleet(n, sims, seed, shards=min(shards, n), buttons=BUTTONS, gpus=gpus, restart_every=restart_every, **over)
    return DoomPlayFleet(n, sims, seed, shards=min(shards, n), buttons=BUTTONS, gpus=gpus, restart_every=restart_every, **over)
