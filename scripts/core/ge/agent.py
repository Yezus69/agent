"""THE AGENT: System 2 and System 1 live, in one loop.

Gemma drives (conversation per env, GO/JUMP/GRAB/TARGET/REACHED) and
is simultaneously DISTILLED: every command is a supervised label on
the exact judged frame (stamp-joined), and the net's driver heads
learn to be the commander. On SELF-DRIVE legs the net commands
itself; the teacher watches and labels without steering (DAgger), and
the leg's own commands earn credit purely by attempt advantage.

The learning rules, stated plainly (no critic, no TD -- L-21 retired
A2C after seven instrumented runs): command-compliance CE (the
bridge), driver distillation + own-command AWR (the decision layer),
advantage-weighted imitation of attempt trails scored by outcomes
(cells, banks, arrivals, counter/boss; deaths quarter the cell term),
guarded death-unlikelihood, and survival-past-hazard harvests. Every
CE is label-smoothed so its optimum sits above the entropy floors
(springs, not walls). Experience persists in <run>/replay.

Everything game-specific is in the prompts. Starts come from the
exploration archive. The film is the loop itself: every frame stamped
with the current target or SELF-DRIVING.

Usage:
  python scripts/core/ge/agent.py --run runs/ge/main --out runs/ge/agent1 \
      [--envs 4] [--minutes 10] [--film] [--init runs/ge/main/bc/bc-t4.pt]
Stop: <out>/STOP.
"""

from __future__ import annotations

import collections
import json
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "core"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

from rl.adapter import GameState, load_adapter
from rl.config import Config
from ge.boxes import BOX_TEMPLATE, parse_box
from rl.ring2 import Ring2Sample
from sm64rl.env.env_pool import ControllerState
from sm64rl.env.eval_process_factory import (
    EvalSavestateEnvironmentPool, EvalSavestateSm64ProcessFactory)
from sm64rl.env.process_factory import BootLineageLedger
from sm64rl.env.telemetry import parse_telem_v1

from ge.archive import Archive
from ge.babble import Babble
from ge.bc import HEAD_SIZES, PolicyNet
from ge.cells import CellParams
from ge.scoring import attempt_score, attempt_weight
from ge.explore import (HEADS, NEUTRAL, NEUTRAL_IDX, Tap,
                        action_from_indices, frame_vec, jpg_bytes,
                        obs_small)

HEAD_ORDER = ["stick", "A", "B", "Z", "Start", "C"]

NAME_NEXT = (
    "This is a screenshot from a video game. The player recently "
    "reached: {history}. Name ONE distinct visible thing the player "
    "should walk toward NEXT to make progress. STRONGLY prefer things "
    "that lead somewhere -- doors, doorways, openings, stairs, ramps, "
    "bridges, gates -- over scenery like trees, paths or hills. Never "
    "choose water. It must not be something already reached. Reply "
    "with the short name only. If nothing new is visible, reply NONE."
)

COACH = (
    "These {k} frames from a video game span the last several seconds, "
    "oldest first. The player's current objective: {objective}. Already "
    "reached: {history}. Judge the player's recent movement. If it is "
    "making progress toward the objective, reply exactly OK. If it is "
    "stuck, circling, swimming aimlessly, or the objective is a bad "
    "one, reply on one line: DIRECTIVE: <one short instruction> "
    "TARGET: <one thing visible in the newest frame to walk toward>."
)


def log(message: str) -> None:
    print(f"[agent {time.strftime('%H:%M:%S')}] {message}", flush=True)


# one lock for every thread that writes the shared jsonl event stream:
# interleaved TextIO writes from three threads garble the run's primary
# instrument (audit 2026-08-16)
EV_LOCK = threading.Lock()


def write_event(handle, row: dict) -> None:
    try:
        with EV_LOCK:
            handle.write(json.dumps(row) + "\n")
            handle.flush()
    except ValueError:
        pass    # closed at shutdown; the run is over


class Net(nn.Module):
    """BC trunk, 8-channel input (pixels + MOTION + intent-box mask +
    THREE PAST VIEWS), FUSED with System 2's directive: the command
    (direction + jump + grab) enters the trunk as an embedding,
    zero-wired at init so the BC donor's behavior is exactly preserved
    until training moves the new weights. Before this wire existed the
    driver's commands bypassed the net as scripted stick overrides --
    the controller literally could not know what System 2 wanted
    (owner's film review, 2026-08-16). The MOTION channel (gray
    temporal difference vs the previous decision's frame, also
    zero-wired) exists because a single frame cannot represent
    sliding, an approaching boulder, or the policy's own momentum --
    reflexes are System 1's job (L-40) and were unlearnable from a
    static input (owner's clip review, 2026-08-16 evening). The PAST
    VIEWS (gray, at 2.5 s spacing -- the teacher strip's own cadence)
    exist because the TEACHER judges from now + 3 past views and the
    student judged from an instant: a distillation target the student
    cannot see is label noise (owner's review, 2026-08-17 night).
    Same contract as every widening before it: new channels zero-
    wired, behavior identical until gradients speak."""

    CMD_DIM = 11    # [stop, 8 direction sectors, jump, grab]
    HID = 192       # recurrent state. THE MEMORY THE STUDENT NEVER
    # HAD (owner's audit, 2026-08-18): identical views can demand
    # different actions depending on where the agent is in its task,
    # and a feed-forward student receives contradictory labels there
    # and learns the average. The GRU carries task phase, route
    # progress, and what was just tried -- the student's own
    # transcript, in its own space. Reset at leg start (a restore
    # has no history). Its output enters every head through columns
    # that START AT ZERO: the standing zero-wire contract -- behavior
    # is identical until gradients give the memory meaning.

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(8, 32, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(128, 192, 4, 2, 1), nn.SiLU(),
        )
        self.flat = nn.Flatten()
        self.cmd = nn.Sequential(nn.Linear(self.CMD_DIM, 64), nn.SiLU())
        self.fc1 = nn.Linear(192 * 36 + 64, 512)
        self.gru = nn.GRUCell(512, self.HID)
        self.heads = nn.ModuleDict({
            name: nn.Linear(512 + self.HID, size)
            for name, size in HEAD_SIZES.items()})
        for lin in self.heads.values():
            with torch.no_grad():
                lin.weight[:, 512:].zero_()
        # THE SKIP PATH: command -> logits directly, zero-initialised.
        # cmd -> stick is a LOOKUP TABLE (sector -> category), but
        # buried behind 6912 pixel dims and zeroed fc1 columns it took
        # thousands of starved steps to surface (measured: 19 updates
        # moved compliance 0.45 -> 0.49). An 11x25 direct path learns
        # it in dozens. Pixels still modulate through the trunk -- the
        # skip only makes obedience REPRESENTABLE cheaply.
        self.skip = nn.ModuleDict({
            "stick": nn.Linear(self.CMD_DIM, HEAD_SIZES["stick"]),
            "A": nn.Linear(self.CMD_DIM, HEAD_SIZES["A"])})
        for lin in self.skip.values():
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        # (no value head: one existed for two days with no value loss
        # -- dead weight that made the learner look like an
        # actor-critic it is not. The learning rules are outcome-
        # weighted imitation and unlikelihood, stated plainly.)
        # THE DRIVER HEADS: predict System 2's command from pixels
        # (given the previous command as context). Before these existed
        # the net was trained only to OBEY -- the compliance label sat
        # inside its own input -- and every judgment about WHAT to do
        # stayed in transcripts and route memos: text outside the
        # agent. Distilling the commander into the weights is the one
        # channel by which the policy can come to drive itself; at
        # fresh boot the net feeds its own predicted command into its
        # own (proven, 0.965-compliance) command input. go is 9-way:
        # stop + the 8 screen sectors of the drive contract.
        self.driver = nn.ModuleDict({
            "go": nn.Linear(512 + self.HID, 9),
            "jump": nn.Linear(512 + self.HID, 2),
            "grab": nn.Linear(512 + self.HID, 2)})
        for lin in self.driver.values():
            with torch.no_grad():
                lin.weight[:, 512:].zero_()

    def features(self, x: torch.Tensor, cmd: torch.Tensor) -> torch.Tensor:
        z = self.flat(self.conv(x / 127.5 - 1.0))
        return F.silu(self.fc1(torch.cat([z, self.cmd(cmd)], dim=1)))

    def forward(self, x: torch.Tensor, cmd: torch.Tensor,
                h: torch.Tensor | None = None, drive: bool = False,
                reactive: bool = False):
        z = self.features(x, cmd)
        if reactive:
            # REACTIVE PATH (compliance training): the GRU is not in
            # the graph and every head reads zeros in its recurrent
            # columns, so single-step shuffled batches give exactly
            # ZERO gradient to the memory. The old path ran gru(z, 0)
            # per sample -- the stack's highest-cadence loss training
            # a reset-every-sample memory against the sequence
            # engine's long-horizon objective (audit 2026-08-18:
            # head memory-column grad 2.37, GRU grad 0.0117 after a
            # single compliance update, both measured).
            h2 = z.new_zeros(z.shape[0], self.HID)
        else:
            if h is None:
                h = z.new_zeros(z.shape[0], self.HID)
            h2 = self.gru(z, h)
        zc = torch.cat([z, h2], dim=1)
        out = {}
        for n, hd in self.heads.items():
            o = hd(zc)
            if n in self.skip:
                o = o + self.skip[n](cmd)
            out[n] = o
        if drive:
            for n, hd in self.driver.items():
                out["drv_" + n] = hd(zc)
        return out, h2

    def init_from_bc(self, bc_path: str, device) -> None:
        donor = PolicyNet()
        donor.load_state_dict(torch.load(
            bc_path, map_location=device, weights_only=False)["model"])
        with torch.no_grad():
            self.conv[0].weight[:, :3] = donor.conv[0].weight
            # motion/mask/past channels start silent: the donor acts
            # exactly as trained until gradients speak
            self.conv[0].weight[:, 3:].zero_()
            self.conv[0].bias.copy_(donor.conv[0].bias)
            for i in (2, 4, 6):
                self.conv[i].load_state_dict(donor.conv[i].state_dict())
            # donor fc occupies the pixel columns; the command columns
            # start at zero so the wire is silent until trained
            self.fc1.weight[:, :192 * 36] = donor.fc[1].weight
            self.fc1.weight[:, 192 * 36:].zero_()
            self.fc1.bias.copy_(donor.fc[1].bias)
            for name in self.heads:
                # donor head weights fill the feature columns; the
                # recurrent columns stay zero (silent memory)
                self.heads[name].weight[:, :512] = \
                    donor.heads[name].weight
                self.heads[name].weight[:, 512:].zero_()
                self.heads[name].bias.copy_(donor.heads[name].bias)


def widen_ckpt(sd: dict) -> dict:
    """Migrate any older live-Net checkpoint to the current shape,
    losslessly: 5-channel conv widens with silent past channels;
    512-wide heads widen with silent recurrent columns; a missing GRU
    stays missing (strict=False loads it fresh). Every already-
    learned behavior survives every widening -- the standing
    contract."""

    sd = dict(sd)
    w0 = sd.get("conv.0.weight")
    if w0 is not None and w0.shape[1] < 8:
        w8 = torch.zeros(w0.shape[0], 8, *w0.shape[2:])
        w8[:, :w0.shape[1]] = w0
        sd["conv.0.weight"] = w8
    for key, w in list(sd.items()):
        if (key.startswith(("heads.", "driver.", "value"))
                and key.endswith(".weight") and w.dim() == 2
                and w.shape[1] == 512):
            wide = torch.zeros(w.shape[0], 512 + Net.HID)
            wide[:, :512] = w
            sd[key] = wide
    sd.pop("value.weight", None)   # the critic costume is gone
    sd.pop("value.bias", None)
    return sd


# -- sequence training: the recurrent student's whole engine ---------
SEQ_W = 16        # minimum trail length worth training on
SEQ_BURN = 8      # burn-in at a TRUE leg start (h=0 is real there)
SEQ_BURN_MID = 24  # burn-in mid-trail: h=0 is a lie there, and the
# burn must rebuild a plausible hidden state before any loss applies
SEG_LEN = 96      # exposure horizon per segment (9.6 s of decisions).
# THE HORIZON CURE (audit 2026-08-18): the old engine trained on
# 16-step windows whose hidden state started at ZERO at arbitrary
# mid-leg points -- it could learn sub-second motion context, never
# minute-scale task phase, and presenting h=0 everywhere actively
# rewarded ignoring the memory. Segments now run 9.6 s of real,
# stateful evolution with full BPTT; h=0 is presented only where it
# is TRUE (a trail whose first row is the leg's first decision, the
# t0 flag), and everywhere else a long burn-in rebuilds a plausible
# state first. Act-time hidden state still runs a whole leg -- the
# residual gap is bounded and known, not structural.
SEQ_CAP = 600     # live rows kept per leg (60 s at 10 Hz -- a full
# default leg, so attempt trails can genuinely start at leg start)
FLOORS = {"stick": 0.25, "A": 0.08, "B": 0.08, "Z": 0.08, "C": 0.08,
          "go": 0.20, "jump": 0.08, "grab": 0.08}


def make_trail(rows: list, w_act: float, w_cmd: float, w_self: float,
               src: int, t0: bool = False) -> tuple:
    """Ordered seq rows [obs, cmd, act, lab, lab_src, a_ok] -> a trail
    (the replay_store v3 unit). Copies into arrays, so later label
    writes to the live seq do not mutate harvested history."""

    n = len(rows)
    obs = np.stack([r[0] for r in rows])
    cmd = np.stack([r[1] for r in rows]).astype(np.float32)
    act = np.asarray([r[2] for r in rows], dtype=np.int16)
    lab = np.full((n, 3), -1, dtype=np.int16)
    lsrc = np.full(n, -1, dtype=np.int8)
    amask = np.asarray([r[5] for r in rows], dtype=np.int8)
    for t, r in enumerate(rows):
        if r[3] is not None:
            lab[t] = r[3]
            lsrc[t] = r[4]
    return (obs, cmd, act, lab, lsrc, amask, float(w_act),
            float(w_cmd), float(w_self), int(src), bool(t0))


def pick_trails(trails: list, k: int, rng) -> list:
    """Worth-biased trail draws: advantage and labels attract
    training attention."""

    pool = [t for t in trails if t[0].shape[0] >= SEQ_W]
    if not pool:
        return []
    w = np.array([0.25 + t[6] + 0.5 * t[7] + t[8]
                  + (0.5 if (t[4] >= 0).any() else 0.0)
                  for t in pool], dtype=np.float64)
    w /= w.sum()
    return [pool[int(rng.choice(len(pool), p=w))] for _ in range(k)]


def make_segments(picks: list, rng, seg_len: int = SEG_LEN) -> tuple:
    """Equal-length stateful segments from chosen trails. A segment
    starts at row 0 (true h=0 when the trail's t0 flag says its first
    row began the leg) or at a random offset with the longer mid-
    trail burn-in. Returns (wins, L): wins = [(trail, start, burn)]."""

    if not picks:
        return [], 0
    # one short trail must not collapse the whole batch's horizon:
    # when two or more picks can carry a long segment, the short ones
    # wait for a draw among their own kind (they still train -- short
    # batches happen whenever short trails dominate a draw)
    long = [t for t in picks if t[0].shape[0] >= 64]
    if len(long) >= 2:
        picks = long
    L = int(min(seg_len, min(t[0].shape[0] for t in picks)))
    wins = []
    for t in picks:
        n = t[0].shape[0]
        if n == L or (t[10] and rng.random() < 0.5):
            s = 0
        else:
            s = int(rng.integers(0, n - L + 1))
        burn = (SEQ_BURN if (s == 0 and t[10])
                else min(SEQ_BURN_MID, L - 8))
        wins.append((t, s, burn))
    return wins, L


def _gauge(g: dict, key: str, val: float) -> float:
    win = g.setdefault(key, [])
    win.append(val)
    del win[:-50]
    return float(np.mean(win))


def _unroll(net, wins: list, L: int, device, drive: bool):
    """Batched recurrent unroll: ONE conv pass over every frame of
    every segment, then the GRUCell chain, then one head pass --
    numerically identical to L sequential forward() calls and an
    order of magnitude cheaper (the old engine's ~320 sequential
    conv passes per training step were the 5-7 Hz wall's biggest
    bill). Returns t-major flat logits [L*B, ...] per head plus the
    t-major flat cmd [L*B, 11]."""

    B = len(wins)
    obs = np.stack([t[0][s:s + L] for t, s, _ in wins])
    cmd = np.stack([t[1][s:s + L] for t, s, _ in wins])
    n_ch = obs.shape[-1]
    # uint8 crosses the bus, float32 is minted on the GPU: the other
    # order was measured at 44 ms of pure copy per step (4x the bytes)
    x = torch.from_numpy(obs).to(device) \
        .permute(0, 1, 4, 2, 3).reshape(B * L, n_ch, 96, 96).float()
    c = torch.from_numpy(cmd).float().to(device)          # [B, L, 11]
    z = net.features(x, c.reshape(B * L, -1)).view(B, L, -1)
    h = z.new_zeros(B, net.HID)
    hs = []
    for t in range(L):
        h = net.gru(z[:, t], h)
        hs.append(h)
    hcat = torch.stack(hs, dim=0)                          # [L, B, H]
    zc = torch.cat([z.transpose(0, 1), hcat], dim=2) \
        .reshape(L * B, -1)
    ct = c.transpose(0, 1).reshape(L * B, -1)
    out = {}
    for n, hd in net.heads.items():
        o = hd(zc)
        if n in net.skip:
            o = o + net.skip[n](ct)
        out[n] = o
    if drive:
        for n, hd in net.driver.items():
            out["drv_" + n] = hd(zc)
    return out, ct


def _seg_cols(wins: list, L: int, device):
    """Per-step columns of a segment batch, t-major flattened."""

    def col(idx, dtype):
        arr = np.stack([np.asarray(t[idx][s:s + L])
                        for t, s, _ in wins]).astype(dtype)
        ten = torch.from_numpy(arr).to(device)
        return ten.transpose(0, 1).reshape(L * len(wins),
                                           *ten.shape[2:])
    burn = torch.tensor([b for _, _, b in wins], device=device)
    m = (torch.arange(L, device=device)[None, :]
         >= burn[:, None]).float()
    mf = m.transpose(0, 1).reshape(-1)
    return col, mf


def train_step_sequences(net, optim, wins: list, L: int, device,
                         g: dict, clip: float = 5.0) -> dict:
    """One optimizer step of the unified recurrent loss over stateful
    segments: advantage-weighted action imitation (amask-gated: the
    scaffold's stand-and-look rows keep time unbroken but teach
    nothing) + driver-head CE at labeled steps (teacher/DAgger at
    w_cmd, own commands at w_self -- zero advantage teaches zero),
    per-head smoothed-CE + entropy springs throughout.

    Two paid-for guards live here. (1) THE ECHO DAMPER: the command
    in force is part of the net's INPUT, and a persistent teacher's
    label usually equals it -- echoing the input reaches low CE
    without consulting pixels, and the closed self-drive loop turns
    that echo into self-confirmation (the compliance trap one level
    up; found 2026-08-18). Steps where the teacher CHANGED the
    command weigh double, so the echo solution can never be
    sufficient. (2) THE FLOOR DEADLOCK, third occurrence: if every
    CE gates off while some head sits under its floor, the entropy
    bonus STILL steps -- the old early return blocked the only force
    that could lift a head back over its gate."""

    B = len(wins)
    out, ct = _unroll(net, wins, L, device, drive=True)
    col, mf = _seg_cols(wins, L, device)
    actf = col(2, np.int64)
    labf = col(3, np.int64)
    lsrcf = col(4, np.int64)
    amf = col(5, np.float32)
    w_a = torch.from_numpy(np.tile(np.array(
        [t[6] for t, _, _ in wins], dtype=np.float32), L)).to(device)
    w_c = torch.from_numpy(np.tile(np.array(
        [t[7] for t, _, _ in wins], dtype=np.float32), L)).to(device)
    w_s = torch.from_numpy(np.tile(np.array(
        [t[8] for t, _, _ in wins], dtype=np.float32), L)).to(device)
    loss = None
    ent_bonus = None
    stats: dict = {"lab_n": 0}
    aw = w_a * mf * amf
    act_sum = float(aw.sum().item())
    m_n = mf.sum().clamp(min=1.0)
    for hi, name in enumerate(HEAD_ORDER):
        if name == "Start":
            continue
        lg = out[name]
        h_ent = (torch.distributions.Categorical(logits=lg).entropy()
                 * mf).sum() / m_n
        ent_bonus = h_ent if ent_bonus is None else ent_bonus + h_ent
        stats["ent_" + name] = _gauge(g, name, float(h_ent.item()))
        if stats["ent_" + name] >= FLOORS[name] and act_sum >= 8.0:
            ce = F.cross_entropy(lg, actf[:, hi], reduction="none",
                                 label_smoothing=0.05)
            term = (aw * ce).sum() / max(act_sum, 64.0)
            loss = term if loss is None else loss + term
    lm = (lsrcf >= 0) & (mf > 0)
    lab_n = int(lm.sum().item())
    stats["lab_n"] = lab_n
    w_l = torch.where(lsrcf == 2, w_s, w_c)   # 2 = SRC_SELF
    # the command in force at each step, read from the input itself
    prev = {"go": ct[:, :9].argmax(dim=1),
            "jump": (ct[:, 9] > 0.5).long(),
            "grab": (ct[:, 10] > 0.5).long()}
    for ci, name in enumerate(("go", "jump", "grab")):
        lg = out["drv_" + name]
        h_ent = (torch.distributions.Categorical(logits=lg).entropy()
                 * mf).sum() / m_n
        ent_bonus = ent_bonus + h_ent
        stats["ent_" + name] = _gauge(g, name, float(h_ent.item()))
        if lab_n and stats["ent_" + name] >= FLOORS[name]:
            tgt = labf[lm][:, ci]
            wl = w_l[lm] * (1.0 + (tgt != prev[name][lm]).float())
            if float(wl.sum().item()) < 0.5:
                continue      # zero-advantage self labels: silence
            ce = F.cross_entropy(lg[lm], tgt, reduction="none",
                                 label_smoothing=0.05)
            scale = 1.0 if name == "go" else 0.5
            term = scale * (wl * ce).sum() / wl.sum().clamp(min=16.0)
            loss = term if loss is None else loss + term
    if loss is None:
        if all(stats.get("ent_" + n, 9.9) >= FLOORS[n]
               for n in FLOORS):
            return stats      # nothing to teach, nothing to recover
        loss = ent_bonus.new_zeros(())   # entropy-only recovery step
    loss = loss - 0.01 * ent_bonus
    optim.zero_grad()
    loss.backward()
    gn = nn.utils.clip_grad_norm_(net.parameters(), clip)
    optim.step()
    stats["stepped"] = True
    stats["loss"] = float(loss.item())
    stats["gnorm"] = float(gn)   # pre-clip total norm: the live
    # gradient instrument (L-30) -- a norm pinned at the clip means
    # the engine is fighting itself; near-zero means starvation
    return stats


def neg_step_sequences(net, optim, wins: list, L: int, device,
                       g: dict) -> bool:
    """Guarded unlikelihood on pre-death segments: push down only
    what the policy would still repeat (floor at half-uniform),
    scaffold rows amask-gated out, entropy bonus keeps the springs
    honest."""

    out, _ = _unroll(net, wins, L, device, drive=False)
    col, mf = _seg_cols(wins, L, device)
    actf = col(2, np.int64)
    sel_m = mf * col(5, np.float32)
    m_n = mf.sum().clamp(min=1.0)
    loss = 0.0
    ent = 0.0
    for hi, name in enumerate(HEAD_ORDER):
        if name == "Start":
            continue
        lg = out[name]
        logp = F.log_softmax(lg, dim=-1)
        taken = logp.gather(1, actf[:, hi:hi + 1]).squeeze(1)
        size = HEAD_SIZES.get(name, 2)
        floor = float(np.log(max(0.5 / size, 0.05)))
        sel = (taken > floor).float() * sel_m
        loss = loss + 0.3 * (taken * sel).sum() \
            / sel.sum().clamp(min=1.0)
        ent = ent + (torch.distributions.Categorical(logits=lg)
                     .entropy() * mf).sum() / m_n
    loss = loss - 0.01 * ent
    optim.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 5.0)
    optim.step()
    return True


def cmd_vec(stick_cat: int, jump: bool, grab: bool) -> np.ndarray:
    """Directive -> net input. stick_cat is a controller category
    (0 = neutral/stop, else full-magnitude sector 1 + s*3 + 2)."""

    v = np.zeros(Net.CMD_DIM, dtype=np.float32)
    if stick_cat <= 0:
        v[0] = 1.0
    else:
        v[1 + (stick_cat - 1) // 3] = 1.0
    v[9] = float(jump)
    v[10] = float(grab)
    return v


def stick_sector(stick_cat: int) -> int:
    return -1 if stick_cat <= 0 else (stick_cat - 1) // 3


def drv_label(stick_cat: int, jump: bool, grab: bool) -> list[int]:
    """A System 2 command -> the driver heads' training label:
    [go 0..8 (0=stop, else 1+sector), jump 0/1, grab 0/1]."""

    go = 0 if stick_cat <= 0 else 1 + (stick_cat - 1) // 3
    return [go, int(jump), int(grab)]


def drv_stick(go_class: int) -> int:
    """Driver go class -> full-magnitude stick category (inverse of
    drv_label's go column; 0 stays neutral/stop)."""

    return 0 if go_class <= 0 else 1 + (go_class - 1) * 3 + 2


class Intent:
    __slots__ = ("name", "box", "born", "boxed_at", "arrived", "misses",
                 "next_try")

    def __init__(self, name: str, box) -> None:
        self.name = name
        self.box = box                # (x0, y0, x1, y1) fractions, or None
        self.born = time.time()
        self.boxed_at = time.time()
        self.arrived = False
        self.misses = 0
        self.next_try = 0.0           # miss backoff: failures buy patience

    def fresh(self, horizon: float = 2.0) -> bool:
        return (self.box is not None
                and time.time() - self.boxed_at <= horizon)

    def steerable(self, horizon: float = 12.0) -> bool:
        """DIRECTION OUTLIVES THE BOX. Re-boxes at distance miss (the
        close-range law), but a distant referent's last azimuth stays a
        correct walking direction for many seconds. Reward and arrival
        stay fresh-only; steering does not."""

        return (self.box is not None
                and time.time() - self.boxed_at <= horizon)


class Slot:
    """Shared state between the loop and the intent thread, per env."""

    __slots__ = ("frame", "stamp", "intent", "want_bind", "history",
                 "strip", "pending_name", "last_coach", "coach_text",
                 "coach_until", "arrival_credit", "follow_box",
                 "follow_until", "target", "go_dir", "go_at", "jump_left",
                 "grab_left", "follow_dir", "status_note",
                 "unstick_until", "unstick_dir", "blackout_at",
                 "scene_changed_at", "view_age", "epoch", "cmds",
                 "moved_acc", "moved_n", "explore", "step_max",
                 "cmd_label", "self_mode", "route_note", "lock")

    def __init__(self) -> None:
        self.frame = None             # latest native frame (np.ndarray)
        self.stamp = 0.0
        self.intent: Intent | None = None
        self.want_bind = True
        self.history: list[str] = []
        self.strip: list = []         # small recent frames for the coach
        self.pending_name: str | None = None   # coach-ordered target
        self.last_coach = 0.0
        self.coach_text = ""
        self.coach_until = 0.0
        self.arrival_credit: str | None = None  # set by System 2 at box time
        self.follow_box = None        # FOLLOW-THROUGH: an arrival is not
        self.follow_until = 0.0       # contact; walk the last azimuth a
        self.target: str | None = None  # DRIVE mode: what Gemma steers at
        self.go_dir = 0               # last commanded stick category
        self.go_at = 0.0              # when the command landed
        self.jump_left = 0            # A presses still owed on JUMP
        self.grab_left = 0            # B presses still owed on GRAB
        self.follow_dir: int | None = None
        self.status_note = ""         # world events for the conversation
        self.unstick_until = 0.0      # machine unstick reflex: a stall
        self.unstick_dir = 0          # past ignored STUCK notes buys
        self.blackout_at = 0.0        # last dark-frame (warp) moment:
        self.scene_changed_at = 0.0   # transits count as arrival proof
        self.view_age = 0.0           # backchannel: seconds the view
        self.epoch = 0                # leg generation: a VLM reply that
        # started in a dead leg must not steer or credit the new one
        self.cmds: list[str] = []     # this leg's drive commands, for
        # the drill's retry digest (what was tried, in the model's own
        # command vocabulary)
        self.moved_acc = 0.0          # pixel-motion accumulated since
        self.moved_n = 0              # the last drive command: the
        # driver's per-command outcome feedback ("MOVED: none") --
        # credit assignment WITHIN an attempt instead of at its end
        self.explore = False          # this attempt runs hot on purpose
        self.step_max = 0             # highest route-plan step the
        # driver reported this attempt (its own mistake-localization)
        self.route_note = ""          # this start's route memo (the
        # model's own words), shown to the DAgger observer
        self.self_mode = False        # SELF-DRIVE LEG: the net's own
        # driver heads command this leg; System 2 does not steer it,
        # and its outcomes teach through the same channels -- the
        # agent practicing alone, the loop the eval measures
        self.cmd_label: tuple | None = None   # the newest drive
        # command as ([go, jump, grab], judged-frame stamp): a
        # driver-head training label, consumed by the main loop,
        # which joins it against its observation ring ON THE STAMP
        # (the frame the model judged, not the frame at reply time
        # ~1.7 s later) and pairs it with the command in force THEN
        # -- pairing with the current command would put the answer
        # inside the input, the compliance trap again
        self.lock = threading.Lock()  # has not changed (System 1 ->
        # System 2, felt every drive turn instead of at 6s escalation)


REFLECT = (
    "You are the strategist of an agent playing a video game. This is "
    "the agent's own plan document from earlier:\n{plan}\n\nWhat "
    "happened since the last revision:\n{events}\n\nRewrite the plan "
    "document. Under 140 words: numbered steps; mark steps that are "
    "DONE; state which step is CURRENT; keep at most 3 short lessons, "
    "replacing stale ones with anything just learned. Output only the "
    "document.")

RELEVANT = (
    "The player's current objective in this game: {objective}\n"
    "Look at this view. Is this place ON THE WAY to that objective "
    "-- part of the area the objective is in, not a distant or "
    "unrelated area? Answer with one word: YES or NO.")

ROUTE = (
    "You keep a ROUTE PLAN for ONE saved starting position in a video "
    "game. The images are from the latest attempt starting there: "
    "first the START view, then the FARTHEST PROGRESS reached, then "
    "where it ENDED. Attempt result: {outcome}.\nCurrent plan: "
    "{note}\nRewrite the plan, under 70 words, as 2-4 NUMBERED steps "
    "a player can follow, each 'MOVE <direction or technique> toward "
    "<visible landmark> until <what you should see>'. If the attempt "
    "failed at a specific step, FIX THAT STEP. Never list button or "
    "command counts. Output only the numbered plan.")


class System2(threading.Thread):
    """Gemma, live: round-robin over envs, naming and boxing intent.
    In drive mode it also carries THE STRATEGIST: a living plan
    document, rewritten by the model after every leg from what
    actually happened, persisted across runs. Tactics live in the
    per-env transcripts; strategy lives in the plan; both are the
    agent's own words."""

    def __init__(self, slots: list[Slot], events, log=log,
                 name_next: str = NAME_NEXT, coach: str = COACH,
                 drive: str | None = None, plan_text: str = "",
                 reflect: str = REFLECT, plan_path=None,
                 plan_hist=None, reflect_slot: int | None = None) -> None:
        super().__init__(daemon=True)
        from vlm import ChatSession, LlamaVLM
        self.vlm = LlamaVLM(thinking=False, timeout=45.0)
        self.slots = slots
        self.events = events          # append-only jsonl writer
        self.log = log
        self.name_next = name_next    # game knowledge lives in PROMPTS:
        self.coach_prompt = coach     # route-aware text is data, not code
        self.drive_template = drive   # DRIVE mode: Gemma steers directly
        self.plan_text = plan_text
        self.reflect_template = reflect
        self.plan_path = plan_path
        self.plan_hist = plan_hist
        self.reflect_slot = reflect_slot
        self.plan_version = 0
        self.reflections = 0
        self.reflect_rejects = 0
        self.reflect_queue: list[str] = []
        self._plan_lock = threading.Lock()
        self._last_reflect = 0.0
        self._reflecting = False
        # ROUTE NOTES: per-anchor memos, the model's own compression
        # of its attempts at one spot into reusable route knowledge.
        # Wired by main after construction (routes dict + path+lock).
        self.routes: dict = {}
        self.routes_path = None
        self.routes_lock = threading.Lock()
        self.route_queue: list[tuple] = []   # (anchor_id, frames, outcome)
        self.route_writes = 0
        self._last_route = 0.0
        self._routing = False
        self._block: list = [[None, 0] for _ in slots]  # BLOCKED
        # escalation state per env: (direction, consecutive near-zero
        # -movement commands in it)
        # short-timeout client for the relevance gate: a hung server
        # must not stall the fleet at a ratchet decision
        self.vlm_quick = None
        self.last_send_ok = [0.0] * len(slots)   # staleness gauges
        self._busy = [False] * len(slots)   # one in-flight send per
        # env: the dispatcher is the only writer of True, the worker
        # the only writer of False
        self._observe_t = [0.0] * len(slots)     # DAGGER cadence: on
        # self-drive legs the teacher watches at half rate and labels
        # WITHOUT steering -- correction on the exact states the
        # student's own choices produce (the compounding-imitation
        # cure; owner's audit, 2026-08-17)
        self.dagger_labels = 0
        self.drive = (drive.replace("{plan}", plan_text)
                      if drive else None)
        # one persistent conversation per env, pinned to one server slot:
        # the transcript IS the episodic memory (deaths, failed doors,
        # scene changes), and the slot's KV cache re-serves it for free
        self.sessions = ([ChatSession(self.vlm.base_url, slot_id=i,
                                      preamble=self.drive)
                          for i in range(len(slots))] if drive else [])
        self.lessons: list[str] = []  # run-level negative/positive notes
        self.calls = 0
        self.arr_unverified = 0
        self.rebox_hits = 0
        self.rebox_tries = 0
        self._rr = 0                  # rotating scan origin: a fixed
        self.stop_flag = False        # order starves the tail envs

    def current_objective(self) -> str:
        """The CURRENT step's text from the agent's own plan -- the
        direction that novelty must serve (undirected novelty
        diffuses: the owner measured agents settling wherever new
        views were cheapest)."""

        with self._plan_lock:
            plan = self.plan_text
        cur = None
        for line in plan.splitlines():
            if line.strip().upper().startswith("CURRENT:"):
                digits = "".join(ch for ch in line if ch.isdigit())
                cur = digits[:2] if digits else None
        if cur:
            for line in plan.splitlines():
                if line.strip().startswith(f"{int(cur)}."):
                    return line.strip()[:160]
        for line in plan.splitlines():
            if line.strip():
                return line.strip()[:160]
        return "make progress in the game"

    def relevant(self, frame) -> bool:
        """One yes/no bind: is this place on the way to the current
        objective? Binds are the reliable primitive (L-7); a NO stops
        the lateral ratchet from following novelty into the weeds.
        Fail-OPEN: an instrument failure must not block progress."""

        try:
            if self.vlm_quick is None:
                from vlm import LlamaVLM
                self.vlm_quick = LlamaVLM(thinking=False, timeout=8.0)
            reply = (self.vlm_quick._generate(
                [frame], RELEVANT.format(
                    objective=self.current_objective()),
                6, salt=f"rel-{time.time_ns()}",
                slot_id=self.reflect_slot, no_cache=True) or "")
            return not reply.strip().upper().startswith("NO")
        except Exception:
            return True

    COACH_EVERY = 25.0

    def _event(self, **row) -> None:
        write_event(self.events, {"t": time.time(), **row})

    def enqueue_report(self, text: str) -> None:
        with self._plan_lock:
            self.reflect_queue.append(text)
            del self.reflect_queue[:-12]

    def _reflect_once(self) -> None:
        try:
            with self._plan_lock:
                batch, self.reflect_queue = self.reflect_queue[:], []
                plan_now = self.plan_text
            reply = (self.vlm._generate(
                [], self.reflect_template.format(
                    plan=plan_now, events="\n".join(batch)),
                300, salt=f"ref-{time.time_ns()}",
                slot_id=self.reflect_slot, no_cache=True) or "")
            # the slot pin is LOAD-BEARING: unpinned calls land on
            # full conversation slots and the server clamps generation
            # to the leftover context - random mid-word truncation,
            # 10/10 reflections rejected (measured live, star3)
            reply = reply.strip()
            # semantic gate, not just length: a truncated or degenerate
            # reply must not become every session's preamble and the
            # persistent plan (audit 2026-08-16)
            ok = (40 <= len(reply) <= 1500 and "\n" in reply
                  and "CURRENT" in reply.upper()
                  and any(ch.isdigit() for ch in reply))
            if not ok:
                self.reflect_rejects += 1
                with self._plan_lock:
                    # the leg reports survive a bad revision
                    self.reflect_queue = batch + self.reflect_queue
                    del self.reflect_queue[:-12]
                return
            with self._plan_lock:
                self.plan_text = reply
                self.plan_version += 1
                self.reflections += 1
                preamble = self.drive_template.replace("{plan}", reply)
                for sess in self.sessions:
                    sess.preamble = preamble
            if self.plan_path is not None:
                self.plan_path.write_text(reply, encoding="utf-8")
            if self.plan_hist is not None:
                with open(self.plan_hist, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(
                        {"t": time.time(), "v": self.plan_version,
                         "text": reply}) + "\n")
            self._event(event="reflect", v=self.plan_version)
            self.log(f"plan v{self.plan_version}: "
                     f"{reply.splitlines()[0][:70]}")
        except Exception as error:
            self.log(f"strategist: {error}")
        finally:
            self._reflecting = False

    def _route_once(self) -> None:
        try:
            with self.routes_lock:
                if not self.route_queue:
                    return
                aid, frames, outcome = self.route_queue.pop(0)
                old = self.routes.get(str(aid), "none yet")
            reply = (self.vlm._generate(
                frames, ROUTE.format(note=old, outcome=outcome),
                90, salt=f"route-{time.time_ns()}",
                slot_id=self.reflect_slot, no_cache=True) or "").strip()
            if not (10 <= len(reply) <= 420):
                return
            with self.routes_lock:
                self.routes[str(aid)] = reply
                self.route_writes += 1
                if self.routes_path is not None:
                    tmp = dict(self.routes)
            if self.routes_path is not None:
                self.routes_path.write_text(
                    json.dumps(tmp, indent=0), encoding="utf-8")
        except Exception as error:
            self.log(f"route: {error}")
        finally:
            self._routing = False

    OBSERVER = (
        "You are watching a player practice a video game level; you "
        "advise but do not control. The player's current objective: "
        "{objective}.{route} The player's recent commands were: "
        "{cmds}. From this screenshot, state the single best next "
        "command, exactly in this format:\n"
        "GO: <right|forward-right|forward|forward-left|left|"
        "back-left|back|back-right|stop> JUMP: <YES|NO> "
        "GRAB: <YES|NO>")

    def _dagger_once(self, i: int, slot, frame, f_stamp) -> None:
        """DAGGER, STATELESS: label the student's own state with a
        one-shot call. The old path wrote the advice into the
        persistent drive transcript as if it had been executed --
        later labels then reasoned from a fictional trajectory, and
        the contaminated transcript carried into teacher legs
        (owner's audit). A one-shot sees the true recent commands
        (the student's own), advises, and leaves no residue."""

        with slot.lock:
            cmds = ", ".join(slot.cmds[-4:]) or "none yet"
            note = slot.route_note
            epoch = slot.epoch
        reply = (self.vlm._generate(
            [frame], self.OBSERVER.format(
                objective=self.current_objective(),
                route=(f" Route advice for this area: {note}."
                       if note else ""),
                cmds=cmds),
            24, salt=f"dag{i}-{time.time_ns()}", slot_id=i,
            no_cache=True) or "")
        self.calls += 1
        self.last_send_ok[i] = time.time()
        m = _GO.search(reply)
        if m is None:
            return
        go = m.group(1).lower().strip("-")
        if go != "stop" and go not in GO_DIRS:
            cands = [k for k in GO_DIRS if k.startswith(go[:4])]
            if go[:4] == "stop":
                go = "stop"
            elif len(cands) == 1:
                go = cands[0]
            else:
                return
        jump = bool(_JUMP.search(reply))
        grab = bool(_GRAB.search(reply))
        stick = 0 if go == "stop" else go_stick(go)
        with slot.lock:
            if slot.epoch != epoch or not slot.self_mode:
                return
            slot.cmd_label = (drv_label(stick, jump, grab), f_stamp)
        self.dagger_labels += 1
        self._event(env=i, event="dagger", go=go, jump=jump,
                    grab=grab)

    ARRIVE_AREA = 0.10

    DRIVE_REFRESH = 1.5

    REFLECT_EVERY = 45.0

    ROUTE_EVERY = 8.0

    def _drive_cycle(self) -> None:
        """GEMMA DRIVES EVERY ENV IN PARALLEL, WITH MEMORY: each env
        holds a persistent conversation on its own server slot, and
        each gets its OWN in-flight send. The old single-file round-
        robin delivered one command per env every ~7 s at 4 envs
        while directives persist 5 s -- the fleet outran its brain by
        construction and the thinker ran at a quarter of its server's
        capacity (night4, measured; L-31's other half). The
        dispatcher launches one worker per ready env; per-env
        transcripts, sessions, and block-state make the workers
        independent. Sessions reset at a token budget, carrying a
        lessons digest."""

        now = time.time()
        # THE STRATEGIST: after legs end, fold what happened back into
        # the plan. Runs on its OWN thread -- a 260-token generation
        # inline here stalled every env's steering (audit 2026-08-16).
        if self.reflect_queue and now - self._last_reflect \
                > self.REFLECT_EVERY and not self._reflecting:
            self._last_reflect = now
            self._reflecting = True
            threading.Thread(target=self._reflect_once,
                             daemon=True).start()
        if self.route_queue and now - self._last_route \
                > self.ROUTE_EVERY and not self._routing:
            self._last_route = now
            self._routing = True
            threading.Thread(target=self._route_once,
                             daemon=True).start()
        launched = False
        self._rr = (self._rr + 1) % len(self.slots)
        order = [(self._rr + k) % len(self.slots)
                 for k in range(len(self.slots))]
        for i in order:
            if self._busy[i]:
                continue
            s = self.slots[i]
            with s.lock:
                ready = (s.frame is not None
                         and ((not s.self_mode
                               and now - s.go_at > self.DRIVE_REFRESH)
                              or (s.self_mode
                                  and now - self._observe_t[i] > 3.0)))
            if ready:
                self._busy[i] = True
                threading.Thread(target=self._drive_env, args=(i,),
                                 daemon=True).start()
                launched = True
        if not launched:
            time.sleep(0.03)

    def _drive_env(self, i: int) -> None:
        try:
            self._drive_env_body(i)
        finally:
            self._busy[i] = False

    def _drive_env_body(self, i: int) -> None:
        slot = self.slots[i]
        with slot.lock:
            frame = None if slot.frame is None else slot.frame.copy()
            f_stamp = slot.stamp
            strip = list(slot.strip)
            note = slot.status_note
            slot.status_note = ""
            target = slot.target
            epoch = slot.epoch
            self_watch = slot.self_mode
        if self_watch:
            self._observe_t[i] = time.time()
            if frame is not None:
                try:
                    self._dagger_once(i, slot, frame, f_stamp)
                except Exception as error:
                    self.log(f"dagger: {error}")
            return
        if frame is None:
            return
        sess = self.sessions[i]
        try:
            # resets align to ATTEMPT boundaries: a mid-climb reset
            # wipes the tactical context the retry loop exists to
            # accumulate. Hard cap only as a last resort.
            # hard cap 7800: the budget must fit the server slot
            # (~8k) or the slot 400s every send until a hard drop --
            # 152 wasted calls and silent mid-leg amnesia, measured
            # (smoke-audit1). Attempt-boundary resets still preferred.
            if not sess.messages or sess.approx_tokens > 7800 \
                    or (sess.over_budget()
                        and note.startswith("PRACTICE")):
                sess.reset("; ".join(self.lessons[-10:]))
            status = note or "continuing"
            with slot.lock:
                va = slot.view_age
                m_acc, m_n = slot.moved_acc, slot.moved_n
                slot.moved_acc = 0.0
                slot.moved_n = 0
                prev_cmd = slot.cmds[-1] if slot.cmds else ""
            rate = m_acc / m_n if m_n >= 4 else None
            if rate is not None:
                # per-command outcome, from pixels: how much did the
                # view actually move since the LAST command? The
                # driver can drop a failing command now instead of
                # discovering it at attempt end.
                word = ("none" if rate < 0.010 else
                        "barely" if rate < 0.028 else
                        "some" if rate < 0.075 else "a lot")
                status += f" [MOVED: {word} since your last command]"
            # BLOCKED escalation: two consecutive near-zero-movement
            # commands in the SAME direction mean that way is a wall
            # or an unclimbable slope -- say the intelligent thing
            # (route around it), not just another stuck note
            prev_go = prev_cmd.split("+")[0] if prev_cmd else None
            blk = self._block[i]
            if rate is not None and prev_go:
                if rate < 0.028 and blk[0] == prev_go:
                    blk[1] += 1
                elif rate < 0.028:
                    blk[0], blk[1] = prev_go, 1
                else:
                    blk[0], blk[1] = None, 0
                if blk[1] >= 2:
                    status = (f"BLOCKED: your last {blk[1]} "
                              f"'{prev_go}' commands moved Mario "
                              "almost nowhere. That way is a wall or "
                              "an unclimbable slope from HERE. Do NOT "
                              "repeat it. Pick a DIFFERENT direction "
                              "and look for a path, ramp, or ledge "
                              "AROUND the obstacle. ") + status
            if va >= 3.0:
                status += f" [view unchanged {int(va)}s]"
            reply = sess.send(drive_view(frame, strip),
                              f"STATUS: {status}", 48) or ""
            self.calls += 1
            self.last_send_ok[i] = time.time()
            if note and "DIED" in note and target:
                self.lessons.append(f"Mario died heading to {target}")
            m = _GO.search(reply)
            if m is None:
                return
            go = m.group(1).lower().strip("-")
            if go != "stop" and go not in GO_DIRS:
                # fuzzy salvage: 'forwards' etc. should not discard the
                # whole reply (TARGET/JUMP ride along with it)
                cands = [k for k in GO_DIRS if k.startswith(go[:4])]
                if go[:4] == "stop":
                    go = "stop"
                elif len(cands) == 1:
                    go = cands[0]
                else:
                    return
            tm = _TGT.search(reply)
            new_target = (tm.group(1).strip().strip(".")[:60] if tm else "")
            reached = bool(_REACHED.search(reply))
            jump = bool(_JUMP.search(reply))
            grab = bool(_GRAB.search(reply))
            sm = _STEP.search(reply)
            step_n = int(sm.group(1)) if sm else 0
            stick = 0 if go == "stop" else go_stick(go)
            with slot.lock:
                if slot.epoch != epoch:
                    return    # the leg died mid-call: a reply computed
                    # from a dead leg's frame must not steer, credit,
                    # or pollute the new leg (audit 2026-08-16)
                slot.go_dir = stick
                slot.go_at = time.time()
                # every command the driver issues is a distillation
                # label: (what was on screen, what the commander said).
                # The label carries the STAMP of the frame the model
                # actually judged: median drive latency is 1,690 ms
                # (measured, night3b) -- pairing the label with the
                # frame at reply time mislabels by ~17 decisions of
                # walking. The main loop joins on the stamp instead.
                slot.cmd_label = (drv_label(stick, jump, grab), f_stamp)
                if jump:
                    # PRESS-RELEASE-PRESS: consecutive A decisions are
                    # one HELD A (3 native frames each) = one jump.
                    # A jump CHAIN needs edges: odd counts press, even
                    # counts release -- 5 gives three spaced jumps.
                    # The agent was mechanically unable to chain-jump
                    # before this (found on owner's push, 2026-08-16)
                    slot.jump_left = 5
                if grab:
                    slot.grab_left = 3
                if new_target:
                    slot.target = new_target
                slot.cmds.append(go + ("+J" if jump else "")
                                 + ("+G" if grab else ""))
                del slot.cmds[:-200]
                if step_n > slot.step_max:
                    slot.step_max = step_n
            self._event(env=i, event="drive", go=go, jump=jump, grab=grab,
                        target=new_target, reached=reached,
                        moved=(round(m_acc / m_n, 4) if m_n >= 4
                               else None),
                        turns=sess.turns, prompt_n=sess.last_prompt_n,
                        ms=round(sess.last_ms))
            if reached and (new_target or target):
                name = new_target or target
                with slot.lock:
                    if slot.epoch != epoch:
                        return
                    # a name pays ONCE per leg: six credits in 25 s on
                    # one door (measured 22:25) is the arrival farm.
                    # And a name pays only if the verifier SAW it
                    # recently: an arrival on a hallucinated target
                    # would teach both systems a lie.
                    fresh_name = name not in slot.history
                    now_r = time.time()
                    # arrival evidence, any of: the verifier SAW the
                    # named thing seconds ago (token overlap, not exact
                    # string -- a rename mid-claim broke equality); the
                    # screen blacked out (a door/warp transit); or the
                    # scene id changed (the strongest evidence there is)
                    seen = (slot.intent is not None
                            and now_r - slot.intent.boxed_at <= 6.0
                            and (set(name.lower().split())
                                 & set(slot.intent.name.lower().split())))
                    verified = (bool(seen)
                                or now_r - slot.blackout_at <= 4.0
                                or now_r - slot.scene_changed_at <= 4.0)
                    if fresh_name and verified:
                        # an unverified claim no longer burns the name
                        # for the leg (audit: one premature claim
                        # silenced the learning signal for that target)
                        slot.history.append(name)
                        slot.arrival_credit = name
                        slot.follow_dir = stick if stick else None
                        slot.follow_until = time.time() + 2.5
                    slot.target = None
                    slot.intent = None
                    slot.go_at = 0.0
                if fresh_name and verified:
                    self.lessons.append(f"reached {name}")
                    self._event(env=i, event="arrival", name=name)
                elif fresh_name:
                    self.arr_unverified += 1
                    self._event(env=i, event="arrival-unverified",
                                name=name)
        except Exception as error:
            self.log(f"system2: {error}")
            time.sleep(1.0)

    def _box_once(self, frame, name: str, salt: str):
        """One draw: measured 8/8 repeatable when the referent is
        visible, and a NONE is truthful (the referent is gone), so
        retries only double the cost of the truth."""

        box = parse_box(self.vlm._generate(
            [frame], BOX_TEMPLATE.format(statement=name), 24, salt=salt))
        self.calls += 1
        if box is not None and (box[2]-box[0]) * (box[3]-box[1]) <= 0.92:
            return box
        return None

    def _maybe_arrive(self, slot, i: int, name: str, box) -> bool:
        """Arrival is judged HERE, where the box is definitionally
        fresh -- the main loop's sparse fresh moments were missing it."""

        area = (box[2] - box[0]) * (box[3] - box[1])
        # doors are TALL AND NARROW: at true contact a door fills only
        # 4-8% of the frame (measured 20:19, box on the doorway at two
        # steps), sneaking under the area gate forever. Full-height
        # narrow contact is an arrival too.
        tall = (box[3] - box[1]) >= 0.5 and (box[2] - box[0]) >= 0.10
        if area < self.ARRIVE_AREA and not tall:
            return False
        with slot.lock:
            slot.history.append(name)
            slot.intent = None
            slot.want_bind = True
            slot.pending_name = None
            slot.arrival_credit = name
            slot.follow_box = box     # arrived NEAR it; now walk INTO it
            slot.follow_until = time.time() + 2.5
        self._event(env=i, event="arrival", name=name)
        return True

    def run(self) -> None:
        while not self.stop_flag:
            if self.drive:
                self._drive_cycle()
                continue
            # ONE task per cycle. FRESH BOXES ARE THE BLOODSTREAM: a
            # starving pursuit outranks everything (the first smoke let
            # the coach starve freshness to 4.5%). Then binds, then a
            # coach check, then mild re-box housekeeping.
            now = time.time()
            task = None
            stalest, age = None, 0.35
            for i, s in enumerate(self.slots):
                with s.lock:
                    if (s.frame is not None and s.intent is not None
                            and not s.intent.arrived
                            and now >= s.intent.next_try):
                        a = now - s.intent.boxed_at
                        if a > age:
                            stalest, age = i, a
            if stalest is not None and age > 1.2:
                task = ("rebox", stalest)
            self._rr = (self._rr + 1) % len(self.slots)
            order = [(self._rr + k) % len(self.slots)
                     for k in range(len(self.slots))]
            if task is None:
                for i in order:
                    s = self.slots[i]
                    with s.lock:
                        if s.frame is not None and (s.want_bind
                                                    or s.pending_name):
                            task = ("bind", i)
                            break
            if task is None:
                for i in order:
                    s = self.slots[i]
                    with s.lock:
                        if (s.frame is not None and len(s.strip) >= 3
                                and now - s.last_coach > self.COACH_EVERY):
                            task = ("coach", i)
                            s.last_coach = now
                            break
            if task is None and stalest is not None:
                task = ("rebox", stalest)
            if task is None:
                time.sleep(0.03)
                continue
            kind, i = task
            slot = self.slots[i]
            with slot.lock:
                frame = None if slot.frame is None else slot.frame.copy()
                strip = list(slot.strip)
                history = list(slot.history[-3:])
                live = slot.intent
                pending = slot.pending_name
            if frame is None:
                continue
            try:
                salt = f"{i}-{time.time_ns()}"
                if kind == "coach":
                    objective = live.name if live else "none yet"
                    hist = ", ".join(history) if history else "nothing yet"
                    reply = (self.vlm._generate(
                        strip + [frame],
                        self.coach_prompt.format(
                            k=len(strip) + 1, objective=objective,
                            history=hist),
                        48, salt=f"c-{salt}") or "").strip()
                    self.calls += 1
                    if reply.upper().startswith("OK"):
                        continue
                    m = re.search(r"TARGET:\s*(.+)", reply)
                    directive = re.search(r"DIRECTIVE:\s*([^\n]+?)"
                                          r"(?:TARGET:|$)", reply)
                    if m:
                        target = m.group(1).strip().strip(".")[:60]
                        text = (directive.group(1).strip()
                                if directive else "")[:80]
                        with slot.lock:
                            slot.pending_name = target
                            slot.coach_text = text or f"go to {target}"
                            slot.coach_until = time.time() + 4.0
                        self._event(env=i, event="coach", directive=text,
                                    target=target)
                elif kind == "bind":
                    if pending:
                        name = pending
                    else:
                        hist = (", ".join(history) if history
                                else "nothing yet")
                        reply = self.vlm._generate(
                            [frame], self.name_next.format(history=hist), 24,
                            salt=f"n-{salt}")
                        self.calls += 1
                        name = re.sub(
                            r"^[\s\d\.\-\*\)]+", "",
                            (reply or "").strip().splitlines()[0]
                            if (reply or "").strip() else "").strip()
                        if not name or name.upper().startswith("NONE") \
                                or len(name) > 60 or name in history:
                            continue
                    box = self._box_once(frame, name, f"b-{salt}")
                    if box is None:
                        with slot.lock:
                            if slot.pending_name == name:
                                slot.pending_name = None
                        continue
                    if self._maybe_arrive(slot, i, name, box):
                        continue      # already there: next intent
                    with slot.lock:
                        slot.intent = Intent(name, box)
                        slot.want_bind = False
                        slot.pending_name = None
                    self._event(env=i, event="bind", name=name,
                                box=[round(v, 3) for v in box])
                elif kind == "rebox" and live is not None:
                    box = self._box_once(frame, live.name, f"r-{salt}")
                    self.rebox_tries += 1
                    if box is not None:
                        self.rebox_hits += 1
                    if box is not None and not live.arrived \
                            and self._maybe_arrive(slot, i, live.name, box):
                        continue
                    with slot.lock:
                        if slot.intent is live:
                            if box is not None:
                                live.box = box
                                live.boxed_at = time.time()
                                live.misses = 0
                            else:
                                live.misses += 1
                                live.next_try = (time.time()
                                                 + 1.0 * live.misses)
                                if live.misses >= 4:
                                    slot.intent = None
                                    slot.want_bind = True
                                    self._event(env=i, event="lost",
                                                name=live.name)
            except Exception as error:
                self.log(f"system2: {error}")
                time.sleep(1.0)


class Verifier(threading.Thread):
    """A TARGET IS EARNED BY WHAT IS VISIBLE. One box draw per check on
    the driver's current target, round-robin over envs on a dedicated
    server slot (pinned conversations keep their KV). A hit is fresh
    geometry -- it becomes the slot's Intent, lighting the policy's mask
    channel and the film. Two consecutive NONEs kill the target and
    tell the driver what its own eyes said, so a wrong belief dies in
    seconds instead of surviving minutes (L-35). Instrument validated
    against hand-labeled film 2026-08-16: 35/36 agreement, zero
    false-visibles; the yes/no bind confirmed hallucinations and was
    rejected (29/36)."""

    EVERY = 2.5
    STRIKES = 2
    # bare surfaces are never targets: they are always visible, so the
    # box veto cannot kill them, and walking at one is the wall-hug
    # (filmed twice, v1 "red object" and v3 "stone wall", both at the
    # course mountain base). The drive prompt forbids them; the
    # machine enforces the contract at naming time. HEAD NOUN only:
    # 'painting on the wall' is a painting, not a wall (audit found
    # the bare word-match vetoing exactly such names).
    SURFACE_WORDS = {"wall", "walls", "floor", "ground", "ceiling",
                     "sky", "water", "ocean"}
    PREPS = {"on", "in", "of", "by", "at", "near", "under", "over",
             "beside", "behind", "above", "below", "next", "to"}

    @classmethod
    def is_surface(cls, name: str) -> bool:
        toks = re.findall(r"[a-z]+", name.lower())
        head = []
        for t in toks:
            if t in cls.PREPS:
                break
            head.append(t)
        return bool(head) and head[-1] in cls.SURFACE_WORDS

    def __init__(self, slots: list, events, server_slot: int,
                 log=log) -> None:
        super().__init__(daemon=True)
        from vlm import LlamaVLM
        self.vlm = LlamaVLM(thinking=False, timeout=45.0)
        self.slots = slots
        self.events = events
        self.server_slot = server_slot
        self.log = log
        self.calls = 0
        self.hits = 0
        self.vetoes = 0
        self.last_ok = 0.0            # staleness gauge for the heartbeat
        self._rr = 0
        self._last = [0.0] * len(slots)
        self._miss: list[tuple[str, int] | None] = [None] * len(slots)
        self.stop_flag = False

    def _event(self, **row) -> None:
        write_event(self.events, {"t": time.time(), **row})

    def run(self) -> None:
        # the WHOLE body is guarded: an exception outside the old try
        # (audit: the surface-veto event write) killed the thread and
        # silently revived minutes-long wrong-belief pursuit
        while not self.stop_flag:
            try:
                self._cycle()
            except Exception as error:
                self.log(f"verifier: {error}")
                time.sleep(1.0)

    def _cycle(self) -> None:
            now = time.time()
            task_i = None
            self._rr = (self._rr + 1) % len(self.slots)
            for k in range(len(self.slots)):
                i = (self._rr + k) % len(self.slots)
                s = self.slots[i]
                with s.lock:
                    ready = (s.frame is not None and s.target
                             and now - self._last[i] >= self.EVERY)
                if ready:
                    task_i = i
                    break
            if task_i is None:
                time.sleep(0.05)
                return
            i = task_i
            self._last[i] = now
            slot = self.slots[i]
            with slot.lock:
                frame = None if slot.frame is None else slot.frame.copy()
                target = slot.target
                epoch = slot.epoch
            if frame is None or not target:
                return
            if self.is_surface(target):
                with slot.lock:
                    if slot.target == target:
                        slot.target = None
                        slot.intent = None
                        if not slot.status_note:
                            slot.status_note = (
                                f"TARGET CHECK: '{target}' is a bare "
                                "surface - surfaces are never targets. "
                                "Pick a THING or a PASSAGE that leads "
                                "somewhere: a door, an opening, a "
                                "ramp, stairs, a path, an object.")
                self.vetoes += 1
                self._event(env=i, event="veto", name=target,
                            reason="surface")
                return
            box = parse_box(self.vlm._generate(
                [frame], BOX_TEMPLATE.format(statement=target), 24,
                salt=f"v{i}-{time.time_ns()}",
                slot_id=self.server_slot, no_cache=True))
            self.calls += 1
            self.last_ok = time.time()
            if box is not None and \
                    (box[2]-box[0]) * (box[3]-box[1]) > 0.92:
                box = None            # full-frame box is a non-answer
            with slot.lock:
                if slot.epoch != epoch:
                    self._miss[i] = None   # the leg died mid-call: a
                    return  # box from a dead leg's frame must not
                    # install fresh-stamped geometry into the new leg
                    # (audit: the driver thread has carried this guard
                    # all along; the verifier never did)
                if slot.target != target:
                    self._miss[i] = None   # stale count must not carry
                    return    # the driver moved on mid-call
                if box is not None:
                    self.hits += 1
                    self._miss[i] = None
                    slot.intent = Intent(target, box)
                    return
                prev = self._miss[i]
                misses = prev[1] + 1 if prev and prev[0] == target else 1
                self._miss[i] = (target, misses)
                if misses < self.STRIKES:
                    return
                if slot.view_age < 4.0:
                    # THE TRUCE: while the view is visibly changing,
                    # a box-miss is not evidence of hallucination --
                    # boxes cannot lock onto open terrain (drill
                    # smoke 1: every landform at the mountain base
                    # vetoed mid-climb, target churn every ~10s while
                    # ground was being GAINED). The verifier kills
                    # stagnant ghosts; the give-up clock kills moving
                    # circles; a working climb survives both.
                    return
                self._miss[i] = None
                slot.target = None
                slot.intent = None
                if not slot.status_note:
                    slot.status_note = (
                        f"TARGET CHECK: '{target}' was looked for "
                        "on screen twice and not found. If you ARE "
                        "looking at it right now, name it again "
                        "MORE SPECIFICALLY (color + kind, like "
                        "'red staircase'). Otherwise it is not "
                        "visible - drop it and pick something you "
                        "can clearly see.")
            self.vetoes += 1
            self._event(env=i, event="veto", name=target)


GO_DIRS = {"right": 0, "forward-right": 1, "forward": 2, "forward-left": 3,
           "left": 4, "back-left": 5, "back": 6, "back-right": 7}
GO_NAMES = {v: k for k, v in GO_DIRS.items()}
_GO = re.compile(r"GO:\s*([a-z\-]+)", re.IGNORECASE)
_TGT = re.compile(r"TARGET:\s*(.+?)\s*(?:REACHED:|$)",
                  re.IGNORECASE | re.DOTALL)
_REACHED = re.compile(r"REACHED:\s*YES", re.IGNORECASE)
_JUMP = re.compile(r"JUMP:\s*YES", re.IGNORECASE)
_GRAB = re.compile(r"GRAB:\s*YES", re.IGNORECASE)
_STEP = re.compile(r"STEP:\s*(\d)", re.IGNORECASE)


def go_stick(direction: str) -> int:
    """Screen-relative direction -> full-magnitude stick category.
    The auto camera sits behind Mario (C pinned), so screen-forward is
    stick N; the spec's direction order is E NE N NW W SW S SE."""

    return 1 + GO_DIRS[direction] * 3 + 2


def servo_stick(box) -> int:
    """The stick category that aims at the box's azimuth: octant from
    horizontal offset, full deflection. Pure controller geometry -- the
    same visible-referent servo that is this repo's only live-passed
    steering channel -- used as an act-time prior that seeds pursuit
    competence; the learner's own samples interleave and refine it."""

    cx = 0.5 * (box[0] + box[2])
    off = cx - 0.5
    if off < -0.35:
        d = 6            # W
    elif off < -0.12:
        d = 5            # NW
    elif off <= 0.12:
        d = 4            # N: straight ahead
    elif off <= 0.35:
        d = 3            # NE
    else:
        d = 2            # E
    # direction order in the spec: E NE N NW W SW S SE -> indices 0..7
    spec_index = {2: 0, 3: 1, 4: 2, 5: 3, 6: 4}[d]
    return 1 + spec_index * 3 + 2    # max magnitude


NO_BOX = np.zeros((96, 96, 1), dtype=np.uint8)   # the intent-box
# mask channel is RETIRED as a net input. At train time it correlated
# with the GO answer wherever the verifier had the target boxed; at
# fresh-boot eval it is structurally all-zero; and the shortcut
# between those two facts produced high training success with no
# autonomous competence TWICE (disease 7, and its regression when the
# sequence rebuild kept teacher rows mask-lit -- audit 2026-08-18).
# The channel stays in the observation for checkpoint-shape compat,
# permanently zero everywhere: act, train, persisted replay (scrubbed
# on load), eval. Boxes remain scaffolding (servo overrides, arrival
# gates, film) -- they are no longer an input the student can lean on.


def drive_view(frame: np.ndarray, strip: list) -> np.ndarray:
    """The driver's eye: NOW on top, the last ~8 s as three small PAST
    views in a bar below. One composited image costs the same tokens
    as the bare frame, and the strip already existed in the Slot --
    maintained every 2.5 s and shown to nobody (the one-frame driver
    could not see itself being stuck; owner's review, 2026-08-16)."""

    if not strip:
        return frame
    h, w = frame.shape[:2]
    canvas = np.zeros((h + 62, w, 3), dtype=np.uint8)
    canvas[:h] = frame
    x = 1
    for thumb in strip[-3:]:
        t = np.asarray(Image.fromarray(thumb).resize(
            (104, 60), Image.BILINEAR))
        canvas[h + 1:h + 61, x:x + 104] = t
        x += 105
    return canvas


NO_MOTION = np.full((96, 96, 1), 128, dtype=np.uint8)

PAST_STRIDE = 25    # decisions between stored past views (2.5 s at
# 10 Hz) -- the same cadence as the teacher's filmstrip, so student
# and teacher judge from the same visual context window


def gray96(obs: np.ndarray) -> np.ndarray:
    return obs.mean(axis=2, keepdims=True).astype(np.uint8)


def motion_ch(cur: np.ndarray, prev: np.ndarray) -> np.ndarray:
    """Gray temporal difference, 128 = still. One decision apart
    (100 ms), so slide drift, boulder approach and the policy's own
    momentum are all visible in it."""

    d = (cur.mean(axis=2).astype(np.int16)
         - prev.mean(axis=2).astype(np.int16))
    return np.clip(d + 128, 0, 255).astype(np.uint8)[..., None]


class LegMap:
    """Tolerant per-leg place memory. EXACT KEYS ARE BLIND (L-1,
    convicted a third time by night4: 4 revisit warnings and 0
    give-ups across six hours of filmed circling -- under a free
    camera an exact cell key never recurs, so the circling detector,
    the give-up clock, and every 'you have been here' signal were
    structurally dead, and the agent wandered because nothing could
    SEE it wandering). A place is the leader of a view cluster;
    recall is a nearest-neighbour test at cell tolerance. This map
    is also the leg's PROGRESS instrument: a leg still minting
    leg-new places is going somewhere (footholds, the leg clock);
    one that stopped is circling (give-up)."""

    def __init__(self, tau: float) -> None:
        self.tau = float(tau)
        self.vecs = np.zeros((0, 192), dtype=np.float32)
        self.seen: list[float] = []      # last visit per place
        self.marks: dict[int, str] = {}  # place -> arrival name

    def observe(self, vec: np.ndarray, now: float):
        """-> (is_new, prev_seen|None, mark|None, place_idx)."""

        if self.seen:
            d = np.linalg.norm(self.vecs - vec[None, :], axis=1)
            j = int(np.argmin(d))
            if float(d[j]) <= self.tau:
                prev = self.seen[j]
                self.seen[j] = now
                return False, prev, self.marks.get(j), j
        self.vecs = np.vstack([self.vecs,
                               vec.astype(np.float32)[None, :]])
        self.seen.append(now)
        return True, None, None, len(self.seen) - 1

    def mark(self, idx: int, name: str) -> None:
        if 0 <= idx < len(self.seen):
            self.marks[idx] = name


def main(argv: list[str]) -> int:
    def arg(name: str, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    run = Path(arg("--run"))
    out = Path(arg("--out"))
    n_envs = int(arg("--envs", 4))
    minutes = float(arg("--minutes", 10))
    leg_len = int(arg("--leg", 600))
    scarce = float(arg("--scarce", 0.5))   # fraction of legs from scarce
    self_frac = float(arg("--self-frac", 0.25))   # fraction of legs
    # the agent drives ITSELF (own driver heads command its own wire),
    # once the heads have trained enough to be worth practicing with.
    # Own action -> own outcome -> the same outcome-weighted losses:
    # the Sutton loop, and the exact distribution the fresh-boot
    # eval measures.
    seq_cap = max(SEQ_CAP, 2 * leg_len)   # the live trail must hold
    # a WHOLE leg (including clock extensions, hard cap 2x) or no
    # attempt trail ever starts at the leg's first decision and the
    # t0 truth the sequence engine trains on disappears
    # (smoke-audit1: --leg 900 left t0=0 across every persisted
    # success trail)
    hz = float(arg("--hz", 0))    # decision-rate cap: HARMONY IS A RATE
    init = arg("--init")          # MATCH. Headless the fleet runs ~3x
    # real time, and the world outruns every bind (measured 20:05:
    # bind->lost in ~3 s, fresh_frac 4-7%). System 2 thinks at ~4
    # calls/s; the loop must move at the speed the thinker can steer.
    seed = int(arg("--seed", 3))
    film = "--film" in argv
    film_stride = int(arg("--film-stride", 1))   # overnight runs:
    # every Nth frame (12 h at 10 fps x 4 envs is ~43 GB at stride 1)
    arrive_area = float(arg("--arrive-area", 0.10))
    # THE DRILL: every leg starts at the frontier of ONE scene and
    # RETRIES -- same anchor, same conversation -- until ground is
    # gained, then the start RATCHETS forward onto the newly banked
    # anchor. Built from the star4 autopsy (2026-08-16): the star run
    # spent 26% of its time in the star's scene (aimed starts chase
    # arrival-dense rooms, and door-rich rooms farm arrivals), and no
    # mechanism concentrated attempts at the one place progress lived.
    # Frontier ranking uses a pos_eval axis -- start SCHEDULING, the
    # same ring as --start-scene (L-6): the agent still sees pixels.
    drill_scene = arg("--drill")
    drill_axis = int(arg("--drill-axis", 1))
    drill_top = int(arg("--drill-pool", 12))
    drill_tries = int(arg("--drill-tries", 8))
    drill = drill_scene is not None
    prompts_path = arg("--prompts")
    name_next, coach_prompt, drive_prompt = NAME_NEXT, COACH, None
    plan_request = None
    reflect_template = REFLECT
    if prompts_path:
        loaded = json.loads(Path(prompts_path).read_text(encoding="utf-8"))
        name_next = loaded.get("name_next", NAME_NEXT)
        coach_prompt = loaded.get("coach", COACH)
        drive_prompt = loaded.get("drive")
        plan_request = loaded.get("plan_request")
        reflect_template = loaded.get("reflect", REFLECT)
    drive_mode = drive_prompt is not None
    if drive_mode and hz <= 0:
        # HARMONY IS A RATE MATCH (L-31): an unpaced drive run loses
        # every bind; refuse the footgun instead of quoting the law
        hz = 10.0
        log("drive mode without --hz: forcing 10 Hz pacer (L-31)")
    plan_text = ""
    plan_live = run / "plan-live.md"
    if drive_mode and "{plan}" in drive_prompt:
        if plan_live.exists():
            # THE LIVING PLAN: strategy revised by the agent's own
            # experience survives runs and sessions. Loading it IS the
            # agent remembering what it was doing.
            plan_text = plan_live.read_text(encoding="utf-8").strip()
            log(f"living plan loaded ({len(plan_text)} chars)")
        elif plan_request:
            # THE AGENT BRIEFS ITSELF: the first plan comes from the
            # driver model's OWN game knowledge -- never from a human
            # or an outer model playing the game for it.
            from vlm import LlamaVLM
            planner = LlamaVLM(thinking=False)
            plan_text = (planner._generate(
                [], plan_request, 400,
                salt=f"plan-{time.time_ns()}") or "").strip()
            plan_live.write_text(plan_text, encoding="utf-8")
    out.mkdir(parents=True, exist_ok=True)
    stop_file = out / "STOP"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)

    # cells load too: the agent BANKS what it discovers -- a scene entry
    # becomes a savestate anchor with a replayable segment, so one
    # breakthrough is a permanent start for every later leg and for the
    # explorer. Without banking, a painting entry evaporates at leg end.
    archive = Archive.load(run / "archive")
    cell_params = CellParams(16, 12, 8)
    scene_counts: dict = {}
    for a in archive.anchors:
        k = tuple(a.scene_eval)
        scene_counts[k] = scene_counts.get(k, 0) + 1
    anchors = [a for a in archive.anchors if len(a.pos_eval) == 3]
    # scarce scenes are where progress lives: half of all legs start
    # from anchors weighted by inverse scene frequency (of 7,763
    # anchors, three are inside the castle -- a uniform draw would
    # start an interior leg 0.04% of the time, and the paintings
    # would stay structurally unreachable)
    scene_count: dict = {}
    for a in anchors:
        key = tuple(a.scene_eval)
        scene_count[key] = scene_count.get(key, 0) + 1
    # scarce mass is further weighted by each anchor's VLM bias (pixels
    # -only, game-agnostic): route-relevant sights outdraw dead ends
    scarce_w = np.array([(0.05 + a.bias) / scene_count[tuple(a.scene_eval)]
                         for a in anchors], dtype=np.float64)
    scarce_w /= scarce_w.sum()
    # SPAWN COVERAGE: the entitlement eval starts from power-on, and
    # the shallowest-lineage anchors are the spawn region -- a slice
    # of legs starts exactly where the eval will, or the route's
    # first steps stay the least-practiced part of the whole map
    spawn_anchors = sorted(anchors, key=lambda x: x.depth)[
        :max(16, len(anchors) // 50)]
    log(f"{len(anchors)} start anchors over scenes "
        f"{ {'-'.join(map(str, k)): v for k, v in scene_count.items()} }")

    # -- drill state ---------------------------------------------------
    drill_bad: set = set()        # anchors that must never start a leg
    drill_seen_ok: set = set()
    drill_attempts: dict = {}     # anchor_id -> attempts, all envs
    drill_anchor: list = [None] * n_envs
    drill_att = [0] * n_envs      # attempt number at the current anchor
    drill_dry = [0] * n_envs      # attempts since ground was last gained
    drill_last = [""] * n_envs    # digest of the previous attempt
    drill_best_new: list = [None] * n_envs  # (axis, id) banked this leg
    drill_peak: float | None = None         # highest axis ever banked
    drill_val: dict = {}          # anchor_id -> SETTLED axis value: the
    # honest worth of a start, measured 2.5s after restore. Bank-time
    # values can be flight apexes (smoke 1); the same anchor can even
    # settle differently per attempt (smoke 2: a10306 737 vs 852 --
    # the policy's first steps decide whether a narrow crest holds)
    drill_stand = 0.0             # highest settled value ever observed
    ratchets = 0
    # ADVANTAGE-WEIGHTED IMITATION on same-start attempts: repeated
    # trials from ONE savestate make advantages well-defined with no
    # critic and no bootstraps -- none of the six A2C diseases (L-21).
    # An attempt's trail enters the replay weighted by how much it
    # beat THIS anchor's own trailing baseline; a fixated dead-end's
    # attempts all match their baseline (advantage ~0), so the
    # tree-climbing local minimum reinforces nothing.
    drill_rel: dict = {}          # anchor_id -> passed the relevance
    # bind (lateral tips only; uphill gains skip the gate)
    drill_scores: dict = {}       # anchor_id -> trailing attempt scores
    leg_bonus = [0.0] * n_envs    # scene entries / counter-ups earned
    leg_arr = [0] * n_envs        # verified arrivals this leg (scores
    # the attempt in every drive mode)
    attempt_trail: list[list] = [[] for _ in range(n_envs)]
    att_frames: list[list] = [[] for _ in range(n_envs)]  # start/best
    # native frames of this attempt -- the route memo is written from
    # WHAT WAS SEEN, not from command tallies (the first memos
    # compressed button counts: a seismograph of churn, not a route)
    att_best_at = [0.0] * n_envs
    # THE FRONTIER IS NOT UPHILL; IT IS NEW GROUND (L-3, relearned).
    # The route to this game's objective spirals: long stretches of
    # correct progress are lateral or flat, and an axis-locked score
    # calls them worthless -- which is why every filmed attempt
    # rammed the slope in front of it (owner's ruling). New cells
    # minted against the GLOBAL archive are direction-agnostic
    # exploration currency; lateral banks can ratchet the start.
    leg_new_cells = [0] * n_envs
    drill_last_bank: list = [None] * n_envs   # (anchor_id, axis) of
    # the LAST bank this attempt -- the deepest point of new ground

    # attempt-score baselines + pool hygiene survive the process
    # (owner's audit: in-memory baselines reset every run; night4:
    # ~14% of fleet time re-proved apex-liars the revalidator had
    # already convicted). Loaded HERE so the drill pool respects the
    # blacklist from its very first draw. SCORE HISTORIES ARE
    # CURRENCY-VERSIONED: baselines recorded under an older economy
    # would mislabel every new attempt's advantage, so they drop on
    # version change; the blacklist and settled values are axis
    # truths and always load.
    global_scores: list[float] = []
    try:
        _sc = json.loads((run / "replay" / "scores.json")
                         .read_text(encoding="ascii"))
        drill_bad.update(int(v) for v in _sc.get("bad", []))
        drill_val.update({int(k): float(v) for k, v in
                          _sc.get("settled", {}).items()})
        if _sc.get("v") == 2:
            drill_scores.update({int(k): list(v)[-8:] for k, v in
                                 _sc.get("anchors", {}).items()})
            global_scores = list(_sc.get("global", []))[-200:]
        else:
            log("score baselines: old currency, starting fresh (v2)")
    except Exception:
        pass

    def drill_frame_ok(a) -> bool:
        """A near-uniform stored frame is a TRANSIT state -- a warp's
        white fade or a door's blackout banked with warp telemetry
        (eight pure-white y=1000 anchors found 2026-08-16, ranked top
        of the frontier). Never start a drill leg on one."""

        if a.anchor_id in drill_seen_ok:
            return True
        if a.anchor_id in drill_bad:
            return False
        try:
            img = np.asarray(Image.open(
                archive.root / a.frame_file).convert("L"))
            if float(img.std()) < 8.0:
                drill_bad.add(a.anchor_id)
                return False
        except Exception:
            drill_bad.add(a.anchor_id)
            return False
        drill_seen_ok.add(a.anchor_id)
        return True

    def drill_value(x) -> float:
        # settled value where observed, recorded value until then
        return drill_val.get(x.anchor_id, float(x.pos_eval[drill_axis]))

    def drill_pool() -> list:
        cands = [x for x in archive.anchors
                 if "-".join(map(str, x.scene_eval)) == drill_scene
                 and len(x.pos_eval) == 3
                 and x.anchor_id not in drill_bad]
        cands.sort(key=drill_value, reverse=True)
        top = [x for x in cands[:drill_top * 2]
               if drill_frame_ok(x)][:drill_top]
        # blend in the NEWEST banked tips: a lateral frontier never
        # ranks by axis, but the newest mints ARE the frontier (L-3)
        newest = sorted(cands, key=lambda x: x.anchor_id)[-8:]
        seen_ids = {x.anchor_id for x in top}
        for x in newest:
            if (x.anchor_id not in seen_ids and drill_frame_ok(x)
                    and drill_rel.get(x.anchor_id, True)):
                top.append(x)
                seen_ids.add(x.anchor_id)
        return top

    def drill_adopt(i: int, exclude: int = -1):
        """Least-attempted first inside the frontier pool, preferring
        anchors no other env is currently drilling (four transcripts
        attacking four spots beats four attacking one)."""

        cands = [x for x in drill_pool() if x.anchor_id != exclude]
        if not cands:
            return None
        cands.sort(key=lambda x: (drill_attempts.get(x.anchor_id, 0),
                                  -drill_value(x)))
        taken = {drill_anchor[j].anchor_id for j in range(n_envs)
                 if j != i and drill_anchor[j] is not None}
        fresh = [x for x in cands if x.anchor_id not in taken]
        return (fresh or cands)[0]

    if drill:
        pool0 = drill_pool()
        if not pool0:
            log(f"DRILL: no usable anchors in scene {drill_scene}")
            return 2
        log(f"DRILL scene {drill_scene}: pool of {len(pool0)}, axis "
            f"{drill_axis} range "
            f"{float(pool0[-1].pos_eval[drill_axis]):.0f}.."
            f"{float(pool0[0].pos_eval[drill_axis]):.0f}, "
            f"{len(drill_bad)} transit anchors blacklisted")

    net = Net().to(device)
    if init:
        ck = torch.load(init, map_location=device, weights_only=False)
        sd = ck.get("model", ck)
        w0 = sd.get("conv.0.weight") if hasattr(sd, "get") else None
        if w0 is not None and w0.shape[1] in (5, 8):
            # CRASH RESUME: a live Net checkpoint (e.g. a previous
            # run's policy-latest.pt) loads whole -- a 24 h run must
            # not restart its learning from the donor (audit: nothing
            # consumed the 30 s checkpoints). widen_ckpt migrates any
            # older shape losslessly; strict=False lets genuinely new
            # modules (gru, driver heads) start fresh.
            sd = widen_ckpt(sd)
            gaps = net.load_state_dict(sd, strict=False)
            log(f"net RESUMED from {init}"
                + (f" (fresh: {sorted({k.split('.')[0] for k in gaps.missing_keys})})"
                   if gaps.missing_keys else ""))
        else:
            net.init_from_bc(init, device)
            log(f"trunk initialised from {init}")
    optim = torch.optim.Adam(net.parameters(), lr=5e-5)
    hid = torch.zeros(n_envs, Net.HID, device=device)   # the
    # recurrent state, one row per env; zeroed on every restore (a
    # teleport has no history)
    # NO KL anchor to the donor anymore: that was an A2C-era safeguard
    # (L-21) and the donor's prior is BABBLE -- anchoring the executor
    # to randomness was measured fighting the bridge (owner's review,
    # 2026-08-16 evening). The entropy floors are the collapse brake.

    config = Config()
    adapter = load_adapter(config.game)
    root = out / "env" / time.strftime("%Y%m%d-%H%M%S")
    root.mkdir(parents=True, exist_ok=True)
    factory = EvalSavestateSm64ProcessFactory(
        REPO, connect_timeout_seconds=float(config.connect_timeout_s))
    ledger = BootLineageLedger(root / "boot-lineages.jsonl")
    tap = Tap()
    pool = EvalSavestateEnvironmentPool.for_size(
        root / "instances", size=n_envs, process_factory=factory,
        lineage_factory=ledger.mint,
        receive_timeout_seconds=float(config.transport_watchdog_s),
        sealed_telemetry_callback=tap)
    scripts = [adapter.new_reset_script(config) for _ in range(n_envs)]
    for i, s in enumerate(scripts):
        s.seed = seed * 131 + i
        s.reset()
    # the pursuit policy does not steer the camera: a spinning view
    # takes the referent out of frame within a second and every re-box
    # fails (measured: 48 of 59 pursuits LOST). The auto-camera keeps a
    # stable chase view; C is pinned like Start, geometry untouched.
    babbles = [Babble(HEADS, NEUTRAL_IDX, {"Start", "C"},
                      np.random.default_rng(seed * 733 + i), hold_max=20)
               for i in range(n_envs)]

    events = open(out / "intents.jsonl", "a", encoding="utf-8")
    metrics = open(out / "metrics.jsonl", "a", encoding="ascii")

    # PERSISTENT MEMORY: lessons survive across runs at archive level.
    # Learning means not making the same mistake twice (the owner's
    # ruling, 2026-08-16): deaths, give-ups and arrivals are written
    # with the view-cell where they happened, seeded into the driver's
    # first conversation, and recalled as MEMORY status lines when
    # Mario stands where a lesson was learned. Pixels + the agent's
    # own words only.
    lessons_path = run / "lessons.jsonl"
    mem_texts: list[str] = []
    mem_vec_rows: list[np.ndarray] = []
    mem_vec_texts: list[str] = []
    mem_vec_kinds: list[str] = []
    if lessons_path.exists():
        for line in open(lessons_path, encoding="utf-8"):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row["text"] not in mem_texts:
                mem_texts.append(row["text"])
            if "vec" in row:
                mem_vec_rows.append(np.asarray(row["vec"],
                                               dtype=np.float32))
                mem_vec_texts.append(row["text"])
                mem_vec_kinds.append(row.get("kind", ""))
    mem_seed = mem_texts[-12:]
    mem_vecs = (np.stack(mem_vec_rows) if mem_vec_rows
                else np.zeros((0, 192), dtype=np.float32))
    # death zones as their own matrix: the survival channel checks
    # proximity to THESE every decision, so the lookup must not scan
    # arrival/giveup rows too
    death_vecs = (np.stack([v for v, k in zip(mem_vec_rows,
                                              mem_vec_kinds)
                            if k == "death"])
                  if any(k == "death" for k in mem_vec_kinds)
                  else np.zeros((0, 192), dtype=np.float32))
    lessons_file = open(lessons_path, "a", encoding="utf-8")
    mem_note_t = [0.0] * n_envs
    mem_recalls = 0

    def remember(kind: str, text: str, at_vec: np.ndarray, scene) -> None:
        # place = the view's pooled vector; recall is TOLERANT (<= tau)
        # because an exact cell key never recurs under a free camera
        # (L-2; measured: 0 recalls across two smokes on exact keys)
        nonlocal mem_vecs, death_vecs
        mem_vecs = np.vstack([mem_vecs,
                              at_vec.astype(np.float32)[None, :]])
        mem_vec_texts.append(text)
        mem_vec_kinds.append(kind)
        if kind == "death":
            death_vecs = np.vstack([death_vecs,
                                    at_vec.astype(np.float32)[None, :]])
        lessons_file.write(json.dumps({
            "t": time.time(), "kind": kind, "text": text,
            "vec": [round(float(v), 4) for v in at_vec],
            "scene": list(scene) if scene else []}) + "\n")
        lessons_file.flush()
    slots = [Slot() for _ in range(n_envs)]
    system2 = System2(slots, events, name_next=name_next,
                      coach=coach_prompt, drive=drive_prompt,
                      plan_text=plan_text, reflect=reflect_template,
                      plan_path=plan_live,
                      plan_hist=run / "plan-history.jsonl",
                      reflect_slot=n_envs + 1)
    # slot split (audit): the verifier's 2.5 s cadence was serializing
    # behind 300-token reflections and 3-image route memos on ONE
    # shared slot. Verifier owns slot n_envs; reflect/route/relevance
    # share n_envs+1. The server must run --parallel (envs + 2).
    system2.lessons.extend(mem_seed)   # past runs speak first
    # ROUTE NOTES: the model's own compression of attempts at one
    # spot into reusable words. Persisted at archive level; inherited
    # up the ratchet; injected into every retry of that spot.
    routes_path = run / "routes.json"
    if routes_path.exists():
        try:
            system2.routes = json.loads(
                routes_path.read_text(encoding="utf-8"))
        except ValueError:
            system2.routes = {}
    system2.routes_path = routes_path
    log(f"route notes loaded: {len(system2.routes)}")
    verifier = None
    if drive_mode:
        log("DRIVE mode: Gemma steers the controller directly")
        (out / "plan.txt").write_text(system2.drive, encoding="utf-8")
        # the verifier owns server slot n_envs: run the server with
        # --parallel (envs + 1) so conversations keep their pinned KV
        verifier = Verifier(slots, events, server_slot=n_envs)

    phase = ["RESET"] * n_envs
    reset_fails = [0] * n_envs
    states = [GameState.invalid(n_counters=1, n_channels=3)
              for _ in range(n_envs)]
    settle = [False] * n_envs
    obs = [None] * n_envs
    motion = [NO_MOTION.copy() for _ in range(n_envs)]  # gray temporal
    # difference vs the previous decision; reset to still on every
    # restore so a teleport never reads as movement
    past_gray: list = [collections.deque(maxlen=3)
                       for _ in range(n_envs)]   # the student's
    # filmstrip: 3 past gray views at PAST_STRIDE spacing, reset to
    # the current view on restore (a teleport has no history)
    leg_t = [0] * n_envs
    leg_started = [0.0] * n_envs
    eps_babble = [False] * n_envs
    fresh_hits = [0, 0]               # (fresh decisions, play decisions)
    fresh_env = [[0, 0] for _ in range(n_envs)]

    # SPATIAL MEMORY, pixels-only. A sliding view-anchor per env times
    # how long the view has stayed inside cell tolerance (the wall-hug
    # detector: the self3 film showed minutes of unchanged view with no
    # part of the system aware of it). A per-leg map of the archive's
    # own cell keys marks circling back, annotated with the agent's own
    # arrival names. Both speak to the driver through STATUS lines --
    # the machine reports what the pixels already said; it feeds no
    # gameplay truth (L-39).
    view_anchor = [None] * n_envs
    view_since = [0.0] * n_envs
    stuck_last_note = [0.0] * n_envs
    stuck_tau = 1.35                  # L-1: between noise floor and walk
    leg_map = [LegMap(stuck_tau) for _ in range(n_envs)]
    # sustained leg-novelty stretch: the pixel-legal FOOTHOLD currency
    # (night4: archive-novelty streaks can never fire on explorer-
    # covered ground, so no checkpoint minted above 1489 all night and
    # every summit attempt re-climbed 500 units against the clock). A
    # leg that keeps finding leg-new places for 12 s is genuinely
    # moving through space -- bankable wherever it happens.
    legnov_start = [0.0] * n_envs
    legnov_last = [0.0] * n_envs
    stuck_events = 0
    revisit_events = 0
    # THE GIVE-UP RULE: pursue-time accrues only on frames whose view
    # cell was ALREADY seen this leg -- the archive's novelty currency.
    # A climb that keeps finding new ground never accrues; bonking a
    # locked door, bashing a slope, or circling a moat accrues to the
    # cap and the target is abandoned for the leg (filmed 2026-08-16:
    # 48 s hammering one star-locked door, twice told no by the game).
    tgt_norep: list[dict] = [dict() for _ in range(n_envs)]
    leg_giveup: list[set] = [set() for _ in range(n_envs)]
    last_obs_t = [0.0] * n_envs
    leg_new_t = [0.0] * n_envs    # last moment this leg saw a view it
    # had not seen THIS LEG. On explorer-covered ground the archive
    # knows every view (362k cells blanket the mountain), so the
    # global not-new test brands a genuine climb as "going nowhere"
    # and kills its target at 20s -- the drill accrues give-up time
    # leg-locally instead (star4 autopsy: 465 give-ups, 70 arrivals)
    giveups = 0
    arrive_scenes: list[tuple] = []   # scenes of recent arrivals

    # ARRIVAL-IMITATION: the learner trains only on pursuit trails that
    # ended in an arrival -- the one learning rule that improved a
    # policy today (BC-t3, 2.7x control), with none of the six diseases
    # that killed seven A2C runs. Success is the label; silence teaches
    # nothing; scaffolding steps in a successful trail are worth
    # imitating too.
    seq: list[list] = [[] for _ in range(n_envs)]   # ordered rows
    # [obs8, cmd, act, lab|None, lab_src, a_ok] -- labels are written
    # IN PLACE by the stamp join, so any harvested slice carries
    # its labels naturally
    seq_t0 = [True] * n_envs      # row 0 of seq[i] IS the leg's first
    # decision (true zero-hidden-state point); goes False the moment
    # the cap trims history -- the sequence engine must never be told
    # h=0 where it was not (audit 2026-08-18)
    # THE TRAINING ENGINE IS REPLAYED AND SUSTAINED. The old design
    # took ONE gradient step per fresh batch and discarded the data:
    # ~4 steps/minute on a 4M-param net at lr 5e-5 -- starvation by
    # construction (measured: 19 compliance updates moved 0.45 ->
    # 0.49 while the 4090 sat idle). Supervised labels are reusable;
    # the buffers below feed steps EVERY loop iteration.
    # EXPERIENCE SURVIVES THE PROCESS: trails load from <run>/replay
    # and save hourly + at shutdown (v2, sequence-aware: a recurrent
    # student trains on ORDERED windows with burn-in, which flat
    # shuffled rows cannot provide -- owner's audit. v1 files are
    # dropped with a note: their driver labels carried the pre-cure
    # 1.7 s skew and their rows lost ordering under cream).
    from ge.replay_store import (SRC_DAGGER, SRC_SELF, SRC_TEACHER,
                                 cream_trails, load_trails,
                                 save_trails, trail_rows)
    replay_dir = run / "replay"
    succ_replay: list[tuple] = load_trails(replay_dir / "succ.npz")
    star_replay: list[tuple] = load_trails(replay_dir / "star.npz")
    neg_replay: list[tuple] = load_trails(replay_dir / "neg.npz")
    for _t in (*succ_replay, *star_replay, *neg_replay):
        _t[0][:, :, :, 4] = 0    # the retired mask channel: rows
        # persisted by any earlier run must not re-import the
        # box-shortcut into training (audit 2026-08-18)
    labels_n = sum(int((t[4] >= 0).sum()) for t in succ_replay)
    if succ_replay or star_replay or neg_replay:
        log(f"replay loaded: succ={trail_rows(succ_replay)} rows, "
            f"star={trail_rows(star_replay)}, "
            f"neg={trail_rows(neg_replay)}, labels={labels_n}")
    elif (replay_dir / "succ.npz").exists():
        log("v1 replay on disk is not sequence-aware: starting fresh")
    comp_replay: list[tuple] = []   # (obs8, cmd, stick, jumpflag):
    # THE BRIDGE -- every decision with a live command is a label,
    # trained through the REACTIVE forward (no GRU in the graph, head
    # memory-columns read zeros). The old h=0 claim of harmlessness
    # was FALSE: gru(z, 0) is nonzero, so shuffled one-step batches
    # were training a reset-every-sample memory at the stack's
    # highest cadence, against the sequence engine (measured: head
    # column grad 2.37, GRU grad 0.0117 per update -- audit
    # 2026-08-18)
    comp_updates = 0
    comp_ent_window: list[float] = []
    gauges: dict = {}             # per-head entropy spring windows,
    # shared by the sequence engine (train_step_sequences)
    # the observation ring: (stamp, row-ref) for the last ~2.5 s per
    # env -- a driver label lands on the ROW whose frame the teacher
    # judged (stamp join; median reply latency 1,690 ms measured)
    obs_ring: list = [collections.deque(maxlen=25)
                      for _ in range(n_envs)]
    drv_drops = 0                 # labels with no ring match
    self_leg = [False] * n_envs   # this leg runs on the agent's own
    self_cmd_t = [-999] * n_envs  # driver heads (see --self-frac)
    self_legs_n = 0
    self_cmds_n = 0
    # SURVIVAL PAYS (the night1 bottleneck: 4,806 negative updates,
    # zero positive ones for evasion that worked). Crossing a
    # remembered death zone alive and MOVING harvests the trail.
    hazard_deadline = [0.0] * n_envs
    hazard_seen: list[set] = [set() for _ in range(n_envs)]
    leg_surv = [0] * n_envs
    surv_harvests = 0
    # (attempt-score baselines + pool hygiene load EARLY, before the
    # drill pool builds -- see the block above drill_frame_ok)

    def persist_replays(block: bool = False) -> None:
        """Snapshot trails + baselines. Rows copied on the caller's
        thread; serialization on a worker unless block=True."""

        succ_rows = cream_trails(succ_replay, 9000)
        star_rows = list(star_replay)
        neg_rows = list(neg_replay)
        sc_blob = json.dumps({
            "v": 2,   # the scoring currency (L-49 economy)
            "anchors": {str(k): v[-8:] for k, v in
                        drill_scores.items()},
            "global": global_scores[-200:],
            "bad": sorted(drill_bad),
            "settled": {str(k): round(float(v), 1) for k, v in
                        drill_val.items()}})

        def _write() -> None:
            try:
                save_trails(replay_dir / "succ.npz", succ_rows)
                save_trails(replay_dir / "star.npz", star_rows)
                save_trails(replay_dir / "neg.npz", neg_rows)
                (replay_dir / "scores.json").write_text(
                    sc_blob, encoding="ascii")
            except Exception as error:
                log(f"replay save: {error}")
        if block:
            _write()
        else:
            threading.Thread(target=_write, daemon=True).start()

    seg_actions: list[list] = [[] for _ in range(n_envs)]  # replayable
    # leg segment, in the archive's head order
    leg_parent = [-1] * n_envs
    leg_scenes: list[set] = [set() for _ in range(n_envs)]
    leg_banks = [0] * n_envs      # novelty banks this leg (capped)
    leg_peak_axis = [0.0] * n_envs  # this attempt's best axis value
    base_counter = [-1] * n_envs  # leg-start counter value (restored
    # savestates carry counters; only EARNED increases fire)
    leg_counter_done = [False] * n_envs  # once per leg
    leg_boss_done = [False] * n_envs     # held-boss bonus, once per leg
    last_bank_t = [0.0] * n_envs  # spacing, like the explorer's gap
    new_since_bank = [0] * n_envs  # new-cell streak: the currency that
    # still moves when 362k cells blanket the mountain's VIEWS (the
    # anchor-far gate measured unreachable mid-climb: nearest-anchor
    # median 1.58 vs the 3.0 it needs, 0 of 68 climb frames bankable)
    banked = 0
    peak_counter = 0
    last_save = time.time()
    last_snap = time.time()
    snap_n = 0
    drill_rel_pending: set = set()
    comp_hits = 0                 # policy chose the commanded sector
    comp_total = 0                # decisions with a live direction
    comp_hits_w = 0               # windowed copies: lifetime ratios
    comp_total_w = 0              # cannot move late in a 3h run and
    # would lie to a 15-minute heartbeat (audit 2026-08-16)
    comp_ema = [0.0] * n_envs     # per-env compliance, anneals scaffold
    arrivals = 0
    binds_seen = 0
    legs = 0
    deaths = 0
    updates = 0
    neg_updates = 0
    losses = []

    film_dir = out / "film"
    film_n = [0] * n_envs
    if film:
        film_dir.mkdir(exist_ok=True)
        for i in range(n_envs):
            # number past existing frames: a fresh counter overwrites
            # an earlier session's film (the traj-file lesson, again)
            old = sorted(film_dir.glob(f"e{i}-f*.jpg"))
            if old:
                film_n[i] = int(old[-1].stem.split("-f")[1])

    def restart_leg(i: int, reason: str = "start") -> None:
        nonlocal legs, ratchets, self_legs_n
        ended = leg_started[i] > 0
        was_self = self_leg[i]
        dur = int(time.time() - leg_started[i]) if ended else 0
        gained = leg_banks[i] > 0
        # this leg's trail belongs to this restart, whatever path
        # called it (time limit, death, or a mid-frame reject) -- the
        # old done-path clear let reject-restarts leak rows across legs
        attempt_trail[i] = seq[i][:]
        att_t0 = seq_t0[i]
        seq[i] = []
        seq_t0[i] = True
        with slots[i].lock:
            cmd_tally = collections.Counter(slots[i].cmds)
            slots[i].cmds = []
        tally_s = (", ".join(f"{k} x{n}"
                             for k, n in cmd_tally.most_common(4))
                   or "none")
        score_v, aw = 0.0, 0.0
        scoreable = (ended and (drill or drive_mode)
                     and leg_parent[i] >= 0)
        if scoreable:
            # EVERY drive-mode leg is an ATTEMPT (owner's audit:
            # outside the drill, good and bad commands all weighed
            # 1.0). Scores are MODE-INDEPENDENT machine outcomes only
            # -- cells (death-quartered), banks, scene/boss/counter
            # bonuses, drill axis gain. VLM-claimed arrivals pay
            # nothing here: teacher and self legs share one baseline
            # and REACHED was once an arrival farm (L-37). The
            # cold-start rule lives in ge.scoring.attempt_weight: no
            # per-anchor baseline -> judged against the GLOBAL
            # trailing distribution; a failure teaches zero from the
            # first leg (the old aw=0.5 default paid failures).
            axis_g = 0.0
            if drill and drill_anchor[i] is not None:
                axis_g = leg_peak_axis[i] - drill_value(drill_anchor[i])
            score_v = attempt_score(leg_new_cells[i], leg_banks[i],
                                    leg_bonus[i], reason == "death",
                                    axis_g)
            key_a = (drill_anchor[i].anchor_id
                     if drill and drill_anchor[i] is not None
                     else leg_parent[i])
            hist = drill_scores.setdefault(key_a, [])
            aw = attempt_weight(score_v, hist, global_scores)
            hist.append(score_v)
            del hist[:-8]
            global_scores.append(score_v)
            del global_scores[:-200]
            # THE ATTEMPT FLUSH, trail-form: actions teach at the
            # attempt's advantage; teacher/DAgger labels ride at
            # 1+min(aw,1.5); the agent's OWN commands (self legs) pay
            # purely by advantage -- own-outcome credit at the
            # decision layer, the loop the audits demanded closed.
            has_lab = any(r[3] is not None for r in attempt_trail[i])
            if (aw > 0.02 or has_lab) \
                    and len(attempt_trail[i]) >= SEQ_W:
                trail = make_trail(attempt_trail[i], aw,
                                   1.0 + min(aw, 1.5), min(aw, 2.5),
                                   SRC_SELF if was_self
                                   else SRC_TEACHER, t0=att_t0)
                succ_replay.append(trail)
                while trail_rows(succ_replay) > 20000:
                    succ_replay.pop(0)
        if ended:
            # the ending leg reports to the strategist: what was
            # reached, abandoned, banked, and how it ended
            with slots[i].lock:
                hist = list(slots[i].history)
            scenes_s = ",".join("-".join(map(str, k))
                                for k in leg_scenes[i])
            prefix = (f"Practice attempt {drill_att[i]} at position "
                      f"a{drill_anchor[i].anchor_id} " if drill
                      and drill_anchor[i] is not None else "Leg ")
            system2.enqueue_report(
                f"{prefix}({dur}s, areas {scenes_s}): reached "
                f"{', '.join(hist) if hist else 'nothing'}; gave up "
                f"on {', '.join(leg_giveup[i]) or 'nothing'}; banked "
                f"{leg_banks[i]} new positions; ended by {reason}.")
            if drill:
                write_event(events, {
                    "t": time.time(), "env": i, "event": "drill",
                    "kind": "attempt",
                    "anchor": (drill_anchor[i].anchor_id
                               if drill_anchor[i] is not None else -1),
                    "att": drill_att[i], "dur": dur,
                    "banks": leg_banks[i],
                    "best": round(leg_peak_axis[i], 1),
                    "score": round(score_v, 1),
                    "w": round(aw, 2),
                    "cells": leg_new_cells[i],
                    "end": reason})
        legs += 1
        a = None
        if drill:
            # THE RATCHET, then the rotation, then the retry. A banked
            # anchor that stands beyond the current start (by more than
            # a jump's worth of axis noise) becomes the new start NOW;
            # a start that stays dry for --drill-tries attempts rotates
            # to the least-milked pool anchor; otherwise the SAME
            # anchor is restored into the SAME conversation -- the
            # transcript accumulates what was tried and what it cost,
            # which is the fast learner this loop never had.
            drill_last[i] = (f"ended by {reason} after {dur}s; "
                             + ("it BANKED new ground"
                                if gained else "no new ground"))
            if ended and drill_anchor[i] is not None:
                # the route plan learns from every attempt, written
                # from WHAT WAS SEEN (start / farthest / end frames)
                # -- compression of terrain into transferable steps
                with slots[i].lock:
                    endf = (slots[i].frame.copy()
                            if slots[i].frame is not None else None)
                    smax = slots[i].step_max
                    slots[i].step_max = 0
                r_frames = [f for f in att_frames[i][:2] if f is not None]
                if endf is not None:
                    r_frames.append(endf)
                step_note = (f"; the player reported reaching step "
                             f"{smax} of the plan before it ended"
                             if smax > 0 else "")
                if r_frames:
                    with system2.routes_lock:
                        system2.route_queue.append((
                            drill_anchor[i].anchor_id, r_frames,
                            drill_last[i] + f"; progress score "
                            f"{score_v:.0f}, teach weight {aw:.2f}"
                            + step_note))
                        del system2.route_queue[:-8]
            prev = drill_anchor[i]
            promoted = None
            if (drill_best_new[i] is not None and prev is not None
                    and drill_best_new[i][0]
                    > drill_value(prev) + 40.0):
                by_id = {x.anchor_id: x for x in archive.anchors}
                promoted = by_id.get(drill_best_new[i][1])
            elif (drill_last_bank[i] is not None and prev is not None
                    and leg_new_cells[i] >= 25
                    and drill_last_bank[i][1]
                    >= drill_value(prev)):
                # NO DOWNHILL RATCHETS (night4, disease 8): the old
                # -150 tolerance compounded over 184 ratchets into a
                # six-hour walk AWAY from the objective. Lateral is
                # fine; below the start never promotes.
                # THE LATERAL RATCHET, GATED TWICE: a substantial push
                # into new ground advances the start even at constant
                # altitude -- the spiral path is progress the axis
                # cannot see. But undirected novelty DIFFUSES (the
                # ungated version walked a start downhill 1538 ->
                # 1106 in one smoke; the owner measured the same
                # disease settling agents outside the castle), so a
                # lateral tip must (a) not sit below the frontier
                # band and (b) pass a yes/no relevance bind against
                # the agent's own current objective. Revalidation
                # still rejects transit states on the next restore.
                by_id = {x.anchor_id: x for x in archive.anchors}
                cand = by_id.get(drill_last_bank[i][0])
                if cand is not None:
                    ok = drill_rel.get(cand.anchor_id)
                    if ok is None and cand.anchor_id \
                            not in drill_rel_pending:
                        # the bind runs OFF the main thread: an 8 s
                        # VLM call inside restart_leg froze all four
                        # envs at every ratchet decision (audit). The
                        # verdict lands for the NEXT attempt; the
                        # ratchet is not latency-critical.
                        drill_rel_pending.add(cand.anchor_id)

                        def _gate(aid=cand.anchor_id,
                                  ff=cand.frame_file, env_i=i):
                            verdict = True
                            try:
                                img = np.asarray(Image.open(
                                    archive.root / ff).convert("RGB"))
                                verdict = system2.relevant(img)
                            except Exception:
                                verdict = True
                            drill_rel[aid] = verdict
                            write_event(events, {
                                "t": time.time(), "env": env_i,
                                "event": "drill",
                                "kind": "lateral-gate",
                                "anchor": aid, "ok": bool(verdict)})
                        threading.Thread(target=_gate,
                                         daemon=True).start()
                    elif ok:
                        promoted = cand
            if ended:
                # only ground gained ABOVE the start resets rotation
                # pressure: lateral banks kept a10482 grinding for 19
                # attempts past the 8-try rotation (proof-run leak)
                drill_dry[i] = 0 if promoted is not None \
                    else drill_dry[i] + 1
            if promoted is not None:
                # the route memo climbs the ratchet with the agent: a
                # promoted start begins from its parent's knowledge
                with system2.routes_lock:
                    pn = system2.routes.get(str(prev.anchor_id))
                    if pn and str(promoted.anchor_id) \
                            not in system2.routes:
                        system2.routes[str(promoted.anchor_id)] = (
                            pn + " (this start lies farther along "
                            "that route)")
                drill_anchor[i] = promoted
                drill_att[i] = 0
                drill_dry[i] = 0
                ratchets += 1
                log(f"e{i} DRILL RATCHET -> a{promoted.anchor_id} "
                    f"axis={float(promoted.pos_eval[drill_axis]):.0f}")
                write_event(events, {
                    "t": time.time(), "env": i, "event": "drill",
                    "kind": "ratchet", "anchor": promoted.anchor_id,
                    "axis": round(float(
                        promoted.pos_eval[drill_axis]), 1)})
            elif prev is None or drill_dry[i] >= drill_tries:
                nxt = drill_adopt(
                    i, exclude=prev.anchor_id if prev else -1)
                if nxt is None and prev is None:
                    raise RuntimeError("drill pool is empty")
                if nxt is not None:
                    drill_anchor[i] = nxt
                    drill_att[i] = 0
                    drill_dry[i] = 0
                    write_event(events, {
                        "t": time.time(), "env": i, "event": "drill",
                        "kind": "adopt", "anchor": nxt.anchor_id,
                        "axis": round(float(
                            nxt.pos_eval[drill_axis]), 1)})
            a = drill_anchor[i]
            drill_att[i] += 1
            drill_attempts[a.anchor_id] = \
                drill_attempts.get(a.anchor_id, 0) + 1
            drill_best_new[i] = None
        if a is None and drive_mode and not drill \
                and rng.random() < 0.35:
            # THE ROUTE IS THE CURRICULUM (night4): the entitlement
            # bar measures the route from power-on, and the run that
            # never practiced it never improved on it. A third of
            # route-mode legs start where the eval starts.
            a = spawn_anchors[int(rng.integers(len(spawn_anchors)))]
        if a is None and arrive_scenes and rng.random() < 0.5:
            # AIMED STARTS: start where progress is happening -- the
            # scenes of recent verified arrivals, deepest lineage half.
            # Drawn from the LIVE archive so anchors banked seconds ago
            # (the first entry into a new scene most of all) are
            # eligible immediately (audit: the cached list hid them
            # for up to 5 minutes).
            want = arrive_scenes[int(rng.integers(len(arrive_scenes)))]
            cands = [x for x in archive.anchors
                     if tuple(x.scene_eval) == want
                     and len(x.pos_eval) == 3]
            if cands:
                cands.sort(key=lambda x: x.depth)
                deep = cands[len(cands) // 2:]
                a = deep[int(rng.integers(len(deep)))]
        if a is None and rng.random() < 0.15:
            # start where the eval starts (spawn coverage)
            a = spawn_anchors[int(rng.integers(len(spawn_anchors)))]
        if a is None and rng.random() < scarce:
            a = anchors[int(rng.choice(len(anchors), p=scarce_w))]
        elif a is None:
            a = anchors[int(rng.integers(len(anchors)))]
        pool.restore_slot(i, archive.payload(a))
        with system2.routes_lock:
            rn_all = system2.routes.get(str(a.anchor_id), "")
        seg_actions[i] = []
        leg_parent[i] = a.anchor_id
        leg_scenes[i] = {tuple(a.scene_eval)}
        leg_banks[i] = 0
        leg_peak_axis[i] = 0.0
        leg_bonus[i] = 0.0
        leg_arr[i] = 0
        leg_new_cells[i] = 0
        drill_last_bank[i] = None
        base_counter[i] = -1
        leg_counter_done[i] = False
        leg_boss_done[i] = False
        last_bank_t[i] = 0.0
        new_since_bank[i] = 0
        hazard_deadline[i] = 0.0
        hazard_seen[i] = set()
        leg_surv[i] = 0
        obs_ring[i].clear()
        hid[i] = 0.0
        phase[i] = "PLAY"
        settle[i] = True
        leg_t[i] = 0
        view_anchor[i] = None
        view_since[i] = 0.0
        stuck_last_note[i] = 0.0
        leg_map[i] = LegMap(stuck_tau)
        legnov_start[i] = time.time()
        legnov_last[i] = time.time()
        tgt_norep[i] = dict()
        leg_giveup[i] = set()
        last_obs_t[i] = 0.0
        leg_started[i] = time.time()
        leg_new_t[i] = time.time()
        self_leg[i] = (drive_mode and labels_n >= 5000
                       and rng.random() < self_frac)
        if self_leg[i]:
            self_legs_n += 1
        self_cmd_t[i] = -999
        eps_babble[i] = ((not drill) and not self_leg[i]
                         and rng.random() < 0.1)
        if eps_babble[i]:
            babbles[i].start_burst(15)
        with slots[i].lock:
            slots[i].epoch += 1   # stale VLM replies die at this line
            slots[i].self_mode = self_leg[i]
            slots[i].route_note = rn_all[:200]
            slots[i].cmd_label = None   # a dead leg's command must not
            # pair with the new leg's first frame as a distillation row
            slots[i].intent = None
            slots[i].want_bind = True
            slots[i].history = []
            slots[i].strip = []
            slots[i].pending_name = None
            slots[i].follow_box = None
            slots[i].follow_until = 0.0
            slots[i].target = None
            slots[i].go_dir = 0
            slots[i].go_at = 0.0
            slots[i].jump_left = 0
            slots[i].grab_left = 0
            slots[i].follow_dir = None
            slots[i].unstick_until = 0.0
            slots[i].unstick_dir = 0
            if not drill:
                slots[i].status_note = (
                    "NEW LEG: Mario was moved to a different saved "
                    "starting position; re-orient from the screenshot.")
            elif drill_att[i] <= 1:
                slots[i].status_note = (
                    "PRACTICE: Mario was placed at a FRONTIER position "
                    "-- among the furthest ever reached. Re-orient from "
                    "the screenshot and push into ground not yet "
                    "covered. Attempt 1.")
            else:
                # the retry digest: same start, same conversation, and
                # the machine reports what the last attempt tried and
                # what it earned. Failing the same way twice is now a
                # choice the driver can see itself making (L-35).
                slots[i].status_note = (
                    f"PRACTICE ATTEMPT {drill_att[i]}: restored to the "
                    f"SAME starting position as your last attempt. "
                    f"Last attempt {drill_last[i]}. Your commands were: "
                    f"{tally_s}. "
                    + ("That worked -- push further the same way, then "
                       "beyond." if "BANKED" in drill_last[i] else
                       "That approach gained nothing. Try something "
                       "DIFFERENT this time: another route, another "
                       "direction, more jumping, or a technique from "
                       "your plan."
                       + ("" if any("+J" in k for k in cmd_tally) else
                          " Note: you did not command JUMP: YES even "
                          "once last attempt.")))
            if drill:
                slots[i].explore = (drill_dry[i] > 0
                                    and drill_dry[i] % 4 == 3)
                if slots[i].explore:
                    side = "LEFT" if drill_att[i] % 2 else "RIGHT"
                    slots[i].status_note += (
                        " EXPLORATION ATTEMPT: deliberately try a "
                        f"route to the {side} of your usual approach "
                        "this time.")
                with system2.routes_lock:
                    rn = system2.routes.get(str(a.anchor_id))
                if rn:
                    slots[i].status_note += (
                        f" ROUTE PLAN for this position: {rn} -- "
                        "follow it and report STEP: <n> in your "
                        "replies.")

    log(f"fleet up: {n_envs} envs; System 2 armed")
    pool.start()
    system2.start()
    if verifier is not None:
        verifier.start()
    started = time.time()
    last_report = time.time()
    iter_n = 0
    try:
        while time.time() - started < minutes * 60:
            if stop_file.exists():
                log("stop file")
                break
            iter_n += 1
            iter_t = time.perf_counter()
            # -- act ----------------------------------------------------
            act_input = []
            act_cmd = []
            act_stamp = []
            act_index = []
            act_ctx = {}
            actions: list = [None] * n_envs
            for i in range(n_envs):
                if phase[i] == "RESET":
                    actions[i] = scripts[i].act(states[i])
                elif settle[i] or obs[i] is None:
                    actions[i] = NEUTRAL
                elif eps_babble[i]:
                    row = babbles[i].next()
                    actions[i] = action_from_indices(row)
                else:
                    with slots[i].lock:
                        s_int = slots[i].intent
                        f_box = slots[i].follow_box
                        f_until = slots[i].follow_until
                        g_dir = slots[i].go_dir
                        g_at = slots[i].go_at
                        j_left = slots[i].jump_left
                        b_left = slots[i].grab_left
                        f_dir = slots[i].follow_dir
                        u_until = slots[i].unstick_until
                        u_dir = slots[i].unstick_dir
                        lab = slots[i].cmd_label
                        slots[i].cmd_label = None
                        stamp_i = slots[i].stamp
                    now_c = time.time()
                    # THE WIRE: System 2's live directive is net INPUT.
                    if now_c < u_until:
                        c_stick = u_dir
                    elif f_dir is not None and now_c < f_until:
                        c_stick = f_dir
                    elif g_at > 0 and now_c - g_at <= 5.0:
                        c_stick = g_dir
                    else:
                        c_stick = 0
                    act_ctx[i] = (s_int, f_box, f_until, g_dir, g_at,
                                  j_left, b_left, f_dir, u_until, u_dir,
                                  c_stick)
                    pg = past_gray[i]
                    act_input.append(np.concatenate(
                        [obs[i], motion[i], NO_BOX,
                         pg[-1], pg[-2] if len(pg) > 1 else pg[-1],
                         pg[-3] if len(pg) > 2 else pg[-1]], axis=2))
                    act_cmd.append(cmd_vec(c_stick, j_left > 0, b_left > 0))
                    act_stamp.append(stamp_i)
                    act_index.append(i)
                    if lab is not None:
                        # the label lands ON THE ROW whose frame the
                        # teacher judged (stamp join; reply latency
                        # 1,690 ms measured). Written in place, so
                        # every later harvest of that row carries it.
                        lab_vals, lab_stamp = lab
                        best, bd = None, 0.35
                        for entry in obs_ring[i]:
                            d = abs(entry[0] - lab_stamp)
                            if d < bd:
                                best, bd = entry, d
                        if best is not None and best[1][3] is None:
                            best[1][3] = list(lab_vals)
                            best[1][4] = (SRC_DAGGER if self_leg[i]
                                          else SRC_TEACHER)
                            labels_n += 1
                        else:
                            drv_drops += 1
            acts_taken = {}
            if act_index:
                x = torch.from_numpy(np.stack(act_input)).permute(
                    0, 3, 1, 2).float().to(device)
                c = torch.from_numpy(np.stack(act_cmd)).float().to(device)
                idx_t = torch.as_tensor(act_index, device=device)
                with torch.no_grad():
                    logits, h2 = net(x, c, hid[idx_t], drive=True)
                    hid[idx_t] = h2
                for bi, i in enumerate(act_index):
                    row = {}
                    pend_self = None
                    hot = slots[i].explore
                    for name in logits:
                        if name.startswith("drv_"):
                            continue    # driver heads command, they
                            # do not act
                        lg = logits[name][bi]
                        if hot and name == "stick":
                            lg = lg / 1.4   # scheduled exploration:
                            # every 4th dry attempt runs hot on
                            # purpose (obedience removed accidental
                            # novelty; this puts it back as a tool)
                        row[name] = int(torch.distributions.Categorical(
                            logits=lg).sample())
                    row["Start"] = 0
                    row["C"] = 0
                    if drive_mode and self_leg[i] \
                            and leg_t[i] - self_cmd_t[i] >= 15:
                        # SELF-DRIVE: the agent commands itself from
                        # its own driver heads, through the same
                        # execution machinery as the teacher's
                        # commands (effective next decision, the same
                        # 100 ms lag the eval accepts). The teacher
                        # watches separately (DAgger) and its labels
                        # join by stamp like any other.
                        self_cmd_t[i] = leg_t[i]
                        s_go = int(torch.distributions.Categorical(
                            logits=logits["drv_go"][bi]).sample())
                        s_jump = int(torch.distributions.Categorical(
                            logits=logits["drv_jump"][bi]).sample())
                        s_grab = int(torch.distributions.Categorical(
                            logits=logits["drv_grab"][bi]).sample())
                        # the chosen command is a candidate label on
                        # the exact row it was chosen from -- written
                        # into that row at observe time, paid at leg
                        # end purely by the attempt's advantage
                        # (own-outcome credit at the decision layer)
                        pend_self = [s_go, s_jump, s_grab]
                        with slots[i].lock:
                            slots[i].go_dir = drv_stick(s_go)
                            slots[i].go_at = time.time()
                            if s_jump:
                                slots[i].jump_left = 5
                            if s_grab:
                                slots[i].grab_left = 3
                            slots[i].cmds.append(
                                ("stop" if s_go <= 0
                                 else GO_NAMES[s_go - 1])
                                + ("+J" if s_jump else "")
                                + ("+G" if s_grab else ""))
                            del slots[i].cmds[:-200]
                        self_cmds_n += 1
                    own = True
                    (s_int, f_box, f_until, g_dir, g_at, j_left, b_left,
                     f_dir, u_until, u_dir, c_stick) = act_ctx[i]
                    # COMPLIANCE, measured on the policy's own draw: does
                    # it choose the commanded sector (+-1) by itself? The
                    # scaffold anneals away as this rises -- the fusion
                    # is proven when the overrides can let go.
                    if c_stick > 0:
                        want = stick_sector(c_stick)
                        got = stick_sector(row["stick"])
                        hit = (got >= 0
                               and min((want - got) % 8,
                                       (got - want) % 8) <= 1)
                        comp_hits += int(hit)
                        comp_total += 1
                        comp_hits_w += int(hit)
                        comp_total_w += 1
                        comp_ema[i] = 0.98 * comp_ema[i] + 0.02 * float(hit)
                        # the bridge label: what the command asks for,
                        # on every commanded step, success or not.
                        # Jump labels follow the press-release pattern
                        # (odd counts press) or they would re-teach
                        # the held-A single jump.
                        comp_replay.append((act_input[bi], act_cmd[bi],
                                           c_stick,
                                           (j_left % 2) if j_left > 0
                                           else -1))
                        del comp_replay[:-20000]
                    now_a = time.time()
                    p_follow = max(0.15, 0.6 - 0.5 * comp_ema[i])
                    if drive_mode and now_a < u_until:
                        row["stick"] = u_dir
                        own = False
                    elif drive_mode:
                        if j_left > 0:
                            # press-release-press: odd counts press A,
                            # even counts force the release edge that
                            # makes the NEXT press a new jump
                            row["A"] = j_left % 2
                            own = False
                            with slots[i].lock:
                                slots[i].jump_left -= 1
                        if b_left > 0:
                            row["B"] = 1
                            own = False
                            with slots[i].lock:
                                slots[i].grab_left -= 1
                        if f_dir is not None and now_a < f_until:
                            row["stick"] = f_dir       # enter the portal
                            own = False
                        elif g_at > 0 and now_a - g_at <= 5.0 \
                                and rng.random() < p_follow:
                            row["stick"] = g_dir       # the teacher: an
                            own = False   # override is a dense (obs,
                            # command -> action) label for the wire
                        elif (g_at == 0 or now_a - g_at > 8.0) \
                                and rng.random() < 0.75:
                            row["stick"] = 0           # stand and look
                            own = False
                    elif s_int is None and f_box is not None \
                            and now_a < f_until:
                        # follow-through: drive INTO the arrived referent
                        row["stick"] = servo_stick(f_box)
                        own = False
                    elif (s_int is not None and s_int.steerable()
                            and rng.random() < 0.5):
                        row["stick"] = servo_stick(s_int.box)
                        own = False   # scaffolding acted, not the policy
                    elif (s_int is None or now_a - s_int.boxed_at
                            > 12.0) and rng.random() < 0.75:
                        # DELIBERATION AS BEHAVIOR: no live intent means
                        # stand and look while System 2 decides. Sprinting
                        # while "searching" outran every bind (measured:
                        # the world changes ~450 units per call).
                        row["stick"] = 0
                        own = False
                    actions[i] = action_from_indices(row)
                    acts_taken[i] = (act_input[bi], act_cmd[bi],
                                     [row[h] for h in HEAD_ORDER], own,
                                     act_stamp[bi], pend_self)
            for i in range(n_envs):
                # the replayable leg segment: every EXECUTED action after
                # the settle decision, in the archive's head order
                if phase[i] == "PLAY" and not settle[i] and obs[i] is not None:
                    fa = actions[i]
                    seg_actions[i].append([fa.stick_index, int(fa.a),
                                           int(fa.b), int(fa.z),
                                           int(fa.start), fa.c_index])
            controls = [ControllerState.from_factored_action(a.as_dict())
                        for a in actions]
            results = pool.step(controls)
            telem = tap.drain()

            # -- observe, reward, store --------------------------------
            for i, result in enumerate(results):
                # a crashed emulator comes back as a FRESH BOOT: the
                # reset script must run again and nothing from the
                # orphaned lineage may steer, train, or bank (audit
                # 2026-08-16; explore.py has carried this contract all
                # along, agent.py never did)
                if getattr(result, "restarted", False):
                    log(f"e{i}: process restarted - rebooting via "
                        "reset script")
                    phase[i] = "RESET"
                    scripts[i].reset()
                    seg_actions[i] = []
                    seq[i] = []
                    seq_t0[i] = True
                    hid[i] = 0.0
                    leg_parent[i] = -1
                    obs[i] = None
                    with slots[i].lock:
                        slots[i].frame = None
                        slots[i].target = None
                        slots[i].intent = None
                        slots[i].go_at = 0.0
                    continue
                has_frame = (result.loss_mask == 1.0
                             and result.pixels is not None)
                parsed = telem.get(i)
                if not has_frame or parsed is None:
                    continue
                states[i] = adapter.read(Ring2Sample.from_telem_v1(parsed))
                # THE BOSS IS THE STAR'S ANTECHAMBER: the wire carries
                # a held-boss flag that the ring drops; at the summit
                # the axis saturates and cells deplete, so grabbing
                # the boss is the one dense pre-star signal there.
                # Reward-side telemetry, same ring as the counter.
                if (not leg_boss_done[i]
                        and getattr(parsed, "mario_holds_boss", False)):
                    leg_boss_done[i] = True
                    leg_bonus[i] += 800.0
                    log(f"*** BOSS GRABBED (env {i}) ***")
                    write_event(events, {"t": time.time(), "env": i,
                                         "event": "boss-grab"})
                    system2.enqueue_report(
                        "THE BOSS WAS GRABBED -- a major success; "
                        "throw the boss to win the fight.")
                if phase[i] == "RESET":
                    if scripts[i].done and not scripts[i].failed:
                        restart_leg(i)
                    elif scripts[i].failed:
                        reset_fails[i] += 1
                        if reset_fails[i] % 10 == 1:
                            log(f"e{i}: reset script FAILED "
                                f"(attempt {reset_fails[i]}) - retrying")
                        scripts[i].reset()
                    continue
                if settle[i]:
                    settle[i] = False
                    obs[i] = obs_small(result.pixels)
                    motion[i] = NO_MOTION.copy()
                    g0 = gray96(obs[i])
                    past_gray[i].clear()
                    past_gray[i].extend([g0, g0.copy(), g0.copy()])
                    if drill:
                        att_frames[i] = [result.pixels.copy()]
                        att_best_at[i] = 0.0
                    with slots[i].lock:
                        slots[i].frame = result.pixels
                        slots[i].stamp = time.time()
                    continue
                new_obs = obs_small(result.pixels)
                motion[i] = (motion_ch(new_obs, obs[i])
                             if obs[i] is not None else NO_MOTION.copy())
                obs[i] = new_obs
                if leg_t[i] % PAST_STRIDE == 0 or not past_gray[i]:
                    past_gray[i].append(gray96(new_obs))
                with slots[i].lock:
                    slots[i].moved_acc += float(np.abs(
                        motion[i].astype(np.int16) - 128).mean()) / 128.0
                    slots[i].moved_n += 1
                if i in acts_taken:
                    # THE CAUSAL ROW GOES IN BEFORE ITS CONSEQUENCES
                    # ARE JUDGED: this frame is the RESULT of the
                    # action chosen last decision, so that action must
                    # be in seq before any harvest below reads it. The
                    # old order appended after event processing -- the
                    # action that entered the door, grabbed the star,
                    # banked the cell, or caused the death was missing
                    # from the exact replay rows built to teach it,
                    # and leaked into the NEXT segment as its first
                    # row instead (owner's audit, 2026-08-17: the
                    # rarest labels were the corrupt ones).
                    (o5c, cmd_row, act_row, own_c, stmp,
                     slab) = acts_taken[i]
                    # scaffold stand-and-look rows stay in the trail
                    # -- a recurrent student must see time unbroken
                    # (the old skip put invisible gaps in every
                    # sequence the GRU trained on) -- but at amask 0:
                    # the deliberation pause is the scaffold's job,
                    # not a skill to imitate
                    is_stand = ((not own_c) and act_row[0] == 0
                                and cmd_row[0] >= 0.5)
                    row_l = [o5c, cmd_row, act_row,
                             (list(slab) if slab else None),
                             (SRC_SELF if slab else -1),
                             0 if is_stand else 1]
                    if slab:
                        labels_n += 1
                    seq[i].append(row_l)
                    obs_ring[i].append((stmp, row_l))
                    if len(seq[i]) > seq_cap:
                        seq_t0[i] = False   # row 0 is no longer the
                        # leg's first decision: h=0 is a lie here
                        del seq[i][:-seq_cap]
                st = states[i]
                # transits fade the screen: doors fade DARK, painting
                # warps fade WHITE. Both are arrival evidence and
                # neither is a place -- the white fade minted eight
                # corrupt y=1000 anchors ranked top of the frontier
                # (found 2026-08-16; the dark gate existed, the white
                # one did not).
                px_mean = float(result.pixels.mean())
                blackout = px_mean < 12.0 or px_mean > 235.0
                if blackout:
                    with slots[i].lock:
                        slots[i].blackout_at = time.time()
                if st.valid and st.counters and base_counter[i] < 0:
                    # BASELINE PER LEG: a restored savestate carries its
                    # own counter value; only counters EARNED above the
                    # leg's start may fire (audit: a banked star anchor
                    # would false-trigger every restore in later runs)
                    base_counter[i] = int(st.counters[0])
                if (st.valid and st.counters
                        and int(st.counters[0]) > max(base_counter[i], 0)
                        and not leg_counter_done[i]):
                    # PER-LEG gate: the old global-peak gate paid the
                    # star ONCE per process lifetime -- a second env
                    # earning it, or any re-earn from a pre-star
                    # anchor, was silent (audit). Every earn pays now;
                    # peak_counter stays as the global instrument.
                    leg_counter_done[i] = True
                    peak_counter = max(peak_counter, int(st.counters[0]))
                    log(f"*** PROGRESS COUNTER UP: {int(st.counters[0])} "
                        f"(env {i}, scene {list(st.scene)}) ***")
                    # the crown jewel banks UNCONDITIONALLY and saves
                    # now: a star state must survive anything
                    if leg_parent[i] >= 0:
                        payload = pool.capture_slot(i)
                        vec_c = frame_vec(result.pixels, cell_params)
                        mc = archive.match(vec_c[None, :])[0]
                        a_star = archive.add_anchor(
                            mc["cell"], parent=leg_parent[i],
                            actions=list(seg_actions[i]), payload=payload,
                            frame_jpg=jpg_bytes(result.pixels),
                            pos_eval=st.position, scene_eval=st.scene)
                        banked += 1
                        # save on a worker: a synchronous save_meta was
                        # measured at 13.8s of frozen fleet (audit)
                        threading.Thread(target=archive.save_meta,
                                         daemon=True).start()
                        log(f"*** BANKED counter-up state as anchor "
                            f"a{a_star.anchor_id} ***")
                    # THE GAME'S OWN REWARD IS THE LOUDEST TEACHER:
                    # heavy immediate harvest at max weight, a huge
                    # attempt-score bonus, and the trail STAYS for the
                    # attempt-end weighting too
                    if len(seq[i]) >= SEQ_W:
                        succ_replay.append(make_trail(
                            seq[i][-120:], 4.0, 1.0, 1.0,
                            SRC_SELF if self_leg[i] else SRC_TEACHER,
                            t0=(seq_t0[i] and len(seq[i]) <= 120)))
                        while trail_rows(succ_replay) > 20000:
                            succ_replay.pop(0)
                    # THE STAR IS FOREVER: counter trails also enter a
                    # PERMANENT replay (the audit measured them evicted
                    # from the 20k ring within ~25 minutes -- the most
                    # important data the system will ever collect must
                    # not age out)
                    if len(seq[i]) >= SEQ_W:
                        star_replay.append(make_trail(
                            seq[i][-120:], 4.0, 1.0, 1.0,
                            SRC_SELF if self_leg[i] else SRC_TEACHER,
                            t0=(seq_t0[i] and len(seq[i]) <= 120)))
                        while trail_rows(star_replay) > 3000:
                            star_replay.pop(0)
                    leg_bonus[i] += 2000.0
                    remember("star", "SUCCESS: the progress counter "
                             "increased here",
                             frame_vec(result.pixels, cell_params),
                             st.scene)
                    system2.enqueue_report(
                        "THE PROGRESS COUNTER INCREASED - a major "
                        "success; the current objective was achieved.")
                    write_event(events, {"t": time.time(), "env": i,
                                         "event": "counter",
                                         "value": peak_counter})
                if st.valid and st.in_world and not blackout:
                    # scene entries are processed on the first CLEAN
                    # frame after the transit: banking a faded frame
                    # stores warp telemetry as the anchor's position
                    key = tuple(st.scene)
                    if key not in leg_scenes[i]:
                        leg_scenes[i].add(key)
                        with slots[i].lock:
                            slots[i].scene_changed_at = time.time()
                            slots[i].status_note = (
                                "SCENE CHANGED: Mario has entered a "
                                "different area.")
                        # a scene entry is a SUCCESS -- and it
                        # scores the ATTEMPT in every mode (owner's
                        # audit: a self-driven transit through the
                        # correct known door scored ZERO while
                        # wandering into new pixels scored highly;
                        # semantic progress must outrank novelty --
                        # 800 > the maximum farmable score, L-49)
                        leg_bonus[i] += 800.0
                        if not drill and len(seq[i]) >= SEQ_W:
                            # harvest a COPY; the leg's sequence runs
                            # on unbroken (the old clear snapped every
                            # trail at the very moments -- transits --
                            # the memory exists to carry across, while
                            # act-time hidden state kept flowing)
                            succ_replay.append(make_trail(
                                seq[i][-60:], 1.0, 1.0, 1.0,
                                SRC_SELF if self_leg[i]
                                else SRC_TEACHER,
                                t0=(seq_t0[i] and len(seq[i]) <= 60)))
                            while trail_rows(succ_replay) > 20000:
                                succ_replay.pop(0)
                        # BANK a scarce scene entry: savestate + the
                        # replayable segment from the leg's start anchor.
                        # One painting entry becomes a permanent start.
                        if scene_counts.get(key, 0) < 25 \
                                and leg_parent[i] >= 0:
                            payload = pool.capture_slot(i)
                            vec = frame_vec(result.pixels, cell_params)
                            m = archive.match(vec[None, :])[0]
                            a_new = archive.add_anchor(
                                m["cell"], parent=leg_parent[i],
                                actions=list(seg_actions[i]),
                                payload=payload,
                                frame_jpg=jpg_bytes(result.pixels),
                                pos_eval=st.position, scene_eval=st.scene)
                            scene_counts[key] = scene_counts.get(key, 0) + 1
                            banked += 1
                            log(f"*** BANKED scene {list(key)} as anchor "
                                f"a{a_new.anchor_id} (env {i}, depth "
                                f"{a_new.depth}) ***")
                now_t = time.time()
                with slots[i].lock:
                    slots[i].frame = result.pixels
                    slots[i].stamp = now_t
                    intent = slots[i].intent
                    if leg_t[i] % 25 == 0:
                        small = Image.fromarray(result.pixels).resize(
                            (128, 96), Image.BILINEAR)
                        slots[i].strip.append(np.asarray(small))
                        del slots[i].strip[:-3]
                leg_t[i] += 1
                # DRILL START REVALIDATION: a banked position is only
                # worth practicing from if the world SETTLES there. A
                # state banked at a flight apex or mid-slide restores
                # into the fall it came from (first smoke, 90 seconds
                # in: a mid-air y=1190 anchor out-ranked every standing
                # frontier state and the ratchet adopted it). 2.5s
                # after restore, the axis must still be within 150 of
                # the recorded value or the anchor is a transit state:
                # blacklist it forever and rotate. Landing HIGH passes
                # -- a launch that ends on high ground is real progress.
                if (drill and leg_t[i] == 25
                        and drill_anchor[i] is not None
                        and st.valid and st.in_world):
                    cur_a = drill_anchor[i]
                    rec = drill_value(cur_a)
                    now_v = float(st.position[drill_axis])
                    drill_stand = max(drill_stand, now_v)
                    if now_v < rec - 150.0:
                        # the recorded value was a transit apex. If the
                        # world still settles at or above the best
                        # standing ground ever observed, this start is
                        # a KEEPER at its honest value (smoke 2 threw
                        # away settles of 828-852 -- above the all-time
                        # frontier -- for the sin of a lying record);
                        # only a start that dumps BELOW the frontier
                        # is dead.
                        if now_v >= drill_stand - 50.0:
                            drill_val[cur_a.anchor_id] = now_v
                            write_event(events, {
                                "t": now_t, "env": i, "event": "drill",
                                "kind": "reval",
                                "anchor": cur_a.anchor_id,
                                "axis_rec": round(rec, 1),
                                "axis_now": round(now_v, 1)})
                        else:
                            drill_val[cur_a.anchor_id] = now_v
                            drill_bad.add(cur_a.anchor_id)
                            drill_anchor[i] = None
                            log(f"e{i} DRILL REJECT a{cur_a.anchor_id}"
                                f": recorded {rec:.0f}, settled "
                                f"{now_v:.0f}")
                            write_event(events, {
                                "t": now_t, "env": i, "event": "drill",
                                "kind": "reject",
                                "anchor": cur_a.anchor_id,
                                "axis_rec": round(rec, 1),
                                "axis_now": round(now_v, 1)})
                            restart_leg(i, "start rejected "
                                        "(transit state)")
                            continue
                    else:
                        drill_val.setdefault(cur_a.anchor_id, now_v)
                if drill and st.valid and st.in_world:
                    v_now = float(st.position[drill_axis])
                    if v_now > leg_peak_axis[i]:
                        leg_peak_axis[i] = v_now
                        if v_now > att_best_at[i] + 60.0:
                            # the FARTHEST-PROGRESS view for the memo
                            att_frames[i] = (att_frames[i][:1]
                                             + [result.pixels.copy()])
                            att_best_at[i] = v_now
                # -- spatial memory (pixels only) -----------------------
                vec = frame_vec(result.pixels, cell_params)
                if view_anchor[i] is None or \
                        float(np.linalg.norm(vec - view_anchor[i])) \
                        > stuck_tau:
                    view_anchor[i] = vec
                    view_since[i] = now_t
                    stuck_last_note[i] = 0.0
                stuck_s = now_t - view_since[i]
                with slots[i].lock:
                    slots[i].view_age = stuck_s
                if stuck_s >= 6.0 and now_t - stuck_last_note[i] >= 6.0:
                    stuck_last_note[i] = now_t
                    stuck_events += 1
                    with slots[i].lock:
                        if not slots[i].status_note:
                            slots[i].status_note = (
                                "STUCK: the view has not changed for "
                                f"{int(stuck_s)} seconds - Mario is "
                                "blocked by a wall or obstacle, or "
                                "standing idle. This approach is not "
                                "working: GO: back away first, then turn "
                                "and pick a target you can actually see.")
                    write_event(events, {"t": now_t, "env": i,
                                         "event": "stuck",
                                         "s": round(stuck_s, 1)})
                if stuck_s >= 9.0:
                    # an ignored note buys a REFLEX: the driver kept
                    # pushing at an unchanged view (walls and uniform
                    # slopes survive both the veto -- they ARE visible
                    # -- and polite advice), so the machine backs Mario
                    # off and turns him, the same family of repair as
                    # the explorer's streak-triggered bursts. Scripted
                    # steps are not policy choices (own=False).
                    with slots[i].lock:
                        if slots[i].unstick_until < now_t:
                            slots[i].unstick_until = now_t + 1.8
                            slots[i].unstick_dir = int(
                                rng.choice([18, 24]))  # back-left/right
                    view_anchor[i] = None
                    view_since[i] = now_t
                    stuck_last_note[i] = 0.0
                    write_event(events, {"t": now_t, "env": i,
                                         "event": "unstick"})
                (is_lnew, seen_at, place_mark,
                 place_i) = leg_map[i].observe(vec, now_t)
                if is_lnew:
                    leg_new_t[i] = now_t   # leg-local novelty clock
                    if now_t - legnov_last[i] > 2.5:
                        legnov_start[i] = now_t   # stretch broken:
                        # a new sustained-motion window begins
                    legnov_last[i] = now_t
                if len(mem_vec_texts) and now_t - mem_note_t[i] > 30.0:
                    d_mem = np.linalg.norm(mem_vecs - vec[None, :],
                                           axis=1)
                    j_mem = int(np.argmin(d_mem))
                    if float(d_mem[j_mem]) <= stuck_tau:
                        mem_note_t[i] = now_t
                        mem_recalls += 1
                        with slots[i].lock:
                            if not slots[i].status_note:
                                slots[i].status_note = (
                                    f"MEMORY (earlier run): "
                                    f"{mem_vec_texts[j_mem]} near this "
                                    "spot. Use it.")
                # SURVIVAL-PAST-HAZARD, the missing POSITIVE channel
                # (L-40 always owed System 1 positive pressure; night1
                # measured 4,806 negative updates and a death rate flat
                # at ~45/h for 8 hours -- the stack only punished what
                # killed and never paid evasion that WORKED). Standing
                # where a death was remembered arms a 6 s clock; being
                # alive AND moving when it fires harvests the trail as
                # a success. Loitering fails the moving test, and one
                # zone pays once per leg -- the laziest behavior this
                # can pay for is walking through a dangerous place,
                # which is the skill the summit demands.
                if death_vecs.shape[0] and leg_surv[i] < 4:
                    dd = np.linalg.norm(death_vecs - vec[None, :], axis=1)
                    jz = int(np.argmin(dd))
                    if (float(dd[jz]) <= stuck_tau
                            and jz not in hazard_seen[i]
                            and hazard_deadline[i] <= 0.0):
                        hazard_seen[i].add(jz)
                        hazard_deadline[i] = now_t + 6.0
                if (hazard_deadline[i] > 0.0
                        and now_t >= hazard_deadline[i]):
                    hazard_deadline[i] = 0.0
                    if states[i].alive and stuck_s < 3.0 and seq[i]:
                        leg_surv[i] += 1
                        surv_harvests += 1
                        if len(seq[i]) >= SEQ_W:
                            succ_replay.append(make_trail(
                                seq[i][-60:], 1.5, 1.0, 1.0,
                                SRC_SELF if self_leg[i]
                                else SRC_TEACHER,
                                t0=(seq_t0[i] and len(seq[i]) <= 60)))
                            while trail_rows(succ_replay) > 20000:
                                succ_replay.pop(0)
                        write_event(events, {"t": now_t, "env": i,
                                             "event": "survived-hazard"})
                if seen_at is not None and now_t - seen_at > 25.0 \
                        and stuck_s < 6.0:
                    revisit_events += 1
                    with slots[i].lock:
                        if not slots[i].status_note:
                            slots[i].status_note = (
                                "MAP: this view matches a place Mario "
                                "already visited this leg"
                                + (f" (near '{place_mark}', already "
                                   "reached)" if place_mark else "")
                                + " - he has circled back. Choose a "
                                "different direction or target.")
                    write_event(events, {"t": now_t, "env": i,
                                         "event": "revisit",
                                         "gap": round(now_t - seen_at, 1)})
                # archive matching runs ONLY on valid, in-world, live,
                # non-blackout frames (menus and transitions minted
                # cells and could bank corrupt savestates - audit
                # 2026-08-16, same contract explore.py always had),
                # and stops before the cell store's hard capacity
                st_ok = bool(st.valid and st.in_world and st.alive
                             and not getattr(st, "frozen", False)
                             and not blackout)
                m_nov = None
                if st_ok and leg_parent[i] >= 0 \
                        and archive.n_cells < archive.capacity - 2000:
                    m_nov = archive.match(vec[None, :])[0]
                # the give-up rule: pursue-time accrues on frames the
                # ARCHIVE already knows (tolerant cells), not on exact
                # key recurrence -- the exact test undercounted the
                # very circling it was built to catch (audit; the same
                # L-2 lesson as memory recall)
                dt_obs = (min(0.5, now_t - last_obs_t[i])
                          if last_obs_t[i] else 0.0)
                last_obs_t[i] = now_t
                with slots[i].lock:
                    cur_tgt = slots[i].target
                if cur_tgt:
                    if cur_tgt in leg_giveup[i]:
                        with slots[i].lock:
                            if slots[i].target == cur_tgt:
                                # keep go_dir/go_at: the walk stays, the
                                # name dies (L-32)
                                slots[i].target = None
                                slots[i].intent = None
                                slots[i].status_note = (
                                    f"'{cur_tgt}' was abandoned "
                                    "this leg and stays abandoned. "
                                    "Pick a DIFFERENT target.")
                    elif ((not drill and m_nov is not None
                           and not m_nov["new"])
                          or (drill and now_t - leg_new_t[i] > 8.0)):
                        # drill: "going nowhere" is judged against THIS
                        # LEG's own views, not the archive's -- a climb
                        # over covered ground keeps finding leg-new
                        # views and never accrues; circling does
                        s_no = tgt_norep[i].get(cur_tgt, 0.0) + dt_obs
                        tgt_norep[i][cur_tgt] = s_no
                        if s_no >= 20.0:
                            leg_giveup[i].add(cur_tgt)
                            giveups += 1
                            remember("giveup",
                                     f"pursuing '{cur_tgt}' went "
                                     "nowhere", vec, st.scene)
                            with slots[i].lock:
                                slots[i].target = None
                                slots[i].intent = None
                                slots[i].status_note = (
                                    f"GIVE UP: '{cur_tgt}' was pursued "
                                    f"for {int(s_no)}s over ground "
                                    "already covered, with no arrival. "
                                    "It is not working from here this "
                                    "leg. Turn around, leave this spot, "
                                    "and pick a DIFFERENT kind of "
                                    "target.")
                            write_event(events, {
                                "t": now_t, "env": i, "event": "giveup",
                                "name": cur_tgt, "s": round(s_no, 1)})
                # WITHIN-SCENE BANKING on pixel novelty: the explorer's
                # own minting rule (new cell, far from every anchor
                # cell), run live on the agent's walk. A driver climb
                # into genuinely new views becomes a savestate anchor
                # with the replayable segment, so the slide zones stop
                # erasing progress at leg end.
                if m_nov is not None:
                    if m_nov["new"]:
                        new_since_bank[i] += 1
                        leg_new_cells[i] += 1
                    # streak 40 / 10s spacing / 4 per leg: at 15/3s/8
                    # ordinary walking in thinly-covered rooms banked
                    # 42 anchors in 4.5 min (fuse2) -- the agent's own
                    # cell-minting counts toward its streak, so the
                    # bar must sit well above walking-pace novelty.
                    # THE DRILL LOWERS THE BAR (12/8s): at the frontier
                    # every view is already covered for hundreds of
                    # units around, so any global minting streak IS the
                    # wall being climbed -- the one signal that cannot
                    # fire on covered ground (0 of 68 climb frames
                    # bankable under the 40-bar, measured)
                    # first drill smoke: sliding and flying mint views
                    # FASTER than walking, so the low bar flooded 7
                    # banks in 2 minutes -- spacing and a tighter leg
                    # cap damp the flood; the revalidator above owns
                    # correctness
                    streak_bar = 12 if drill else 40
                    # THE PIXEL-LEGAL FOOTHOLD (night4): a leg that
                    # has minted leg-new places continuously for 12 s
                    # is genuinely traversing space -- bankable even
                    # where the archive knows every view (no
                    # checkpoint could form above 1489 all night; the
                    # summit died to the clock, never the wall)
                    sustained = (legnov_last[i] - legnov_start[i]
                                 >= 12.0
                                 and now_t - legnov_last[i] <= 2.5
                                 and now_t - leg_started[i] > 20.0)
                    if (m_nov["anchor"]
                            or new_since_bank[i] >= streak_bar
                            or sustained) \
                            and leg_banks[i] < (3 if drill else 4) \
                            and now_t - last_bank_t[i] > 10.0 \
                            and len(archive.anchors) \
                            < archive.max_anchors:
                        payload = pool.capture_slot(i)
                        a_new = archive.add_anchor(
                            m_nov["cell"], parent=leg_parent[i],
                            actions=list(seg_actions[i]),
                            payload=payload,
                            frame_jpg=jpg_bytes(result.pixels),
                            pos_eval=st.position, scene_eval=st.scene)
                        banked += 1
                        leg_banks[i] += 1
                        last_bank_t[i] = now_t
                        new_since_bank[i] = 0
                        legnov_start[i] = now_t   # the next foothold
                        # needs its own fresh 12 s of real motion
                        # a banked climb is a SUCCESS: in drill mode it
                        # scores the ATTEMPT (120/bank) and the whole
                        # trail is weighted at attempt end; legacy mode
                        # keeps the immediate harvest
                        if not drill and len(seq[i]) >= SEQ_W:
                            succ_replay.append(make_trail(
                                seq[i][-60:], 1.0, 1.0, 1.0,
                                SRC_SELF if self_leg[i]
                                else SRC_TEACHER,
                                t0=(seq_t0[i] and len(seq[i]) <= 60)))
                            while trail_rows(succ_replay) > 20000:
                                succ_replay.pop(0)
                        log(f"*** BANKED novel view as anchor "
                            f"a{a_new.anchor_id} (env {i}, scene "
                            f"{list(st.scene)}) ***")
                        if drill and st.valid:
                            val = float(st.position[drill_axis])
                            if (drill_best_new[i] is None
                                    or val > drill_best_new[i][0]):
                                drill_best_new[i] = (val,
                                                     a_new.anchor_id)
                            drill_last_bank[i] = (a_new.anchor_id, val)
                            if drill_peak is None or val > drill_peak:
                                drill_peak = val
                                log(f"*** DRILL PEAK {val:.1f} "
                                    f"(a{a_new.anchor_id}, env {i}) ***")
                                write_event(events, {
                                    "t": now_t, "env": i,
                                    "event": "drill", "kind": "peak",
                                    "axis": round(val, 1),
                                    "anchor": a_new.anchor_id})
                # (the phi shaping reward and its window are gone: a
                # number computed and consumed by nothing was not a
                # reward channel, it was a costume. Outcomes -- banks,
                # arrivals, deaths, survival, attempt scores -- are
                # the learning signals, and each one is wired to a
                # loss.)
                done = False
                is_fresh = intent is not None and intent.fresh()
                fresh_hits[1] += 1
                fresh_env[i][1] += 1
                if is_fresh:
                    fresh_hits[0] += 1
                    fresh_env[i][0] += 1
                with slots[i].lock:
                    credit = slots[i].arrival_credit
                    slots[i].arrival_credit = None
                if credit:
                    arrivals += 1
                    leg_arr[i] += 1   # arrivals score the ATTEMPT in
                    # every drive mode now, not only in the drill --
                    # outcome-weighted command learning needs full-
                    # route legs scored too (owner's audit)
                    remember("arrival", f"reached {credit}",
                             vec, st.scene)
                    arrive_scenes.append(tuple(st.scene))
                    del arrive_scenes[:-6]
                    leg_map[i].mark(place_i, credit)  # the self-made
                    # map: the agent's own name for a place it
                    # verifiably reached, recalled tolerantly
                    if not drill and len(seq[i]) >= SEQ_W:
                        succ_replay.append(make_trail(
                            seq[i][-60:], 1.0, 1.0, 1.0,
                            SRC_SELF if self_leg[i]
                            else SRC_TEACHER,
                            t0=(seq_t0[i] and len(seq[i]) <= 60)))
                        while trail_rows(succ_replay) > 20000:
                            succ_replay.pop(0)
                if not states[i].alive:
                    deaths += 1
                    done = True
                    hazard_deadline[i] = 0.0   # a pending survival
                    # clock must not pay over a corpse
                    with slots[i].lock:
                        d_tgt = slots[i].target
                    remember("death",
                             "Mario DIED here"
                             + (f" heading to '{d_tgt}'" if d_tgt else ""),
                             vec, st.scene)
                    if len(seq[i]) >= SEQ_W:
                        # 128 pre-death rows: night4's deaths cluster
                        # on the slides (median altitude 1190), where
                        # the fatal commitment happens many seconds
                        # before the kill -- a 6.4 s window trained
                        # 6,042 updates with zero measured death
                        # decline because the cause was outside it
                        neg_replay.append(make_trail(
                            seq[i][-128:], 1.0, 0.0, 0.0,
                            SRC_SELF if self_leg[i] else SRC_TEACHER,
                            t0=(seq_t0[i] and len(seq[i]) <= 128)))
                        while trail_rows(neg_replay) > 4000:
                            neg_replay.pop(0)
                elif leg_t[i] >= leg_len and (
                        now_t - leg_new_t[i] > 6.0
                        or leg_t[i] >= 2 * leg_len):
                    # THE CLOCK MUST NOT KILL A WORKING CLIMB
                    # (night4: the run's best attempts -- 1958, near
                    # the boss -- ended by time limit with ZERO
                    # summit deaths). A leg still finding leg-new
                    # places keeps its clock, to a hard 2x.
                    done = True
                if film and phase[i] == "PLAY" \
                        and leg_t[i] % film_stride == 0:
                    image = Image.fromarray(result.pixels).convert("RGB")
                    draw = ImageDraw.Draw(image)
                    if drive_mode:
                        with slots[i].lock:
                            f_tgt = slots[i].target
                            f_gat = slots[i].go_at
                            f_int = slots[i].intent
                        if f_int is not None and f_int.fresh(3.5):
                            w, h = image.size
                            b = f_int.box
                            draw.rectangle([b[0]*w, b[1]*h, b[2]*w, b[3]*h],
                                           outline="#33ff66", width=2)
                        if self_leg[i]:
                            draw.text((6, 6), "SELF-DRIVING",
                                      fill="#ff66ff")
                        elif f_tgt:
                            draw.text((6, 6), f"target: {f_tgt[:36]}",
                                      fill="#ffff33")
                        elif f_gat > 0:
                            draw.text((6, 6), "driving", fill="#ffff33")
                        else:
                            draw.text((6, 6), "choosing...", fill="#aaaaaa")
                    elif intent is not None:
                        if intent.fresh():
                            w, h = image.size
                            b = intent.box
                            draw.rectangle([b[0]*w, b[1]*h, b[2]*w, b[3]*h],
                                           outline="#ff3333", width=3)
                        draw.text((6, 6), f"intent: {intent.name[:36]}",
                                  fill="#ffff33")
                    else:
                        draw.text((6, 6), "searching...", fill="#aaaaaa")
                    if stuck_s >= 6.0:
                        draw.text((6, 34), f"STUCK {int(stuck_s)}s",
                                  fill="#ff3333")
                    with slots[i].lock:
                        ctext = (slots[i].coach_text
                                 if now_t < slots[i].coach_until else "")
                    if ctext:
                        draw.text((6, 20), f"coach: {ctext[:44]}",
                                  fill="#66ccff")
                    if now_t - leg_started[i] < 3.0:
                        draw.text((100, 104), "NEW LEG (restored start)",
                                  fill="#ff9933")
                    film_n[i] += 1
                    image.save(film_dir / f"e{i}-f{film_n[i]:06d}.jpg",
                               quality=90)
                if done:
                    was_death = not states[i].alive
                    restart_leg(i, "death" if was_death
                                else "time limit")
                    if was_death:
                        with slots[i].lock:
                            slots[i].status_note = (
                                "Mario DIED and restarted from a saved "
                                "position; re-orient from the screenshot.")

            # -- THE TRAINING ENGINE: replayed, sustained ---------------
            # Supervised labels are reusable. Steps run every loop
            # iteration against the buffers instead of once per fresh
            # batch: ~30 steps/s of pressure where the old design
            # managed ~4/min. The bridge (compliance) trains hardest;
            # success-imitation and death-unlikelihood keep their
            # cadence and their guards. No KL to the babble donor
            # anywhere -- the floors are the brake.
            def _stack(rows):
                # uint8 crosses the bus, float32 is minted on the GPU
                x = torch.from_numpy(np.stack(
                    [f[0] for f in rows])).to(device) \
                    .permute(0, 3, 1, 2).float()
                c = torch.from_numpy(np.stack(
                    [f[1] for f in rows])).float().to(device)
                return x, c

            # COMPLIANCE ANNEALS BY ITS OWN MEASURE: obedience is a
            # solved skill at 0.965, yet it kept training at full
            # cadence -- ~8:1 gradient pressure over the only channels
            # that can grow competence, sculpting the shared trunk to
            # serve a lookup table (and it was the main training load
            # behind the 5-7 Hz wall). At >= 0.90 measured compliance
            # the cadence drops to a maintenance dose; it snaps back
            # by itself if obedience ever decays.
            comp_hot = float(np.mean(comp_ema)) < 0.90
            if len(comp_replay) >= 1024 \
                    and iter_n % (2 if comp_hot else 8) == 0:
                # every OTHER iteration while hot: full-rate training
                # dragged the loop to ~5 Hz wall (terrain-smoke1);
                # ~15 steps/s is still two orders above starvation
                for _ in range(2):
                    idx = rng.integers(len(comp_replay), size=256)
                    rows = [comp_replay[k] for k in idx]
                    x, cmds = _stack(rows)
                    sticks = torch.from_numpy(np.array(
                        [f[2] for f in rows], dtype=np.int64)).to(device)
                    jumps = torch.from_numpy(np.array(
                        [f[3] for f in rows], dtype=np.int64)).to(device)
                    # REACTIVE forward: obedience is a stateless skill
                    # and must not sculpt the memory (audit 2026-08-18)
                    logits, _ = net(x, cmds, reactive=True)
                    # label smoothing: springs, not walls -- every
                    # other CE has it; the unsmoothed comp CE spent
                    # night4 pinned against its own 0.15 entropy
                    # brake in a standoff
                    loss = F.cross_entropy(logits["stick"], sticks,
                                           label_smoothing=0.05)
                    jm = jumps >= 0
                    if bool(jm.any()):
                        loss = loss + 0.5 * F.cross_entropy(
                            logits["A"][jm], jumps[jm],
                            label_smoothing=0.05)
                    dist = torch.distributions.Categorical(
                        logits=logits["stick"])
                    c_ent = float(dist.entropy().mean().item())
                    comp_ent_window.append(c_ent)
                    del comp_ent_window[:-50]
                    if np.mean(comp_ent_window) < 0.15:
                        break     # command-conditioned sharpening is
                        # the goal, but not past this floor
                    optim.zero_grad()
                    loss.backward()
                    _gauge(gauges, "comp_gnorm", float(
                        nn.utils.clip_grad_norm_(net.parameters(), 5.0)))
                    optim.step()
                    comp_updates += 1

            # THE SEQUENCE ENGINE: one unified recurrent loss over
            # BPTT windows -- advantage-weighted action imitation +
            # driver-head CE at labeled steps (teacher/DAgger at
            # w_cmd, the agent's OWN commands at pure-advantage
            # w_self), per-head entropy springs throughout
            # (train_step_sequences). Replaces the flat succ/drv
            # blocks: a recurrent student cannot learn its memory
            # from shuffled single rows.
            # cadence 3: one segment step is 98 ms on the 4090
            # (measured 2026-08-18, B=4 L=96, uint8-transfer path) --
            # every-other-iteration would eat the 10 Hz pacer whole
            if iter_n % 3 == 1 and trail_rows(succ_replay) >= 1200:
                picks = pick_trails(succ_replay, 3, rng)
                if star_replay:
                    # star trails ride every batch: permanent,
                    # never diluted away
                    picks += pick_trails(star_replay, 1, rng)
                wins, seg_l = make_segments(picks, rng)
                if wins:
                    st_s = train_step_sequences(net, optim, wins,
                                                seg_l, device, gauges)
                    if st_s.get("stepped"):
                        updates += 1
                        losses.append(st_s.get("loss", 0.0))
                        del losses[:-200]
                        _gauge(gauges, "seq_gnorm", st_s["gnorm"])
                        _gauge(gauges, "seq_lab",
                               float(st_s.get("lab_n", 0)))
                        _gauge(gauges, "seq_len", float(seg_l))

            if iter_n % 20 == 0 and trail_rows(neg_replay) >= 256:
                wins, seg_l = make_segments(
                    pick_trails(neg_replay, 4, rng), rng, seg_len=96)
                if wins and neg_step_sequences(net, optim, wins, seg_l,
                                               device, gauges):
                    neg_updates += 1

            now = time.time()
            if now - last_report > 30:
                last_report = now

                def g_mean(key):
                    return (round(float(np.mean(gauges[key])), 3)
                            if gauges.get(key) else None)
                abz = [np.mean(gauges[k]) for k in ("A", "B", "Z")
                       if gauges.get(k)]
                row = {"wall_s": round(now - started, 1), "legs": legs,
                       "arrivals": arrivals, "deaths": deaths,
                       "banked": banked, "peak_counter": peak_counter,
                       "env_scenes": ["-".join(map(str, states[i].scene))
                                      if states[i].valid else "?"
                                      for i in range(n_envs)],
                       "s2_calls": system2.calls, "updates": updates,
                       "neg_updates": neg_updates,
                       "comp_updates": comp_updates,
                       "drv_drops": drv_drops,
                       "labels": labels_n,
                       "trail_rows": trail_rows(succ_replay),
                       "drv_ent": g_mean("go"),
                       "seq_gnorm": g_mean("seq_gnorm"),
                       "comp_gnorm": g_mean("comp_gnorm"),
                       "seq_lab": g_mean("seq_lab"),
                       "seq_len": g_mean("seq_len"),
                       "surv": surv_harvests,
                       "comp_hot": comp_hot,
                       "self_legs": self_legs_n,
                       "self_cmds": self_cmds_n,
                       "dagger": system2.dagger_labels,
                       "comp_ent": (round(float(
                           np.mean(comp_ent_window)), 3)
                           if comp_ent_window else None),
                       "stuck_ev": stuck_events,
                       "revisits": revisit_events,
                       "giveups": giveups,
                       "compliance": round(comp_hits
                                           / max(1, comp_total), 3),
                       "comp_w": round(comp_hits_w
                                       / max(1, comp_total_w), 3),
                       "comp_ema": [round(v, 2) for v in comp_ema],
                       "mem_recalls": mem_recalls,
                       "plan_v": system2.plan_version,
                       "reflections": system2.reflections,
                       "reflect_rej": system2.reflect_rejects,
                       # staleness gauges: seconds since each mechanism
                       # last succeeded -- the numbers a heartbeat can
                       # actually trust (a frozen ratio cannot fall)
                       "drive_age": [round(now - t, 1) if t else -1
                                     for t in system2.last_send_ok],
                       "ver_age": (round(now - verifier.last_ok, 1)
                                   if verifier and verifier.last_ok
                                   else -1),
                       "vetoes": (verifier.vetoes if verifier else 0),
                       "ver_rate": (round(verifier.hits
                                          / max(1, verifier.calls), 3)
                                    if verifier else None),
                       "arr_unver": system2.arr_unverified,
                       "fresh_frac": (round(fresh_hits[0]
                                            / max(1, fresh_hits[1]), 3)),
                       "fresh_by_env": [round(a / max(1, b), 2)
                                        for a, b in fresh_env],
                       "rebox_rate": (round(system2.rebox_hits
                                            / max(1, system2.rebox_tries),
                                            3)),
                       "ent": (round(float(np.mean(abz)), 3)
                               if abz else None),
                       "loss": (round(float(np.mean(losses[-50:])), 3)
                                if losses else None)}
                if drill:
                    # the drill's heartbeat: the frontier value must be
                    # visible moving, or not moving, every 30 s (L-30)
                    row["drill_peak"] = (round(drill_peak, 1)
                                         if drill_peak is not None
                                         else None)
                    row["drill_stand"] = round(drill_stand, 1)
                    row["ratchets"] = ratchets
                    row["routes"] = len(system2.routes)
                    row["route_w"] = system2.route_writes
                    row["stick_ent"] = g_mean("stick")
                    row["n_cells"] = archive.n_cells
                    row["star_rows"] = trail_rows(star_replay)
                    if archive.n_cells > archive.capacity - 50000:
                        log("WARNING: cell store within 50k of "
                            "capacity - minting will stop (raise "
                            "capacity in params.json)")
                    row["drill"] = [
                        [(drill_anchor[k].anchor_id
                          if drill_anchor[k] is not None else -1),
                         drill_att[k], drill_dry[k]]
                        for k in range(n_envs)]
                metrics.write(json.dumps(row) + "\n")
                metrics.flush()
                comp_hits_w = comp_total_w = 0
                log(" ".join(f"{k}={v}" for k, v in row.items()))
                torch.save({"model": net.state_dict()},
                           out / "policy-latest.pt")
                if now - last_snap > 3600:
                    # hourly immutable snapshots: latest-only was the
                    # sole artifact of a day's learning (audit); keep 6
                    last_snap = now
                    snap_n += 1
                    torch.save({"model": net.state_dict()},
                               out / f"policy-h{snap_n:03d}.pt")
                    old_snap = out / f"policy-h{snap_n - 6:03d}.pt"
                    if old_snap.exists():
                        old_snap.unlink()
                    # experience snapshots ride the same clock: a
                    # crash between saves loses at most an hour of
                    # rows, never the run's
                    persist_replays()
                if banked and now - last_save > 300:
                    last_save = now
                    threading.Thread(target=archive.save_meta,
                                     daemon=True).start()
                    # banked anchors join the start pool; scarce-scene
                    # weights follow the new census
                    anchors = [a for a in archive.anchors
                               if len(a.pos_eval) == 3]
                    scene_count = {}
                    for a in anchors:
                        k2 = tuple(a.scene_eval)
                        scene_count[k2] = scene_count.get(k2, 0) + 1
                    scarce_w = np.array(
                        [(0.05 + a.bias) / scene_count[tuple(a.scene_eval)]
                         for a in anchors], dtype=np.float64)
                    scarce_w /= scarce_w.sum()
            if hz > 0:
                spare = 1.0 / hz - (time.perf_counter() - iter_t)
                if spare > 0:
                    time.sleep(spare)
    finally:
        system2.stop_flag = True
        if verifier is not None:
            verifier.stop_flag = True
        time.sleep(1.5)   # let in-flight VLM threads finish their last
        # event write before the files close under them
        lessons_file.close()
        events.close()
        metrics.close()
        persist_replays(block=True)   # experience survives the process
        if banked:
            archive.save_meta(block=True)   # shutdown save waits for
            # any in-flight daemon save, then writes atomically
        try:
            pool.close()
        except Exception as error:
            log(f"pool close: {error}")
    log(f"done: legs={legs} arrivals={arrivals} s2_calls={system2.calls} "
        f"updates={updates}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
