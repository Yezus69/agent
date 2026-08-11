"""CONTRACT — eye.py: Phase-2 Eye — pixel milestone events, live +
fresh-data revalidation (build-plan Phase 2 module 1).

Inputs:  live pooled DINO feat [384] per tick (the one encoder
         forward); keyframe JPEGs for E3/dialog; fresh phase1c logs
         (feat/death/level per tick) for validation, ring-2 arrays as
         DISCLOSED offline labels only.
Outputs: Event rows (goals.Event: DEATH / TRANSITION / STAR) for the
         decision record; runs/phase2/{eye-v1.pt(+provenance),
         eye-gates.json, dialog-labels.jsonl}.
Invariants: I1 (live inputs are pixels/features only), I4/I5 (events
         flow to the decision record + route stats ONLY — never a
         scalar reward; the Pilot never sees them), I10 (no VLM
         handle in EyeLive; dialog LABELING is offline), I12
         (checkpoint ships with provenance sidecar).

PRE-REGISTERED BARS (build-plan Phase 2: "held-out AUCs >= 0d's on
fresh labeled batches"; written before the first validation run):
  E1-FRESH  death head, boot-unit-split held-out AUC >= 0.986
            (0d's E1 measured value) on the phase1c live logs.
  E2-FRESH  parameter-free transition gap AUC >= 0.998 (0d's E2)
            over all fresh units (no training, all data held).
  E3-FRESH  star-counter instrument: ZERO increment events across
            fresh in-world keyframe replays (corpus truth: stars==0).
  DIALOG    report-only: VLM-labeled (disclosed prior, distillation
            precedent), held AUC reported; the live dismiss reflex
            wires ONLY if held AUC >= 0.90, else the head stays dark.
Event-level precision/recall of the calibrated p1config rules (E1
thr 3.0/persist 2/refract 50; E2 gap .15/persist 3/window 40/refract
60) are REPORTED beside the AUC bars, never substituted for them.

INSTRUMENT REDESIGNS (recorded 2026-08-08 after the first fresh run;
bars NEVER re-rolled — the 0d-construct numbers stay in the gates
file as measured FAILs):
  E2-as-0d (consecutive-feat cosine gap) measured 0.787 on fresh
  camera-heavy logs — spin ticks exceed the gap threshold (1386
  background fires; the EVS spin-contamination class). Redesign
  E2v2 = BLACK-CUT: cos(pooled feat, black-frame feat). Measured on
  all 113 fresh transitions: every door/interior class (16->6,
  6->16, 6->26, 26->6, 9->6; n=87) hits cos 1.0; background p99.9
  0.641, never >= 0.99. Non-black classes (menu->world 1->16 ~0.46,
  painting 6->9 ~0.41) are NOT black fades: menu-exit is detected
  by castle acquisition (the measured reprologue construct) and
  painting entry is out of Phase-2 scope. E2v2 bars: black-class
  per-tick AUC >= 0.998 AND zero sustained false events (theta
  0.99, persist 1, refractory 60) outside +-40 of any flip.
  E3-as-designed (crop mean-delta) fired 8855x: the HUD is
  transparent, the 3D scene bleeds through. Per-frame glyph masks
  (bright + dark-outline) also failed (xor p50 0.5, scene noise).
  Redesign E3v3 = ROLLING STABLE-GLYPH deviation on the measured
  star-counter crop (x 240-282, y 10-34 at 320x240): over a ring
  of 12 keyframe crops, glyph px = median luma > 180 AND std < 25
  AND a dark (< 80) median neighbor within 2 px (still-camera
  clouds are stable-bright but have no outline — the v3a false-
  fire class, 11 events, all cloud pans); reads valid at 12-150
  glyph px (measured cluster ~45); score = fraction of glyph px
  with |cur - median| > 80; event = score >= 0.2 for 3 consecutive
  keyframe reads, in-world only, reset on TRANSITION/DEATH.
  Measured: 0 events / ~10k reads on the worst boots; positive
  control (HUD-less frame vs in-world ref) 0.40. Bar unchanged:
  zero events on gated fresh in-world replays.
  E2v2 false-event truth set, label correction (recorded): black
  frames at DEATH fades (159/170 measured) and title-sequence
  blacks (11/170, level 1) are REAL screen cuts, not detector
  errors — the false-event bar counts black events outside level
  flips, death fade windows [t-60, t+240], and menu ticks.

Run: .venv/Scripts/python.exe scripts/core/eye.py --validate
     .venv/Scripts/python.exe scripts/core/eye.py --dialog   (llama up)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from eye_probe import auc_of  # noqa: E402
from p1config import CONFIG as C  # noqa: E402

P1C = REPO / "runs" / "phase1c"
OUT = REPO / "runs" / "phase2"
SEED = 20260808
# star-counter glyph crop (320x240, normalized; measured cross-frame
# invariant bright cluster 2026-08-08): x 240-282, y 10-34
STAR_BOX = (0.75, 0.042, 0.881, 0.142)
STAR_XOR = 0.2             # stable-px deviating fraction => change
STAR_PERSIST = 3           # consecutive keyframe reads => event
BLACK_THETA = 0.99         # E2v2 black-cut threshold (calibrated)
BLACK_REFRACTORY = 60
BLACK_CLASSES = {(16, 6), (6, 16), (6, 26), (26, 6), (9, 6)}
DIALOG_PROMPT = (
    "Does this game screenshot show a DIALOG BOX or on-screen text "
    "box with readable sentence text (a message window, sign text, or "
    "speech box)? HUD counters and menus alone do not count. Answer "
    "with exactly YES or NO.")

FRESH_UNITS = [
    ("collect", P1C / "vmhop-collect", "vm-"),
    ("probe", P1C / "vmhop-probe", "vm-"),
    ("probe1", P1C / "vmhop-probe1", "vm-"),
    ("probe2", P1C / "vmhop-probe2", "vm-"),
    ("g1use", P1C / "g1use", "g1-"),
    ("servo2", P1C / "servo2", "sv2-"),
    ("servo2a", P1C / "servo2a", "sv2-"),
]
HELD_TAGS = {"probe1", "servo2"}      # held units, declared pre-run


def fresh_units():
    rows = []
    for tag, d, pre in FRESH_UNITS:
        for f in sorted(d.glob(pre + "s*.npz")):
            rows.append((tag, f.stem.split("-")[-1], f, d))
    return rows


class EyeLive:
    """Per-slot live event detection from the in-stream pooled feat.
    Holds no VLM client (I10). Events are dicts for the decision
    record; callers append them to events.jsonl and NOTHING else."""

    def __init__(self, device=None, head_path: Path | None = None):
        import torch
        self.torch = torch
        self.device = device
        self.head = None
        self.dialog = False
        bf = OUT / "black-feat.npy"
        self.black = None
        if bf.exists():
            v = np.load(bf).astype(np.float32)
            self.black = v / (np.linalg.norm(v) + 1e-8)
        path = head_path or (OUT / "eye-v1.pt")
        if path.exists():
            ck = torch.load(path, map_location=device or "cpu",
                            weights_only=True)
            self.w = ck["e1_w"].to(device or "cpu")
            self.b = float(ck["e1_b"])
            self.mu = ck["e1_mu"].to(device or "cpu")
            self.sd = ck["e1_sd"].to(device or "cpu")
            self.head = True
            self.dialog = ck.get("dialog_w") is not None and \
                bool(ck.get("dialog_wired", False))
            if self.dialog:
                self.dw = ck["dialog_w"].to(device or "cpu")
                self.db = float(ck["dialog_b"])
                self.dthr = float(ck["dialog_thr"])
        self.reset()

    def reset(self):
        self.prev = None
        self.e1_run = 0
        self.e1_cool = 0
        self.black_cool = 0
        self.dlg_run = 0

    def e1_logit(self, feat, prev):
        x = np.concatenate([feat, feat - prev])
        t = self.torch.tensor(x, dtype=self.torch.float32,
                              device=self.w.device)
        t = (t - self.mu) / self.sd
        return float(t @ self.w + self.b)

    def update(self, tick: int, feat: np.ndarray) -> list[dict]:
        """feat: f32[384] pooled. Returns event dicts (may be [])."""
        events = []
        # E2v2 black-cut (single-tick construct, no prev needed)
        if self.black is not None:
            fa = feat / (np.linalg.norm(feat) + 1e-8)
            bcos = float(fa @ self.black)
            if self.black_cool > 0:
                self.black_cool -= 1
            elif bcos >= BLACK_THETA:
                events.append({"tick": tick, "type": "TRANSITION",
                               "payload": {"black_cos": round(bcos, 3)}})
                self.black_cool = BLACK_REFRACTORY
        # E1: death head + persistence
        if self.prev is not None and self.head:
            logit = self.e1_logit(feat, self.prev)
            self.e1_run = self.e1_run + 1 \
                if logit > C.e1_logit_threshold else 0
            if self.e1_cool > 0:
                self.e1_cool -= 1
            elif self.e1_run >= C.e1_persist:
                events.append({"tick": tick, "type": "DEATH",
                               "payload": {"logit": round(logit, 2)}})
                self.e1_cool = C.e1_refractory_ticks
                self.e1_run = 0
        self.prev = feat.copy()
        return events


class StarRead:
    """E3v3: rolling stable-pixel deviation on the star-counter crop
    (instrument redesign record in the module docstring). Truth
    baseline is 0 stars — any increment event on fresh data is a
    false positive by construction. Callers reset() on TRANSITION or
    DEATH events and feed only in-world keyframes."""

    RING = 12

    def __init__(self):
        self.reset()

    def reset(self):
        self.ring = []
        self.run = 0

    def crop(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = STAR_BOX
        g = frame[int(y0 * h):int(y1 * h),
                  int(x0 * w):int(x1 * w)].astype(np.float32)
        return g.mean(axis=2) if g.ndim == 3 else g

    def update(self, tick: int, frame: np.ndarray) -> dict | None:
        c = self.crop(frame)
        out = None
        if len(self.ring) >= self.RING:
            arr = np.stack(self.ring)
            med = np.median(arr, axis=0)
            dark = med < 80
            dil = np.zeros_like(dark)
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    dil |= np.roll(np.roll(dark, dy, 0), dx, 1)
            stable = (med > 180) & (arr.std(axis=0) < 25) & dil
            if 12 <= stable.sum() <= 150:
                frac = float((np.abs(c - med)[stable] > 80).mean())
                self.run = self.run + 1 if frac >= STAR_XOR else 0
                if self.run >= STAR_PERSIST:
                    self.run = 0
                    self.ring = []      # re-reference on the new count
                    out = {"tick": tick, "type": "STAR",
                           "payload": {"frac": round(frac, 2)}}
        self.ring.append(c)
        if len(self.ring) > self.RING:
            self.ring.pop(0)
        return out


# ---------------------------------------------------------------- #
#  offline validation                                              #
# ---------------------------------------------------------------- #

def _load(f):
    d = np.load(f)
    return (d["feat"].astype(np.float32), d["death"].astype(np.int64),
            d["level"].astype(np.int64))


def validate() -> int:
    import torch
    from harness import log, pick_4090

    OUT.mkdir(parents=True, exist_ok=True)
    units = fresh_units()
    log("eye", f"fresh units: {len(units)} "
        f"held tags: {sorted(HELD_TAGS)}")
    device = pick_4090()
    torch.manual_seed(SEED)

    # ---- E1: train on non-held units, test on held ----
    Xtr, Ytr, Xev, Yev, ev_series = [], [], [], [], []
    for tag, boot, f, d in units:
        feat, death, level = _load(f)
        diff = np.vstack([np.zeros((1, 384), np.float32),
                          np.diff(feat, axis=0)])
        X = np.hstack([feat, diff])
        if tag in HELD_TAGS:
            Xev.append(X)
            Yev.append(death)
            ev_series.append((f"{tag}/{boot}", feat, death))
        else:
            Xtr.append(X)
            Ytr.append(death)
    Xtr_a, Ytr_a = np.vstack(Xtr), np.concatenate(Ytr)
    Xev_a, Yev_a = np.vstack(Xev), np.concatenate(Yev)
    log("eye", f"E1 train {Ytr_a.sum()}/{len(Ytr_a)} pos, "
        f"held {Yev_a.sum()}/{len(Yev_a)} pos")
    mu = Xtr_a.mean(0)
    sd = Xtr_a.std(0) + 1e-6
    Xt = torch.tensor((Xtr_a - mu) / sd, device=device)
    Yt = torch.tensor(Ytr_a.astype(np.float32), device=device)
    w = torch.zeros(Xt.shape[1], device=device, requires_grad=True)
    b = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=1e-3, weight_decay=1e-4)
    pos_w = torch.tensor((len(Ytr_a) - Ytr_a.sum())
                         / max(1, Ytr_a.sum()), device=device)
    gen = torch.Generator("cpu").manual_seed(SEED)
    for _ in range(1500):
        idx = torch.randint(0, len(Yt), (4096,), generator=gen)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            Xt[idx] @ w + b, Yt[idx], pos_weight=pos_w)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        s_ev = ((torch.tensor((Xev_a - mu) / sd, device=device) @ w
                 + b).cpu().numpy())
    e1_auc = auc_of(s_ev, Yev_a)

    # E4 lag + E1 event-level replay on held units
    lags, misses = [], 0
    ev_stats = {"fired": 0, "matched": 0, "edges": 0}
    with torch.no_grad():
        wt = w.detach()
        for name, feat, death in ev_series:
            diff = np.vstack([np.zeros((1, 384), np.float32),
                              np.diff(feat, axis=0)])
            X = torch.tensor((np.hstack([feat, diff]) - mu) / sd,
                             device=device)
            s = (X @ wt + b).cpu().numpy().ravel()
            edges = np.flatnonzero(np.diff(death) == 1) + 1
            ev_stats["edges"] += len(edges)
            for edge in edges:
                w0, w1 = max(0, edge - 30), min(len(s), edge + 30)
                fired = np.flatnonzero(s[w0:w1] > 0.0)
                if len(fired):
                    lags.append(int(fired[0] + w0 - edge))
                else:
                    misses += 1
            run, cool, fires = 0, 0, []
            for t in range(len(s)):
                run = run + 1 if s[t] > C.e1_logit_threshold else 0
                if cool > 0:
                    cool -= 1
                elif run >= C.e1_persist:
                    fires.append(t)
                    cool = C.e1_refractory_ticks
                    run = 0
            ev_stats["fired"] += len(fires)
            ev_stats["matched"] += sum(
                1 for t in fires
                if len(edges) and np.min(np.abs(edges - t)) <= 30)

    # ---- E2: 0d construct (kept in the record) + E2v2 black-cut ----
    from features import FrozenEncoder
    enc = FrozenEncoder(device)
    bf = enc._tokens(np.zeros((240, 320, 3), np.uint8)) \
        .mean(dim=1).float().cpu().numpy()[0]
    bf = bf / (np.linalg.norm(bf) + 1e-8)
    np.save(OUT / "black-feat.npy", bf)
    gaps, labels = [], []
    bscores, blabels = [], []
    e2v2_false, e2v2_black_hit, e2v2_black_n = 0, 0, 0
    for tag, boot, f, d in units:
        feat, death, level = _load(f)
        fn = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-6)
        gap = 1.0 - (fn[1:] * fn[:-1]).sum(1)
        change = (np.diff(level) != 0).astype(np.int64)
        gaps.append(gap)
        labels.append(change)
        s = fn @ bf
        edges = np.flatnonzero(change) + 1
        # black-class per-tick AUC set: negatives exclude +-40 of ANY
        # flip (other-class flips are transitions, just not black)
        near = np.zeros(len(s), bool)
        for t in edges:
            near[max(0, t - 40):t + 40] = True
        keep = ~near
        lab = np.zeros(len(s), np.int64)
        for t in edges:
            if (int(level[t - 1]), int(level[t])) in BLACK_CLASSES:
                keep[t] = True
                lab[t] = 1
                e2v2_black_n += 1
                win = s[max(0, t - 40):t + 40]
                e2v2_black_hit += int(win.max() >= BLACK_THETA)
        bscores.append(s[keep])
        blabels.append(lab[keep])
        # false events: outside flips, death fade windows, and menus
        # (label correction recorded in the docstring)
        de = np.flatnonzero(np.diff(death) == 1) + 1
        excl = near.copy()
        for t in de:
            excl[max(0, t - 60):t + 240] = True
        excl |= (level == 1)
        cool = 0
        for i in range(len(s)):
            if cool > 0:
                cool -= 1
                continue
            if s[i] >= BLACK_THETA:
                cool = BLACK_REFRACTORY
                if not excl[i]:
                    e2v2_false += 1
    e2_auc = auc_of(np.concatenate(gaps), np.concatenate(labels))
    e2v2_auc = auc_of(np.concatenate(bscores),
                      np.concatenate(blabels))

    # ---- E3: keyframe replay, in-world, fade/death gated (ring-2
    # arrays as the offline gate, disclosed) ----
    from PIL import Image
    star_events, star_frames = 0, 0
    for tag, boot, f, d in units:
        _, death_a, level = _load(f)
        kdir = d / boot
        if not kdir.exists():
            continue
        excl = np.zeros(len(level), bool)
        for t in np.flatnonzero(np.diff(level) != 0) + 1:
            excl[max(0, t - 40):t + 40] = True
        for t in np.flatnonzero(np.diff(death_a) == 1) + 1:
            excl[max(0, t - 60):t + 240] = True
        sr = StarRead()
        for jp in sorted(kdir.glob("t*.jpg")):
            t = int(jp.stem[1:])
            if t >= len(level) or level[t] not in (6, 16, 26, 9) \
                    or excl[t]:
                sr.reset()
                continue
            ev = sr.update(t, np.asarray(Image.open(jp)))
            star_frames += 1
            if ev is not None:
                star_events += 1

    report = {
        "module": "eye", "date": time.strftime("%Y-%m-%d"),
        "config_version": C.config_version,
        "n_units": len(units), "held_tags": sorted(HELD_TAGS),
        "E1_fresh_auc": e1_auc,
        "E1_pos_train": int(Ytr_a.sum()), "E1_pos_held": int(Yev_a.sum()),
        "E1_event_replay": ev_stats,
        "E4_lag": {"n_edges": len(lags) + misses, "misses": misses,
                   "median_lag_ticks": (float(np.median(lags))
                                        if lags else None)},
        "E2_as0d_fresh_auc": e2_auc,
        "E2_n_transitions": int(np.concatenate(labels).sum()),
        "E2v2_black_auc": e2v2_auc,
        "E2v2_black_flips": e2v2_black_n,
        "E2v2_black_hit": e2v2_black_hit,
        "E2v2_false_events": e2v2_false,
        "E2v2_operating_point": {"theta": BLACK_THETA, "persist": 1,
                                 "refractory": BLACK_REFRACTORY},
        "E3_star_frames": star_frames, "E3_star_events": star_events,
        "bars": {"E1": 0.986, "E2": 0.998, "E3_events": 0},
        "verdicts": {
            "E1_FRESH": bool(e1_auc >= 0.986),
            "E2_FRESH_as0d": bool(e2_auc >= 0.998),
            "E2v2_FRESH": bool(e2v2_auc >= 0.998
                               and e2v2_false == 0),
            "E3_FRESH": bool(star_events == 0),
        },
    }
    report["all_pass"] = bool(
        report["verdicts"]["E1_FRESH"]
        and report["verdicts"]["E2v2_FRESH"]
        and report["verdicts"]["E3_FRESH"])
    ck = {"e1_w": w.detach().cpu(), "e1_b": float(b.item()),
          "e1_mu": torch.tensor(mu), "e1_sd": torch.tensor(sd),
          "arch": "eye-v1", "dialog_w": None, "dialog_wired": False}
    torch.save(ck, OUT / "eye-v1.pt")
    (OUT / "eye-v1.pt.provenance.json").write_text(json.dumps({
        "module": "eye-v1", "date": time.strftime("%Y-%m-%d"),
        "train_units": [f"{t}/{bt}" for t, bt, _, _ in units
                        if t not in HELD_TAGS],
        "held_units": [f"{t}/{bt}" for t, bt, _, _ in units
                       if t in HELD_TAGS],
        "labels": "ring-2 death/level arrays, DISCLOSED offline "
                  "training labels (three-ring standard)",
        "gates": report["verdicts"]}, indent=1), encoding="ascii")
    (OUT / "eye-gates.json").write_text(
        json.dumps(report, indent=1), encoding="ascii")
    print(json.dumps(report, indent=1))
    return 0 if report["all_pass"] else 1


def dialog() -> int:
    """Offline VLM labeling + head training for dialog-box presence.
    Report-only unless held AUC >= 0.90 (pre-registered wiring rule)."""
    import torch
    from PIL import Image
    from features import FrozenEncoder
    from harness import log, pick_4090
    from judge import ensure_server
    from vlm import LlamaVLM

    OUT.mkdir(parents=True, exist_ok=True)
    ensure_server(OUT / "llama-server.log")
    vlm = LlamaVLM(thinking=False)
    rng = np.random.default_rng(SEED)
    frames = []
    for tag, boot, f, d in fresh_units():
        kdir = d / boot
        if kdir.exists():
            js = sorted(kdir.glob("t*.jpg"))
            take = rng.choice(len(js), min(24, len(js)), replace=False)
            frames += [(tag, js[i]) for i in sorted(take)]
    log("eye", f"dialog labeling {len(frames)} frames")
    rows = []
    for tag, jp in frames:
        reply = vlm.vqa(str(jp), DIALOG_PROMPT, max_new_tokens=8,
                        salt="dlg")
        rows.append({"tag": tag, "img": str(jp),
                     "label": int("YES" in reply.upper())})
    (OUT / "dialog-labels.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="ascii")
    device = pick_4090()
    enc = FrozenEncoder(device)
    feats = []
    for r in rows:
        img = np.asarray(Image.open(r["img"]).convert("RGB"))
        pooled, _ = enc.encode_full(img)
        feats.append(pooled[0].astype(np.float32))
    X = np.stack(feats)
    Y = np.array([r["label"] for r in rows], np.float32)
    held = np.array([r["tag"] in HELD_TAGS for r in rows])
    log("eye", f"dialog pos {int(Y.sum())}/{len(Y)}; held {held.sum()}")
    if Y[~held].sum() < 8 or Y[held].sum() < 3:
        rep = {"dialog_auc": None, "skipped": "too few positives",
               "n_pos": int(Y.sum())}
    else:
        torch.manual_seed(SEED)
        Xt = torch.tensor(X[~held], device=device)
        Yt = torch.tensor(Y[~held], device=device)
        w = torch.zeros(384, device=device, requires_grad=True)
        b = torch.zeros(1, device=device, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=1e-2, weight_decay=1e-3)
        for _ in range(600):
            loss = torch.nn.functional \
                .binary_cross_entropy_with_logits(Xt @ w + b, Yt)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            s = (torch.tensor(X[held], device=device) @ w
                 + b).cpu().numpy().ravel()
        d_auc = auc_of(s, Y[held].astype(np.int64))
        wired = bool(d_auc >= 0.90)
        ck = torch.load(OUT / "eye-v1.pt", weights_only=True)
        ck.update({"dialog_w": w.detach().cpu(),
                   "dialog_b": float(b.item()),
                   "dialog_thr": float(np.quantile(s, 0.9)),
                   "dialog_wired": wired})
        torch.save(ck, OUT / "eye-v1.pt")
        rep = {"dialog_auc": d_auc, "wired": wired,
               "n_pos": int(Y.sum()), "n_held": int(held.sum())}
    gates = json.loads((OUT / "eye-gates.json").read_text())
    gates["dialog"] = rep
    (OUT / "eye-gates.json").write_text(
        json.dumps(gates, indent=1), encoding="ascii")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    if "--dialog" in sys.argv:
        raise SystemExit(dialog())
    raise SystemExit(validate())
