"""hudread.py — M3/3a: the star-counter VALUE read (instrument SV1).

CONTRACT (spec v2 §10 HUD value readers + counter-scope rule; §17.1
counters; §4.2 point-valued counters; build-plan Phase-3 step 2;
ledger item 3a):
- SV1 extends E3v3's stable-glyph localization (eye.py, gated
  0 false / 48.6k reads) with a small digit classifier — the v2.0
  §10 designated path. The crop, luma, ring, and stable-glyph mask
  are E3v3 VERBATIM (calibration-parity law): ring of 12 keyframe
  crops of STAR_BOX; glyph px = median luma > 180 AND ring std < 25
  AND a dark (< 80) median neighbor within 2 px; window valid at
  12-150 glyph px. SV1 then reads crop-FIXED glyph windows (the HUD
  renders at fixed screen coords; windows measured 2026-08-08 on
  grounds/interior/BoB/m2 contexts), anchors the read on star+cross
  template matches, and classifies the digit FRAGMENT by nearest
  class template under the ASYMMETRIC distance (fraction of observed
  stable px off the template, best-of-±1px alignment) with threshold
  + margin. Construct lineage (redesigns recorded, bars never
  re-rolled): sv1a bright-mask bbox-centered patches FAILED on
  measurement (scene bleed through the transparent HUD + prototype
  washout, digit p99 dist 1.0; mint-run-sv1a.log); sv1b stable-mask
  bbox-centered patches FAILED (the stable subset is a background-
  dependent FRAGMENT of one fixed highlight ridge — 54% mint
  outliers in fragment-mode clusters); sv1c = fixed windows +
  fragment-vs-template asymmetric distance (clean mint, but tiny
  fragments of the ITALIC font's diagonal strokes alias across
  digits — lives-'4' control 40/1109 as-0); sv1d adds the masked-NCC
  confirmatory channel on the med-luma digit window (measured
  separation: true-0 p01 .875 vs lives max .495).
- VALUE semantics: the read is of the RING MEDIAN — a stable-counter
  read lagging ~RING/2 keyframe reads behind a change. The fast edge
  stays E3v3's event; SV1 supplies the value plane (§17.1
  star_count, point-valued + confidence).
- CLAIM SCOPE (RESTATED 2026-08-09, audit repair D21-F3; the D15b
  wording overclaimed): a digit class enters the bank ONLY with
  labeled exemplars. Measured 2026-08-08: stars == 0 across
  2,733,604 recorded npz ticks + 2,527,829 c1 telemetry rows — the
  mintable class set today is exactly {0}. The STRUCTURAL guarantee
  is only that no value OUTSIDE the minted bank can be emitted. An
  UNSEEN positive digit is compared against the 0-template like any
  glyph and CAN alias to 0 if its fragment lies on the template and
  the NCC confirms — "digits >= 1 abstain by construction" was
  UNSUPPORTED. The defensible result: zero-class SELECTIVE accuracy
  on all-zero corpora (0 misreads / 42,552 held) + two controls
  (lives-digit, swap). Positive-value behavior is NOT-RUNNABLE for
  the star band; the lives-BAND positive-digit gate (livesdigit.py,
  derived lives truth) bounds HUD-font digit discrimination
  empirically. MANDATORY RE-CONFIRMATION: the slice's first
  nonzero-star boot re-runs the value gate on its ring-2 truth
  before any VERIFIED read at value >= 1.
- Counter-scope rule (I4'): star_count is a terminal/diagnostic
  value, never shaping. TaskState writes go through write_read() —
  VERIFIED tier only when the registered gate passed (gated=True)
  and the read is a READ; everything else refuses (no garbage
  writes; ungated instruments cannot reach VERIFIED, §4.2).

PRE-REGISTERED GATE (bars written before the held validation ran;
§13.4a frozen constants = everything in GATE_BARS plus the operating
point recorded in the gates JSON; truth = ring-2 stars channel,
disclosed labels — the sanctioned source):
  SV-READ0    zero value misreads on held gated in-world ring-full
              reads (READ with value != truth is a misread). Bar: 0.
  SV-COVERAGE READ / ring-full reads on the same denominator
              >= 0.80 (makes zero-misreads non-vacuous).
  SV-NOHUD    zero READs on held non-world (level 1) ring-full
              reads. Bar: 0.
  SV-CTRL-LIVESDIGIT zero lives-counter digit patches (real HUD-font
              nonzero digits, control-only crop) classified as 0.
  SV-CTRL-SWAP zero READs on digit-swap probes (cross glyph pasted
              into the digit slot). Bar: 0.
Controls are builder-synthesized/observed probes recorded as
controls, never truth (E3 positive-control precedent). Replay gating
is E3's verbatim: levels {6,16,26,9}, level-flip ±40 and death-fade
[t-60,t+240] exclusions, reset on gaps. Train/held split declared
pre-run in _units(): p1c held tags = eye.HELD_TAGS, capture s1g0
held, phase2 waves >= 28 held, all m2 smoke boots held.

Run: .venv/Scripts/python.exe scripts/core/hudread.py --mint
     .venv/Scripts/python.exe scripts/core/hudread.py --validate
Artifacts: runs/phase3/m3/starvalue-v1.npz (+ .provenance.json),
           runs/phase3/m3/starvalue-gates.json
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import eye  # noqa: E402  (STAR_BOX + StarRead.crop are the parity source)
from p1config import CONFIG as C  # noqa: E402

M3 = REPO / "runs" / "phase3" / "m3"
BANK_PATH = M3 / "starvalue-v1.npz"
GATES_PATH = M3 / "starvalue-gates.json"

# ---- E3v3-verbatim mask constants (calibration parity; eye.py) ----
RING = 12
BRIGHT, STD_STABLE, DARK = 180.0, 25.0, 80.0
STABLE_MIN, STABLE_MAX = 12, 150
# ---- SV1 layout (measured cross-context 2026-08-08; crop is 41x24;
# the HUD renders at FIXED screen coords — windows are crop-fixed,
# ((r0, r1), (c0, c1)); sv1c construct redesign, recorded)
STAR_WIN, CROSS_WIN = ((2, 16), (0, 14)), ((5, 19), (17, 31))
DIGIT_WIN = ((2, 16), (30, 42))
LIVES_DIGIT_WIN = ((2, 16), (52, 64))   # control-only, lives band
MIN_STAR_PX, MIN_CROSS_PX, MIN_DIGIT_PX = 6, 8, 4
ALIGN_SHIFT = 1
MARGIN = 0.10               # runner-up margin (inert while |bank|==1)
THETA_CAP_DIGIT, THETA_CAP_ANCHOR = 0.30, 0.35
OUTLIER_DIST = 0.5          # mint-side inlier fence (counted, recorded)
TEMPLATE_MIN_FRAC = 0.02    # template px = on in >= 2% of exemplars
# sv1d confirmatory channel (measured 2026-08-08, train-side: true-0
# masked NCC p01 .875 vs lives-digit max .495 — rho sits mid-gap with
# >= .2 margin both sides): a READ additionally requires NCC of the
# med-luma digit window against the class med-template >= RHO_NCC,
# over the mint-measured consistency mask. NO shift search: the HUD
# is crop-fixed, so shifts never help the true class, and the ±1
# search measurably helped the adversary (11/878 lives digits leaked
# through at ncc <= .814 with shifts vs max .495 without).
RHO_NCC = 0.6
NCC_SHIFT = 0
THETA_RULE = ("theta = min(3 * p99 inlier train dist, cap); dist is "
              "ASYMMETRIC (fraction of observed stable px off the "
              "class template, best-of-±1 alignment); template px = "
              "on in >= 2% of exemplar fragments; outliers (dist >= "
              "0.5 to the rough template) excluded and counted")
IN_WORLD = (6, 16, 26, 9)
# lives-counter control crop (top-left band; control-only — no lives
# READER is built, Phase-4 boundary): digit at x 52-67 of the band
LIVES_BOX = (0.0, 0.042, 0.30, 0.142)
GATE_BARS = {"SV_misreads": 0, "SV_coverage": 0.80, "SV_nohud_reads": 0,
             "SV_ctrl_livesdigit_as0": 0, "SV_ctrl_swap_reads": 0}
MINT_EVERY, MINT_CAP, N_PROTO, CTRL_EVERY = 25, 400, 4, 40
TRUTH_NOTE = ("stars == 0 across 2,733,604 recorded npz ticks + "
              "2,527,829 c1 telemetry rows (scanned 2026-08-08); the "
              "mintable digit class set is exactly {0}")

_E3 = eye.StarRead()        # crop parity: the gated instrument's crop


def _crop(frame: np.ndarray, box=None) -> np.ndarray:
    if box is None:
        return _E3.crop(frame)
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = box
    g = frame[int(y0 * h):int(y1 * h),
              int(x0 * w):int(x1 * w)].astype(np.float32)
    return g.mean(axis=2) if g.ndim == 3 else g


def _stable(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """E3v3-verbatim stable-glyph mask over a (RING, H, W) stack."""
    med = np.median(arr, axis=0)
    dark = med < DARK
    dil = np.zeros_like(dark)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            dil |= np.roll(np.roll(dark, dy, 0), dx, 1)
    stable = (med > BRIGHT) & (arr.std(axis=0) < STD_STABLE) & dil
    return med, stable


def _patch(stable: np.ndarray, win) -> np.ndarray:
    """Boolean glyph fragment: the STABLE mask in a crop-FIXED window.
    sv1b/sv1c construct redesigns (recorded): the raw bright mask
    admits scene bleed through the transparent HUD (sv1a FAIL), and
    the stable subset of the gold glyph is a background-dependent
    FRAGMENT of one fixed highlight ridge — per-window bbox centering
    destroyed the glyph frame (sv1b FAIL: 54% mint outliers, modes =
    fragment clusters). The HUD is screen-fixed; windows are too."""
    (r0, r1), (c0, c1) = win
    out = np.zeros((r1 - r0, c1 - c0), bool)
    src = stable[r0:r1, c0:c1]
    out[:src.shape[0], :src.shape[1]] = src
    return out


def glyph_dist(obs: np.ndarray, template: np.ndarray) -> float:
    """ASYMMETRIC fragment distance: fraction of observed stable px
    lying OFF the class template, best-of-±ALIGN_SHIFT alignment.
    Fragments are subsets of the template ridge by construction, so
    template px the fragment did not show are not penalized; observed
    px outside the template are (foreign-glyph evidence)."""
    n = int(obs.sum())
    if n == 0:
        return 1.0
    best = 1.0
    for dy in range(-ALIGN_SHIFT, ALIGN_SHIFT + 1):
        for dx in range(-ALIGN_SHIFT, ALIGN_SHIFT + 1):
            s = np.roll(np.roll(obs, dy, 0), dx, 1)
            best = min(best, 1.0 - int((s & template).sum()) / n)
    return best


def _medwin(med: np.ndarray, win) -> np.ndarray:
    """Float med-luma patch of a crop-fixed window (NCC channel)."""
    (r0, r1), (c0, c1) = win
    out = np.zeros((r1 - r0, c1 - c0), np.float32)
    src = med[r0:r1, c0:c1]
    out[:src.shape[0], :src.shape[1]] = src
    return out


def _ncc(win: np.ndarray, tmpl: np.ndarray, mask: np.ndarray) -> float:
    """Masked normalized cross-correlation, best of ±NCC_SHIFT."""
    best = -1.0
    b = tmpl[mask]
    b = b - b.mean()
    nb = np.linalg.norm(b)
    if nb == 0:
        return -1.0
    for dy in range(-NCC_SHIFT, NCC_SHIFT + 1):
        for dx in range(-NCC_SHIFT, NCC_SHIFT + 1):
            a = np.roll(np.roll(win, dy, 0), dx, 1)[mask]
            a = a - a.mean()
            na = np.linalg.norm(a)
            if na > 0:
                best = max(best, float(a @ b / (na * nb)))
    return best


@dataclass
class WindowParse:
    med: np.ndarray
    stable_px: int
    star: np.ndarray
    cross: np.ndarray
    digit: np.ndarray
    digit_px: int
    med_digit: np.ndarray


def parse_window(ring: list[np.ndarray]) -> WindowParse | None:
    arr = np.stack(ring)
    med, stable = _stable(arr)
    n = int(stable.sum())
    if not (STABLE_MIN <= n <= STABLE_MAX):
        return None
    star = _patch(stable, STAR_WIN)
    cross = _patch(stable, CROSS_WIN)
    digit = _patch(stable, DIGIT_WIN)
    if int(star.sum()) < MIN_STAR_PX or int(cross.sum()) < MIN_CROSS_PX \
            or int(digit.sum()) < MIN_DIGIT_PX:
        return None
    return WindowParse(med, n, star, cross, digit, int(digit.sum()),
                       _medwin(med, DIGIT_WIN))


class PrototypeBank:
    """Digit + anchor prototypes with frozen thresholds (I12
    provenance sidecar written beside the npz)."""

    def __init__(self, digits: dict[int, np.ndarray], star, cross,
                 theta_digit: float, theta_star: float,
                 theta_cross: float, margin: float, provenance: dict,
                 med_templates: dict[int, np.ndarray] | None = None,
                 consist: np.ndarray | None = None,
                 rho: float = RHO_NCC):
        self.digits, self.star, self.cross = digits, star, cross
        self.theta_digit, self.theta_star = theta_digit, theta_star
        self.theta_cross, self.margin = theta_cross, margin
        self.provenance = provenance
        self.med_templates = med_templates or {}
        self.consist, self.rho = consist, rho

    def save(self, path: Path) -> None:
        from options import refuse_existing
        refuse_existing(path, "learned artifact (prototype bank)")
        refuse_existing(str(path) + ".provenance.json",
                        "learned-artifact sidecar")
        path.parent.mkdir(parents=True, exist_ok=True)
        arrs = {f"digit_{k}": v for k, v in self.digits.items()}
        arrs.update({f"med_{k}": v
                     for k, v in self.med_templates.items()})
        if self.consist is not None:
            arrs["consist"] = self.consist
        np.savez(path, star=self.star, cross=self.cross,
                 theta=np.array([self.theta_digit, self.theta_star,
                                 self.theta_cross, self.margin,
                                 self.rho]),
                 **arrs)
        with open(str(path) + ".provenance.json", "w") as f:
            json.dump(self.provenance, f, indent=1)

    @classmethod
    def load(cls, path: Path) -> "PrototypeBank":
        z = np.load(path)
        digits = {int(k.split("_")[1]): z[k].astype(bool)
                  for k in z.files if k.startswith("digit_")}
        meds = {int(k.split("_")[1]): z[k].astype(np.float32)
                for k in z.files if k.startswith("med_")}
        th = z["theta"]
        with open(str(path) + ".provenance.json") as f:
            prov = json.load(f)
        return cls(digits, z["star"].astype(bool),
                   z["cross"].astype(bool), float(th[0]), float(th[1]),
                   float(th[2]), float(th[3]), prov,
                   med_templates=meds,
                   consist=(z["consist"].astype(bool)
                            if "consist" in z.files else None),
                   rho=float(th[4]) if len(th) > 4 else RHO_NCC)

    def classify(self, digit_patch: np.ndarray,
                 med_win: np.ndarray | None = None
                 ) -> tuple[int | None, float, float | None]:
        """(value, fragment_dist, ncc). Nearest class template under
        theta + margin, then the NCC confirmatory check when the bank
        carries a med template (sv1d). Abstains -> (None, dist, ncc):
        an unminted glyph can never yield a value."""
        d = sorted((glyph_dist(digit_patch, p), v)
                   for v, p in self.digits.items())
        best, val = d[0]
        if best > self.theta_digit:
            return None, best, None
        if len(d) > 1 and d[1][0] - best < self.margin:
            return None, best, None
        tmpl = self.med_templates.get(val)
        if tmpl is not None:
            if med_win is None:
                return None, best, None
            ncc = _ncc(med_win, tmpl, self.consist)
            if ncc < self.rho:
                return None, best, ncc
            return val, best, ncc
        return val, best, None


@dataclass
class ValueRead:
    tick: int
    status: str          # WARMUP|NO_HUD|UNKNOWN_GLYPH|READ|UNCLASSIFIED
    value: int | None
    dist: float | None
    stable_px: int
    digit_px: int
    ncc: float | None = None


class StarValueRead:
    """SV1 live class: per-keyframe update; E3v3 ring order (window
    parsed from the ring BEFORE the current crop is appended).
    Callers reset() on TRANSITION/DEATH and feed in-world keyframes
    (the E3 caller contract)."""

    def __init__(self, bank: PrototypeBank | None = None):
        self.bank = bank
        self.reset()

    def reset(self) -> None:
        self.ring: list[np.ndarray] = []
        self.last_parse: WindowParse | None = None

    def update(self, tick: int, frame: np.ndarray) -> ValueRead:
        out = ValueRead(tick, "WARMUP", None, None, 0, 0)
        if len(self.ring) >= RING:
            p = parse_window(self.ring)
            self.last_parse = p
            if p is None:
                out.status = "NO_HUD"
            else:
                out.stable_px, out.digit_px = p.stable_px, p.digit_px
                if self.bank is None:
                    out.status = "UNCLASSIFIED"
                elif glyph_dist(p.star, self.bank.star) \
                        > self.bank.theta_star \
                        or glyph_dist(p.cross, self.bank.cross) \
                        > self.bank.theta_cross:
                    out.status = "NO_HUD"
                else:
                    val, dist, ncc = self.bank.classify(p.digit,
                                                        p.med_digit)
                    out.dist = round(dist, 4)
                    out.ncc = None if ncc is None else round(ncc, 4)
                    if val is None:
                        out.status = "UNKNOWN_GLYPH"
                    else:
                        out.status, out.value = "READ", val
        self.ring.append(_crop(frame))
        if len(self.ring) > RING:
            self.ring.pop(0)
        return out


def write_read(ts, read: ValueRead, *, gated: bool,
               confidence: float) -> bool:
    """READ -> §17.1 star_count counter write; refuses anything else
    (VERIFIED requires the registered gate: §4.2 / I-T)."""
    if not gated or read.status != "READ":
        return False
    ts.set_counter("star_count", int(read.value), tier="VERIFIED",
                   provenance="starvalue-v1",
                   confidence=float(confidence), tick=read.tick)
    return True


# ---------------- offline mint + gate runner ----------------

def exclusion_windows(level: np.ndarray,
                      death: np.ndarray) -> np.ndarray:
    """E3-verbatim replay exclusions (eye.validate parity)."""
    excl = np.zeros(len(level), bool)
    for t in np.flatnonzero(np.diff(level) != 0) + 1:
        excl[max(0, t - 40):t + 40] = True
    for t in np.flatnonzero(np.diff(death) == 1) + 1:
        excl[max(0, t - 60):t + 240] = True
    return excl


def _units() -> list[tuple[str, str, Path, Path, str]]:
    """(corpus, unit, frames_dir, npz, split); split declared here,
    pre-run: p1c held = eye.HELD_TAGS units, capture s1g0 held,
    phase2 waves >= 28 held, all m2 smoke held."""
    rows = []
    for tag, boot, f, d in eye.fresh_units():
        split = "held" if tag in eye.HELD_TAGS else "train"
        rows.append(("p1c", f"{tag}-{boot}", d / boot, f, split))
    cap = REPO / "runs" / "phase1c" / "capture"
    for s, split in (("s0g0", "train"), ("s1g0", "held")):
        rows.append(("cap", f"cap-{s}", cap / f"cap-{s}",
                     cap / f"cap-cap-{s}.npz", split))
    camp = REPO / "runs" / "phase2" / "campaign"
    for f in sorted(camp.glob("b-w*.npz")):
        u = f.stem[2:]
        split = "train" if int(u[1:3]) <= 27 else "held"
        rows.append(("p2", u, camp / u, f, split))
    m2 = REPO / "runs" / "phase3" / "m2" / "smoke"
    for f in sorted(m2.glob("b-m2s-*.npz")):
        u = f.stem[2:]
        rows.append(("m2", u, m2 / u, f, "held"))
    return [r for r in rows if r[2].exists() and r[3].exists()]


def _load_truth(npz: Path):
    with np.load(npz) as z:
        return (z["level"].astype(np.int64),
                z["death"].astype(np.int64),
                z["stars"].astype(np.int64))


def _log(msg: str) -> None:
    print(f"[hudread] {msg}", flush=True)


def mint() -> int:
    """Train-split replay -> exemplar patches (truth-asserted 0) ->
    prototypes + thetas by THETA_RULE -> bank + provenance."""
    from PIL import Image
    units = [u for u in _units() if u[4] == "train"]
    _log(f"mint: {len(units)} train units")
    ex: dict[str, list[np.ndarray]] = {"star": [], "cross": [],
                                       "digit": []}
    dists: dict[str, list[float]] = {"star": [], "cross": [],
                                     "digit": []}
    patches = []
    for corpus, unit, fdir, npz, _ in units:
        level, death, stars = _load_truth(npz)
        excl = exclusion_windows(level, death)
        svr, seen, kept = StarValueRead(bank=None), 0, 0
        for jp in sorted(fdir.glob("t*.jpg")):
            t = int(jp.stem[1:])
            if t >= len(level) or level[t] not in IN_WORLD or excl[t]:
                svr.reset()
                continue
            r = svr.update(t, np.asarray(Image.open(jp)))
            if r.status != "UNCLASSIFIED":
                continue
            seen += 1
            if seen % MINT_EVERY != 1 or kept >= MINT_CAP:
                continue
            assert stars[t] == 0, f"nonzero truth at {unit} t{t}"
            p = svr.last_parse
            patches.append((p.star, p.cross, p.digit, p.med_digit))
            kept += 1
        _log(f"mint {corpus}/{unit}: windows={seen} kept={kept}")
    if len(patches) < 24:
        _log(f"MINT FAILED: only {len(patches)} exemplar windows")
        return 1
    for i, key in enumerate(("star", "cross", "digit")):
        ex[key] = [p[i] for p in patches]
    meds = [p[3] for p in patches]
    protos, p99, n_out = {}, {}, {}
    med_tmpl = consist = ncc_stats = None
    for key in ("star", "cross", "digit"):
        stack = np.stack(ex[key]).astype(np.float32)
        rough = stack.mean(axis=0) >= TEMPLATE_MIN_FRAC
        inl_mask = [glyph_dist(p, rough) < OUTLIER_DIST
                    for p in ex[key]]
        inl = [p for p, ok in zip(ex[key], inl_mask) if ok]
        n_out[key] = len(ex[key]) - len(inl)
        if len(inl) < 24:
            _log(f"MINT FAILED: {key} inliers {len(inl)}")
            return 1
        protos[key] = (np.stack(inl).astype(np.float32).mean(axis=0)
                       >= TEMPLATE_MIN_FRAC)
        dists[key] = [glyph_dist(p, protos[key]) for p in inl]
        p99[key] = float(np.percentile(dists[key], 99))
        _log(f"template {key}: px={int(protos[key].sum())} "
             f"inliers={len(inl)} outliers={n_out[key]} "
             f"p99={p99[key]:.4f}")
        if key == "digit":
            med_inl = np.stack([m for m, ok in zip(meds, inl_mask)
                                if ok])
            med_tmpl = np.median(med_inl, axis=0).astype(np.float32)
            sd = med_inl.std(axis=0)
            consist = sd < np.percentile(sd, 50)
            nccs = [_ncc(m, med_tmpl, consist) for m in med_inl]
            ncc_stats = {"min": float(np.min(nccs)),
                         "p01": float(np.percentile(nccs, 1)),
                         "p50": float(np.percentile(nccs, 50))}
            _log(f"ncc train (digit inliers): {ncc_stats} "
                 f"rho={RHO_NCC}")
    theta_digit = min(3 * p99["digit"], THETA_CAP_DIGIT)
    theta_star = min(3 * p99["star"], THETA_CAP_ANCHOR)
    theta_cross = min(3 * p99["cross"], THETA_CAP_ANCHOR)
    prov = {
        "instrument": "starvalue-v1", "module": "hudread",
        "construct": ("sv1d': crop-FIXED glyph windows + asymmetric "
                      "fragment-vs-template distance + strict-"
                      "position masked-NCC confirmatory channel "
                      "(rho .6, no shift search). Lineage: sv1a "
                      "bright-mask FAILED (scene bleed/washout), "
                      "sv1b stable-mask bbox-centered FAILED (54% "
                      "fragment-mode outliers), sv1c no-NCC FAILED "
                      "lives control 40/1109, sv1d +-1 NCC shift "
                      "leaked 11/878 — logs preserved per stage"),
        "date": time.strftime("%Y-%m-%d"),
        "config_version": C.config_version,
        "train_units": [u[1] for u in units],
        "n_exemplar_windows": len(patches),
        "n_outliers": n_out,
        "digit_classes": [0], "truth": TRUTH_NOTE,
        "theta_rule": THETA_RULE,
        "theta": {"digit": theta_digit, "star": theta_star,
                  "cross": theta_cross, "margin": MARGIN,
                  "rho_ncc": RHO_NCC},
        "train_dist_p99": p99, "ncc_train": ncc_stats,
        "spec": "v2 §10 HUD value readers; build-plan Phase-3 step 2",
    }
    bank = PrototypeBank({0: protos["digit"]}, protos["star"],
                         protos["cross"], theta_digit, theta_star,
                         theta_cross, MARGIN, prov,
                         med_templates={0: med_tmpl}, consist=consist,
                         rho=RHO_NCC)
    bank.save(BANK_PATH)
    _log(f"minted: {len(patches)} windows, p99={p99}, "
         f"theta_digit={theta_digit:.4f} -> {BANK_PATH}")
    return 0


def validate() -> int:
    """Held-split gate + controls -> starvalue-gates.json."""
    from PIL import Image
    bank = PrototypeBank.load(BANK_PATH)
    units = [u for u in _units() if u[4] == "held"]
    _log(f"validate: {len(units)} held units; bars={GATE_BARS}")
    n = {k: 0 for k in ("reads", "warmup", "nohud", "unknown", "read",
                        "misread", "nw_reads", "nw_false",
                        "ctrl_lives_n", "ctrl_lives_as0",
                        "ctrl_swap_n", "ctrl_swap_reads")}
    by_corpus: dict[str, dict] = {}
    lives_dists: list[float] = []
    for corpus, unit, fdir, npz, _ in units:
        level, death, stars = _load_truth(npz)
        excl = exclusion_windows(level, death)
        svr = StarValueRead(bank)
        lives_ring: list[np.ndarray] = []
        cb = by_corpus.setdefault(corpus, {"reads": 0, "read": 0,
                                           "misread": 0})
        valid_i = 0
        for jp in sorted(fdir.glob("t*.jpg")):
            t = int(jp.stem[1:])
            if t >= len(level) or level[t] not in IN_WORLD or excl[t]:
                svr.reset()
                lives_ring.clear()
                continue
            frame = np.asarray(Image.open(jp))
            r = svr.update(t, frame)
            n["reads"] += 1
            cb["reads"] += 1
            lives_ring.append(_crop(frame, LIVES_BOX))
            if len(lives_ring) > RING:
                lives_ring.pop(0)
            if r.status == "WARMUP":
                n["warmup"] += 1
            elif r.status == "NO_HUD":
                n["nohud"] += 1
            elif r.status == "UNKNOWN_GLYPH":
                n["unknown"] += 1
            elif r.status == "READ":
                n["read"] += 1
                cb["read"] += 1
                if r.value != stars[t]:
                    n["misread"] += 1
                    cb["misread"] += 1
                    _log(f"MISREAD {unit} t{t}: read {r.value} "
                         f"truth {stars[t]}")
            if r.status in ("READ", "UNKNOWN_GLYPH"):
                valid_i += 1
                if valid_i % CTRL_EVERY == 1:
                    p = svr.last_parse
                    # swap control: cross glyph into the digit slot
                    gh, gw = (DIGIT_WIN[0][1] - DIGIT_WIN[0][0],
                              DIGIT_WIN[1][1] - DIGIT_WIN[1][0])
                    ch, cw = p.cross.shape
                    ro, co = (ch - gh) // 2, (cw - gw) // 2
                    sw = p.cross[ro:ro + gh, co:co + gw]
                    med_sw = _medwin(p.med, CROSS_WIN)[ro:ro + gh,
                                                       co:co + gw]
                    if int(sw.sum()) >= MIN_DIGIT_PX:
                        n["ctrl_swap_n"] += 1
                        if bank.classify(sw, med_sw)[0] is not None:
                            n["ctrl_swap_reads"] += 1
                    if len(lives_ring) >= RING:
                        lmed, lstable = _stable(np.stack(lives_ring))
                        lp = _patch(lstable, LIVES_DIGIT_WIN)
                        if int(lp.sum()) >= MIN_DIGIT_PX:
                            val, dist, _ = bank.classify(
                                lp, _medwin(lmed, LIVES_DIGIT_WIN))
                            n["ctrl_lives_n"] += 1
                            lives_dists.append(dist)
                            if val == 0:
                                n["ctrl_lives_as0"] += 1
        # non-world pass: menu/title frames must never READ
        svr2 = StarValueRead(bank)
        for jp in sorted(fdir.glob("t*.jpg")):
            t = int(jp.stem[1:])
            if t >= len(level) or level[t] != 1:
                svr2.reset()
                continue
            r = svr2.update(t, np.asarray(Image.open(jp)))
            if r.status != "WARMUP":
                n["nw_reads"] += 1
                if r.status == "READ":
                    n["nw_false"] += 1
        _log(f"held {corpus}/{unit}: reads={cb['reads']} "
             f"read={cb['read']} misread={cb['misread']}")
    ring_full = n["read"] + n["unknown"] + n["nohud"]
    coverage = n["read"] / ring_full if ring_full else 0.0
    report = {
        "module": "hudread", "date": time.strftime("%Y-%m-%d"),
        "config_version": C.config_version,
        "instrument": "starvalue-v1",
        "n_held_units": len(units),
        "SV_operating_point": {
            "ring": RING, "bright": BRIGHT, "std": STD_STABLE,
            "dark": DARK, "stable_bounds": [STABLE_MIN, STABLE_MAX],
            "windows": {"star": STAR_WIN, "cross": CROSS_WIN,
                        "digit": DIGIT_WIN,
                        "lives_ctrl": LIVES_DIGIT_WIN},
            "min_px": [MIN_STAR_PX, MIN_CROSS_PX, MIN_DIGIT_PX],
            "template_min_frac": TEMPLATE_MIN_FRAC,
            "outlier_fence": OUTLIER_DIST,
            "align_shift": ALIGN_SHIFT,
            "theta_digit": bank.theta_digit,
            "theta_star": bank.theta_star,
            "theta_cross": bank.theta_cross, "margin": bank.margin,
            "rho_ncc": bank.rho, "ncc_shift": NCC_SHIFT,
            "theta_rule": THETA_RULE},
        "SV_held_reads": n["reads"], "SV_held_warmup": n["warmup"],
        "SV_held_ring_full": ring_full,
        "SV_held_read": n["read"], "SV_held_unknown": n["unknown"],
        "SV_held_nohud": n["nohud"],
        "SV_held_misreads": n["misread"],
        "SV_held_coverage": round(coverage, 4),
        "SV_by_corpus": by_corpus,
        "SV_nonworld_reads": n["nw_reads"],
        "SV_nonworld_false_reads": n["nw_false"],
        "SV_ctrl_livesdigit_n": n["ctrl_lives_n"],
        "SV_ctrl_livesdigit_as0": n["ctrl_lives_as0"],
        "SV_ctrl_livesdigit_dist_min":
            (round(min(lives_dists), 4) if lives_dists else None),
        "SV_ctrl_swap_n": n["ctrl_swap_n"],
        "SV_ctrl_swap_reads": n["ctrl_swap_reads"],
        "gated_values": [0], "truth_note": TRUTH_NOTE,
        "gated_scope": ("ZERO-CLASS SELECTIVE ACCURACY ONLY (audit "
                        "restatement D21-F3): the structural "
                        "guarantee is no-value-outside-the-bank; an "
                        "unseen positive digit CAN alias to the "
                        "minted 0 — bounded only empirically by the "
                        "controls and the lives-band digit gate"),
        "unmeasured": ("digits 1-9 and multi-digit layouts have no "
                       "star-band exemplar: positive-value behavior "
                       "NOT-RUNNABLE for the star band; mandatory "
                       "re-confirmation on the slice's first "
                       "nonzero-star boot before any VERIFIED read "
                       "at value >= 1"),
        "bars": GATE_BARS,
        "verdicts": {
            "SV_READ0": bool(n["misread"] == GATE_BARS["SV_misreads"]),
            "SV_COVERAGE": bool(coverage >= GATE_BARS["SV_coverage"]),
            "SV_NOHUD": bool(n["nw_false"]
                             == GATE_BARS["SV_nohud_reads"]),
            "SV_CTRL_LIVESDIGIT": bool(
                n["ctrl_lives_as0"]
                == GATE_BARS["SV_ctrl_livesdigit_as0"]
                and n["ctrl_lives_n"] > 0),
            "SV_CTRL_SWAP": bool(
                n["ctrl_swap_reads"]
                == GATE_BARS["SV_ctrl_swap_reads"]
                and n["ctrl_swap_n"] > 0),
        },
    }
    report["all_pass"] = all(report["verdicts"].values())
    M3.mkdir(parents=True, exist_ok=True)
    from options import write_gate_report
    vpath = write_gate_report(GATES_PATH, report)
    _log(f"gate: {json.dumps(report['verdicts'])} "
         f"all_pass={report['all_pass']} -> {vpath}")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    if "--mint" in sys.argv:
        sys.exit(mint())
    if "--validate" in sys.argv:
        sys.exit(validate())
    print(__doc__)
    sys.exit(2)
