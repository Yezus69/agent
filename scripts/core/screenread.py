"""screenread.py — M3/3b: screen classifier over the slice enum (SR1).

CONTRACT (spec v2 §10 screen classifier; §4.2 screen belief field;
build-plan Phase-3 step 2; ledger item 3b):
- SR1 is a multinomial logistic head on the pooled DINO feat (384-d,
  the per-tick channel already banked in every corpus npz — one
  encoder forward serves all instruments, I-C) over the ACTIVE
  subset of taskstate.SCREENS. SAVE_PROMPT and GAME_OVER are MASKED
  classes: zero exemplars exist in any recorded corpus (measured
  2026-08-08: no save prompt was ever shown — no star was ever
  collected; game-over was never reached — one 4-death boot
  w32s0g0, zero flips-to-title). The head structurally cannot emit
  a masked class (no output unit); first-occurrence minting mirrors
  the D15b re-confirmation law.
- LABELS are MECHANICAL derivations from ring-2 telemetry (level,
  death) + recorded controls + the DETERMINISTIC prologue (menu
  escape is measured deterministic; in-world t=612 on 6/6 m2
  boots), with measured per-generation constants and buffers.
  Phase-2/m2-generation prologue (measured 2026-08-08 on keyframes,
  w00s0g0 + flip parity w19s0g0): boot-black to ~t12, title/Mario-
  head t16-t68 (keyframe luma ~49-56), file select from ~t80 (luma
  ~141.8 stable) to the 1->16 flip (t426), flyby cutscene ~200
  ticks after the file click. TITLE/FILE_SELECT are labeled ONLY on
  boots passing the per-boot luma assertion (t40 keyframe < 100 AND
  t80 keyframe > 120); failing boots contribute no menu labels
  (counted). CUTSCENE/WORLD label rules are generation-independent
  (anchored on the 1->16 flip).
- PROVISIONAL classes (the work order's G3-PAINT-pattern rule):
  ACT_SELECT and DIALOG label windows come from the 6 incidental
  painting entries via measured luma signatures (act-select white
  overlay mean >= 200 within [flip-8, flip+40]; first-entry Lakitu
  dialog signature mean in [90,130] AND box-region <= 85 AND
  mean-box >= 20 within [flip+20, flip+110]; windows verified
  visually on w19s0g0/w25s1g0 2026-08-08/09). All ACT_SELECT/DIALOG
  rows and reports are pre_gate; MANDATORY re-confirmation on the
  slice's own first fresh entries before any G3-STAR-window boot
  counts (work-order law). Known label noise (recorded): unmarked
  in-world dialogs (interior Bowser lines, sign reads) contaminate
  WORLD at an unknown low rate; the DIALOG class in v0 is the
  first-entry message family only.
- Abstention: max-softmax below tau -> UNKNOWN (the screen belief
  field stays under §4.2 diffusion; readers never write garbage).

PRE-REGISTERED GATE (bars written before the held run; §13.4a):
  SR-PREC   per-class held precision vs derived truth >= 0.98 for
            {TITLE, FILE_SELECT, CUTSCENE, WORLD}, n >= 500 held
            rows per class (below n -> that class NOT-RUNNABLE).
            AUDIT REPAIR (2026-08-09, D21-F4; bars NEVER moved):
            r1's "precision" was correct-among-named CONDITIONED
            ON THE TRUTH CLASS — recall-among-named, not
            precision. r2 fixed the statistic (score_screen_gate,
            pure, golden-tested) but inherited the WORLD
            2000/unit sampling cap in its denominator. r3 (the
            OPERATIVE run) pools over ALL labeled held rows:
            TITLE .9262 and CUTSCENE .9340 FAIL the .98 bar —
            WORLD-truth false positives concentrate in the
            heavily-downsampled high-WORLD units the cap hid;
            FILE_SELECT .9944 and WORLD .99999 PASS. Provisional
            ACT_SELECT .173 / DIALOG .247. THE 3b GATE DOES NOT
            PASS AS A WHOLE: 2 of 4 gated classes fail, and the
            TITLE<->fade / WORLD-leak confusion the D16g watch
            item flagged is the measured cause.
  SR-COVER  per-class held coverage (non-abstained fraction on the
            class's truth rows) >= 0.80 for the four gated classes.
  SR-PROVISIONAL (pre_gate, NO gate-bearing claim): ACT_SELECT /
            DIALOG precision+recall reported on the held entries
            (entry split declared below: held = w42s0g0, w54s0g0).
  SR-MASKED structural: the head has no SAVE_PROMPT/GAME_OVER
            output unit (golden-tested, not a measured gate).
Train/held split: IDENTICAL to 3a (hudread._units()); c1 corpus not
used in v0 (its feats lack a measured prologue and add only WORLD
mass; recorded).

Run: .venv/Scripts/python.exe scripts/core/screenread.py --train
     .venv/Scripts/python.exe scripts/core/screenread.py --validate
Artifacts: runs/phase3/m3/{screen-head-v1.npz(+.provenance.json),
           screen-provisional-windows.json, screen-gates.json}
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

import hudread  # noqa: E402  (shared unit table + exclusions; 3a split)
from p1config import CONFIG as C  # noqa: E402
from taskstate import SCREENS  # noqa: E402

M3 = REPO / "runs" / "phase3" / "m3"
HEAD_PATH = M3 / "screen-head-v1.npz"
WINDOWS_PATH = M3 / "screen-provisional-windows.json"
GATES_PATH = M3 / "screen-gates.json"

ACTIVE = ("TITLE", "FILE_SELECT", "WORLD", "ACT_SELECT", "DIALOG",
          "CUTSCENE")
MASKED = ("SAVE_PROMPT", "GAME_OVER")
assert set(ACTIVE) | set(MASKED) == set(SCREENS)   # enum consistency
GATED = ("TITLE", "FILE_SELECT", "WORLD", "CUTSCENE")
PROVISIONAL = ("ACT_SELECT", "DIALOG")
IDX = {c: i for i, c in enumerate(ACTIVE)}

# measured label constants (docstring records provenance; frozen with
# the gate per §13.4a)
TITLE_WIN = (16, 68)
FS_START, FS_END_BUF = 84, 12
MENU_ASSERT = ((40, 100.0, "lt"), (80, 120.0, "gt"))
CUT_CORE = (8, 172)
WORLD_START = 260
IN_WORLD = (6, 16, 26, 9)
ACT_WIN, ACT_WHITE = (-8, 40), 200.0
DLG_WIN, DLG_MEAN, DLG_BOX, DLG_DELTA = (20, 110), (90.0, 130.0), \
    85.0, 20.0
DLG_BOX_REGION = (35, 115, 30, 160)     # y0,y1,x0,x1 at 320x240
WIN_PAD = 6
# entry split is INHERITED from the 3a unit split (waves >= 28 held):
# train entries w19s0g0/w25s1g0; held entries w34/w39/w42/w54 s0g0.
ROWS_PER_UNIT = {"WORLD": 2000}         # per-unit sample cap (memory;
#                                         sampled denominators recorded)
TAU_RULE = ("tau = min(0.95, p05 of the correct-class softmax on "
            "train rows over the gated classes); registered pre-run")
GATE_BARS = {"SR_prec": 0.98, "SR_cover": 0.80, "SR_min_n": 500}
CAP_PER_CLASS = 30000
SEED = 20260809


def _kf_luma(fdir: Path, t: int):
    from PIL import Image
    p = fdir / f"t{t:05d}.jpg"
    if not p.exists():
        return None
    a = np.asarray(Image.open(p).convert("L"), dtype=np.float32)
    y0, y1, x0, x1 = DLG_BOX_REGION
    return float(a.mean()), float(a[y0:y1, x0:x1].mean())


def menu_assert_ok(fdir: Path) -> bool:
    for t, thr, op in MENU_ASSERT:
        v = _kf_luma(fdir, t)
        if v is None:
            return False
        if op == "lt" and not v[0] < thr:
            return False
        if op == "gt" and not v[0] > thr:
            return False
    return True


def entry_windows(fdir: Path, level: np.ndarray) -> list[dict]:
    """Measured provisional windows for one boot's 6->9 entries."""
    out = []
    flips = np.flatnonzero((np.diff(level) != 0) & (level[1:] == 9)) + 1
    for t in flips:
        if level[t - 1] != 6:
            continue
        acts, dlgs = [], []
        k0 = (t + ACT_WIN[0]) - (t + ACT_WIN[0]) % 20
        for k in range(k0, t + DLG_WIN[1] + 20, 20):
            v = _kf_luma(fdir, k)
            if v is None:
                continue
            mean, box = v
            dt = k - t
            if ACT_WIN[0] <= dt <= ACT_WIN[1] and mean >= ACT_WHITE:
                acts.append(k)
            if DLG_WIN[0] <= dt <= DLG_WIN[1] \
                    and DLG_MEAN[0] <= mean <= DLG_MEAN[1] \
                    and box <= DLG_BOX and mean - box >= DLG_DELTA:
                dlgs.append(k)
        row = {"flip": int(t)}
        if acts:
            row["act"] = [max(int(t) + 2, min(acts)), max(acts) + 4]
        if dlgs:
            row["dialog"] = [min(dlgs) - WIN_PAD, max(dlgs) + WIN_PAD]
        out.append(row)
    return out


def derive_labels(corpus: str, unit: str, fdir: Path, level, death,
                  windows: list[dict] | None) -> np.ndarray:
    """Per-tick int8 label array (index into ACTIVE, -1 unlabeled)."""
    lab = np.full(len(level), -1, np.int8)
    excl = hudread.exclusion_windows(level, death)
    flips16 = np.flatnonzero((np.diff(level) != 0)
                             & (level[1:] == 16)) + 1
    first16 = int(flips16[0]) if len(flips16) else None
    if first16 is not None:
        a, b = first16 + CUT_CORE[0], first16 + CUT_CORE[1]
        lab[a:b] = IDX["CUTSCENE"]
        world_from = first16 + WORLD_START
        m = np.zeros(len(level), bool)
        m[world_from:] = True
        m &= np.isin(level, IN_WORLD) & ~excl
        lab[m] = IDX["WORLD"]
    if corpus in ("p2", "m2") and first16 is not None \
            and menu_assert_ok(fdir):
        lab[TITLE_WIN[0]:TITLE_WIN[1]] = IDX["TITLE"]
        lab[FS_START:max(FS_START, first16 - FS_END_BUF)] = \
            IDX["FILE_SELECT"]
    for w in windows or []:
        if "act" in w:
            lab[w["act"][0]:w["act"][1]] = IDX["ACT_SELECT"]
        if "dialog" in w:
            lab[w["dialog"][0]:w["dialog"][1]] = IDX["DIALOG"]
    return lab


class ScreenHead:
    """SR1: z-scored 384 -> len(ACTIVE) logistic; masked classes
    have NO output unit (SR-MASKED is structural)."""

    def __init__(self, W, b, mu, sd, tau, classes=ACTIVE):
        self.W, self.b, self.mu, self.sd = W, b, mu, sd
        self.tau, self.classes = float(tau), tuple(classes)
        assert not (set(self.classes) & set(MASKED))

    def predict(self, feat: np.ndarray):
        """feat (N,384) -> list of (name|None, prob). None = abstain
        (UNKNOWN screen; belief left to §4.2 diffusion)."""
        z = (feat.astype(np.float32) - self.mu) / self.sd
        s = z @ self.W + self.b
        s = s - s.max(axis=1, keepdims=True)
        e = np.exp(s)
        p = e / e.sum(axis=1, keepdims=True)
        out = []
        for row in p:
            i = int(row.argmax())
            out.append((self.classes[i] if row[i] >= self.tau
                        else None, float(row[i])))
        return out

    def save(self, path: Path, provenance: dict) -> None:
        from options import refuse_existing
        refuse_existing(path, "learned artifact (screen head)")
        refuse_existing(str(path) + ".provenance.json",
                        "learned-artifact sidecar")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, W=self.W, b=self.b, mu=self.mu, sd=self.sd,
                 tau=np.array([self.tau]),
                 classes=np.array(self.classes))
        with open(str(path) + ".provenance.json", "w") as f:
            json.dump(provenance, f, indent=1)

    @classmethod
    def load(cls, path: Path) -> "ScreenHead":
        z = np.load(path)
        return cls(z["W"], z["b"], z["mu"], z["sd"],
                   float(z["tau"][0]),
                   tuple(str(x) for x in z["classes"]))


def _log(msg: str) -> None:
    print(f"[screenread] {msg}", flush=True)


def _load_feat(npz: Path) -> np.ndarray:
    with np.load(npz) as z:
        return z["feat"].astype(np.float32)


def _collect(split: str):
    """-> per-class lists of feat rows + counts, using the 3a unit
    table (c1 not in it; v0 scope)."""
    units = [u for u in hudread._units() if u[4] == split]
    wins_all = {}
    if WINDOWS_PATH.exists():
        wins_all = {k: v for k, v in
                    json.load(open(WINDOWS_PATH))["units"].items()}
    rows = {c: [] for c in ACTIVE}
    counts = {c: 0 for c in ACTIVE}
    sampled = {c: 0 for c in ACTIVE}
    menu_skipped = []
    for ui, (corpus, unit, fdir, npz, _) in enumerate(units):
        level, death, _ = hudread._load_truth(npz)
        wins = wins_all.get(unit)
        lab = derive_labels(corpus, unit, fdir, level, death, wins)
        if corpus in ("p2", "m2") and IDX["TITLE"] not in lab:
            menu_skipped.append(unit)
        feat = None
        rng = np.random.default_rng([SEED, ui])
        for ci, cname in enumerate(ACTIVE):
            idx = np.flatnonzero(lab == ci)
            counts[cname] += len(idx)
            cap = ROWS_PER_UNIT.get(cname)
            if cap and len(idx) > cap:
                idx = np.sort(rng.choice(idx, cap, replace=False))
            sampled[cname] += len(idx)
            if len(idx):
                if feat is None:
                    feat = _load_feat(npz)
                rows[cname].append(feat[idx])
    for c in ACTIVE:
        rows[c] = (np.concatenate(rows[c]) if rows[c]
                   else np.zeros((0, 384), np.float32))
    return rows, {"label_ticks": counts, "sampled": sampled}, \
        menu_skipped


def mint_windows() -> int:
    """Measure + persist the provisional entry windows (6 boots)."""
    units = {u[1]: u for u in hudread._units()}
    out = {}
    for unit in ("w19s0g0", "w25s1g0", "w34s0g0", "w39s0g0",
                 "w42s0g0", "w54s0g0"):
        corpus, uid, fdir, npz, split = units[unit]
        level, death, _ = hudread._load_truth(npz)
        out[uid] = entry_windows(fdir, level)
        _log(f"windows {uid}: {out[uid]}")
    M3.mkdir(parents=True, exist_ok=True)
    with open(WINDOWS_PATH, "w") as f:
        json.dump({"date": time.strftime("%Y-%m-%d"),
                   "provenance": ("measured luma signatures, "
                                  "visually verified w19s0g0/"
                                  "w25s1g0 (module docstring); "
                                  "pre_gate provisional per the "
                                  "work-order rule"),
                   "entry_split": ("inherited from the 3a unit "
                                   "split: train w19s0g0/w25s1g0; "
                                   "held w34/w39/w42/w54 s0g0"),
                   "units": out}, f, indent=1)
    _log(f"-> {WINDOWS_PATH}")
    return 0


def train() -> int:
    import torch
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    rows, info, menu_skipped = _collect("train")
    _log(f"train rows/class: { {c: len(rows[c]) for c in ACTIVE} } "
         f"(info {info}; menu-assert skipped {menu_skipped})")
    X, Y = [], []
    for ci, c in enumerate(ACTIVE):
        r = rows[c]
        if len(r) > CAP_PER_CLASS:
            r = r[rng.choice(len(r), CAP_PER_CLASS, replace=False)]
        X.append(r)
        Y.append(np.full(len(r), ci))
    X = np.concatenate(X)
    Y = np.concatenate(Y)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xz = torch.tensor((X - mu) / sd)
    Yt = torch.tensor(Y)
    n_cls = np.bincount(Y, minlength=len(ACTIVE)).astype(np.float32)
    wt = torch.tensor((n_cls.sum() / np.maximum(n_cls, 1.0))
                      / len(ACTIVE))
    W = torch.zeros(384, len(ACTIVE), requires_grad=True)
    b = torch.zeros(len(ACTIVE), requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.05)
    for step in range(400):
        loss = torch.nn.functional.cross_entropy(Xz @ W + b, Yt,
                                                 weight=wt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    _log(f"train CE {float(loss):.4f} on {len(Y)} rows")
    with torch.no_grad():
        p = torch.softmax(Xz @ W + b, dim=1).numpy()
    correct = p[np.arange(len(Y)), Y]
    taus = [float(np.percentile(correct[Y == IDX[c]], 5))
            for c in GATED]
    tau = min(0.95, min(taus))
    head = ScreenHead(W.detach().numpy(), b.detach().numpy(),
                      mu, sd, tau)
    prov = {
        "instrument": "screenread-v1", "module": "screenread",
        "date": time.strftime("%Y-%m-%d"),
        "config_version": C.config_version,
        "classes": ACTIVE, "masked": MASKED,
        "train_rows": {c: int((Y == IDX[c]).sum()) for c in ACTIVE},
        "label_info": info, "menu_assert_skipped": menu_skipped,
        "tau_rule": TAU_RULE, "tau": tau,
        "tau_p05_per_gated": dict(zip(GATED, taus)),
        "seed": SEED, "cap_per_class": CAP_PER_CLASS,
        "spec": "v2 §10 screen classifier; build-plan Phase-3 "
                "step 2; provisional rule for ACT_SELECT/DIALOG",
    }
    head.save(HEAD_PATH, prov)
    _log(f"tau={tau:.4f} (per-gated p05 {dict(zip(GATED, taus))}) "
         f"-> {HEAD_PATH}")
    return 0


def score_screen_gate(preds_by_truth: dict[str, list[str | None]],
                      bars: dict, gated: tuple = GATED,
                      masked: tuple = ()) -> dict:
    """PURE gate scorer (binding rule S16-a: golden-tested on
    known-answer fixtures BEFORE any gate run; audit repair D21-F4).

    preds_by_truth: truth class -> predicted name (None = abstain)
    for every collected held row of that truth class.

    PRECISION (the gate statistic, corrected): precision[c] =
    TP / ALL predictions naming c, pooled over every collected row
    of every truth class. The r1 scorer conditioned on the truth
    class and scored correct-among-named — that is per-class
    RECALL-among-named, reported here under its honest name.
    all_pass aggregates RUNNABLE verdicts only (binding rule
    S16-b); NOT-RUNNABLE classes are listed beside it."""
    classes = sorted(preds_by_truth)
    named_of = {c: 0 for c in classes}   # predictions naming c
    tp = {c: 0 for c in classes}
    per, conf = {}, {}
    for c in classes:
        preds = preds_by_truth[c]
        mix = {}
        for p in preds:
            if p is None:
                continue
            named_of[p] = named_of.get(p, 0) + 1
            if p == c:
                tp[c] += 1
            else:
                mix[p] = mix.get(p, 0) + 1
        conf[c] = mix
        n = len(preds)
        n_named = sum(1 for p in preds if p is not None)
        per[c] = {"n": n, "n_named_on_truth_rows": n_named,
                  "n_correct": tp[c],
                  "recall_among_named": (tp[c] / n_named
                                         if n_named else None),
                  "coverage": (n_named / n) if n else None}
    for c in classes:
        per[c]["n_predictions_of_class"] = named_of.get(c, 0)
        per[c]["precision"] = (tp[c] / named_of[c]
                               if named_of.get(c) else None)
    verdicts = {}
    for c in gated:
        m = per.get(c, {"n": 0})
        if m["n"] < bars["SR_min_n"]:
            verdicts[f"SR_{c}"] = "NOT-RUNNABLE"
            continue
        verdicts[f"SR_{c}"] = bool(
            m["precision"] is not None
            and m["precision"] >= bars["SR_prec"]
            and m["coverage"] is not None
            and m["coverage"] >= bars["SR_cover"])
    runnable = {k: v for k, v in verdicts.items()
                if v != "NOT-RUNNABLE"}
    # rule 7: masked classes (no output unit, zero exemplars) are
    # NOT-RUNNABLE and must appear in the machine-readable list
    # (the r3 artifact shipped not_runnable=[] against the rule —
    # D22 R3b; repaired here at the scorer)
    return {"per_class": per, "confusions_of_named": conf,
            "verdicts": verdicts,
            "all_pass": bool(runnable and all(runnable.values())),
            "not_runnable": [k for k, v in verdicts.items()
                             if v == "NOT-RUNNABLE"]
            + [f"SR_{c} (masked class — zero exemplars, no "
               f"output unit; D16b)" for c in masked]}


def validate() -> int:
    """FULL-POOL held gate (r3; audit re-audit finding, D21-F4
    addendum): the r2 run pooled precision over the COLLECTED rows
    — inheriting the WORLD 2000/unit training-side sampling cap —
    and the cap suppressed WORLD-truth false-positive leaks
    super-proportionally (~30x vs the 4.8x average sampling
    factor), flipping TITLE/CUTSCENE from FAIL to PASS. r3 streams
    EVERY labeled held row per unit (no cap anywhere on the
    validation side); the pre-registered bars are unchanged."""
    head = ScreenHead.load(HEAD_PATH)
    units = [u for u in hudread._units() if u[4] == "held"]
    wins_all = {}
    if WINDOWS_PATH.exists():
        wins_all = {k: v for k, v in
                    json.load(open(WINDOWS_PATH))["units"].items()}
    preds_by_truth: dict[str, list] = {c: [] for c in ACTIVE}
    menu_skipped = []
    for corpus, unit, fdir, npz, _ in units:
        level, death, _ = hudread._load_truth(npz)
        lab = derive_labels(corpus, unit, fdir, level, death,
                            wins_all.get(unit))
        if corpus in ("p2", "m2") and IDX["TITLE"] not in lab:
            menu_skipped.append(unit)
        feat = None
        for ci, cname in enumerate(ACTIVE):
            idx = np.flatnonzero(lab == ci)
            if not len(idx):
                continue
            if feat is None:
                feat = _load_feat(npz)
            preds_by_truth[cname].extend(
                x[0] for x in head.predict(feat[idx]))
    _log(f"held FULL-POOL rows/class: "
         f"{ {c: len(preds_by_truth[c]) for c in ACTIVE} }")
    scored = score_screen_gate(preds_by_truth, GATE_BARS,
                               masked=MASKED)
    report = {
        "module": "screenread", "date": time.strftime("%Y-%m-%d"),
        "config_version": C.config_version,
        "instrument": "screenread-v1",
        "revision": 3,
        "amends": ("screen-gates-r2-sampled-pool.json — r2 fixed "
                   "the r1 recall-as-precision defect but pooled "
                   "over the COLLECTED rows (WORLD capped "
                   "2000/unit), which suppressed WORLD-truth "
                   "false-positive leaks ~30x and flipped "
                   "TITLE/CUTSCENE to PASS; r3 pools over ALL "
                   "labeled held rows (adversarial re-audit "
                   "finding, 2026-08-09, D21-F4 addendum). r1 = "
                   "screen-gates-r1-defective-precision.json"),
        "classes": ACTIVE, "masked_classes": MASKED,
        "tau": head.tau, "tau_rule": TAU_RULE,
        "denominator_note": ("pooled over ALL labeled held rows — "
                             "no sampling anywhere on the "
                             "validation side"),
        "menu_assert_skipped_held": menu_skipped,
        **scored,
        "provisional_note": ("ACT_SELECT/DIALOG rows are pre_gate "
                             "(work-order provisional rule); their "
                             "full-pool precisions are VERY LOW "
                             "(TITLE-fade + WORLD confusions land "
                             "in these thin classes); "
                             "re-confirmation on the slice's own "
                             "first fresh entries is MANDATORY and "
                             "these classes carry NO usable-now "
                             "claim"),
        "masked_note": ("SAVE_PROMPT/GAME_OVER have zero corpus "
                        "exemplars; no output unit exists; "
                        "first-occurrence minting per D15b pattern; "
                        "NOT-RUNNABLE — never counted in all_pass"),
        "bars": GATE_BARS,
    }
    from options import write_gate_report
    vpath = write_gate_report(GATES_PATH, report)
    _log(f"gate: {report['verdicts']} "
         f"all_pass={report['all_pass']} -> {vpath}")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    if "--windows" in sys.argv:
        sys.exit(mint_windows())
    if "--train" in sys.argv:
        sys.exit(train())
    if "--validate" in sys.argv:
        sys.exit(validate())
    print(__doc__)
    sys.exit(2)
