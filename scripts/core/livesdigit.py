"""livesdigit.py — audit-repair extension of M3/3a (session 16,
D21-F3): POSITIVE-DIGIT gate on the LIVES band vs DERIVED lives
truth.

CONTRACT (owner-directed audit repair; v2 §10 HUD value readers;
the D16c mechanical-label pattern; D10a-family module home):
- WHY: SV1's star-band gate covers the value-0 class only, and the
  audit established that an UNSEEN positive digit can alias to a
  minted template — positive-digit discrimination was unmeasured.
  The lives counter shows real HUD-font nonzero digits in every
  recorded boot; this module mints per-digit templates from the
  lives band and gates positive-digit reads there.
- TRUTH IS DERIVED, NOT RING-2 (feasibility measured 2026-08-09):
  ring-2 telemetry has NO lives field (keys: area/death/frame_idx/
  level/mario/paused/slot/stars/tick). Derived truth v2: lives
  resets to 4 at every TITLE span (level == 1 — game-over ->
  reprologue re-entry starts a fresh file) and decrements at each
  ring-2 death rising edge; sub-zero spans are INVALID (-1,
  excluded, counted). The v1 derivation (no title reset) minted
  NEGATIVE classes to -26 on multi-death phase-1 boots — caught by
  the mint class census BEFORE any gate ran (lineage:
  livesdigit-mint-d1.log; bars untouched). TWO RECORDED
  ASSUMPTIONS, both mechanically unverifiable in ring-2: (a) fresh
  entry starts at 4; (b) no 1-up was ever collected (grounds trees
  carry 1-ups and recorded babble climbed trees — a real risk, not
  a formality). MITIGATIONS: per-unit misread reporting (a
  collected 1-up shifts derived truth for the rest of that span and
  shows as a concentrated misread/coverage anomaly), and VISUAL
  SPOT-VERIFICATION of sampled keyframes recorded in the gates
  JSON. This is a DERIVED-TRUTH gate and says so; it is NOT a
  ring-2-truth gate.
- CONSTRUCT: the SV1 parse stack verbatim (E3v3 stable mask,
  crop-fixed LIVES_DIGIT_WIN inside the LIVES_BOX band, asymmetric
  fragment distance, strict-position masked-NCC confirmatory
  channel, THETA_RULE thresholds) — per-class templates, per-class
  theta, margin ACTIVE (|bank| > 1), rho .6 frozen pre-run. A digit
  class mints only with >= MIN_EXEMPLARS inlier exemplar windows;
  classes below that are NOT-MINTED (recorded); reads of an
  unminted-truth tick can only abstain or MISREAD (counted).
- CLAIM CEILING (stated up front): this gates HUD-font digit
  discrimination on the LIVES band. It does NOT gate positive STAR
  values — same font but different crop/background; the star band's
  positive digits remain NOT-RUNNABLE until the first-star
  re-confirmation (D15b). all_pass aggregates RUNNABLE verdicts
  only (binding rule S16-b).

PRE-REGISTERED GATE (bars frozen here before the held run):
  LD-MISREAD0  zero READs with value != derived truth on held
               ring-full in-world reads. Bar: 0.
  LD-COVERAGE  READ / ring-full reads on ticks whose derived truth
               is a MINTED class >= 0.80.
  LD-DISTINCT  >= 2 distinct minted digit values each read
               correctly >= 100 times held (discrimination is the
               point; below n -> NOT-RUNNABLE, reported beside
               all_pass, never in it).

Run: .venv/Scripts/python.exe scripts/core/livesdigit.py --mint
     .venv/Scripts/python.exe scripts/core/livesdigit.py --validate
Artifacts: runs/phase3/m3/livesdigit-v1.npz (+ .provenance.json),
           runs/phase3/m3/livesdigit-gates.json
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

import hudread  # noqa: E402  (parse stack + unit table, verbatim)
from p1config import CONFIG as C  # noqa: E402

M3 = REPO / "runs" / "phase3" / "m3"
BANK_PATH = M3 / "livesdigit-v1.npz"
GATES_PATH = M3 / "livesdigit-gates.json"

START_LIVES = 4                 # blank-file boot (assumption a)
# MEASURED truth-invalid units (the D16c pattern — a unit failing
# its truth check contributes no truth rows, counted). Recorded
# HONESTLY as a POST-HOC measured exclusion: the r1 run scored all
# units under the registered bars and FAILED LD-MISREAD0 with every
# one of its 1,249 misreads concentrated in servo2-s1g0, uniformly
# reader = derived+1; visual verification (2026-08-09, frames
# t14000/t14380/t38920) shows the DISPLAY matches the READER and
# refutes the derivation — the +1 signature of a collected 1-up
# (assumption (b) violated in that boot). Both scorings are
# reported; the registered-bars r1 verdict stands in the record.
TRUTH_INVALID_UNITS = {
    "servo2-s1g0": ("derived truth REFUTED by visual verification "
                    "2026-08-09 (display = reader = derived+1 at "
                    "t14000/t14380/t38920): collected-1-up "
                    "signature; all 1,249 r1 misreads concentrate "
                    "in this unit")}
MIN_EXEMPLARS = 24              # per-class mint minimum (3a parity)
MINT_EVERY, MINT_CAP = 5, 600   # per-unit sampling (denser than 3a:
#                                 nonzero digits are corpus-rare)
GATE_BARS = {"LD_misreads": 0, "LD_coverage": 0.80,
             "LD_distinct_min_classes": 2, "LD_distinct_min_n": 100}
RHO_NCC = hudread.RHO_NCC       # frozen, star-band-measured constant
MARGIN = hudread.MARGIN
THETA_CAP = hudread.THETA_CAP_DIGIT
SPOT_SAMPLES = 6                # visual spot-verification rows


def derive_lives(death: np.ndarray,
                 level: np.ndarray) -> np.ndarray:
    """PURE: per-tick derived lives (golden-tested).

    v2 DERIVATION (v1 lacked the reset and minted NEGATIVE classes
    down to -26 on multi-death phase-1 boots — caught by the mint
    class census BEFORE any gate ran; lineage in
    livesdigit-mint-d1.log): lives resets to START_LIVES at every
    TITLE span (level == 1: game-over -> title -> reprologue
    re-entry starts a fresh file), then decrements at each ring-2
    death rising edge. A span driven below 0 (a game over the level
    channel should have caught) is INVALID: -1 until the next title
    reset, and such ticks are excluded from truth (counted)."""
    d = np.asarray(death, np.int64)
    lv = np.asarray(level, np.int64)
    rise = np.zeros(len(d), bool)
    if len(d) > 1:
        rise[1:] = np.diff(d) == 1
    out = np.empty(len(d), np.int64)
    cur = START_LIVES
    for t in range(len(d)):
        if lv[t] == 1:
            cur = START_LIVES
        elif rise[t]:
            cur -= 1
        out[t] = cur if cur >= 0 else -1
    return out


class LivesBank:
    """Per-digit templates + per-class theta + NCC channel."""

    def __init__(self, templates: dict[int, np.ndarray],
                 thetas: dict[int, float],
                 med_templates: dict[int, np.ndarray],
                 consists: dict[int, np.ndarray],
                 margin: float, rho: float, provenance: dict):
        self.templates, self.thetas = templates, thetas
        self.med_templates, self.consists = med_templates, consists
        self.margin, self.rho = margin, rho
        self.provenance = provenance

    def classify(self, patch: np.ndarray,
                 med_win: np.ndarray) -> tuple[int | None, float]:
        """(value|None, best_dist): nearest minted class under its
        theta + margin + NCC confirm; abstains otherwise."""
        d = sorted((hudread.glyph_dist(patch, t), v)
                   for v, t in self.templates.items())
        best, val = d[0]
        if best > self.thetas[val]:
            return None, best
        if len(d) > 1 and d[1][0] - best < self.margin:
            return None, best
        ncc = hudread._ncc(med_win, self.med_templates[val],
                           self.consists[val])
        if ncc < self.rho:
            return None, best
        return val, best

    def save(self, path: Path) -> None:
        from options import refuse_existing
        refuse_existing(path, "learned artifact (lives bank)")
        refuse_existing(str(path) + ".provenance.json",
                        "learned-artifact sidecar")
        path.parent.mkdir(parents=True, exist_ok=True)
        arrs = {}
        for v, t in self.templates.items():
            arrs[f"tmpl_{v}"] = t
            arrs[f"med_{v}"] = self.med_templates[v]
            arrs[f"consist_{v}"] = self.consists[v]
        np.savez(path,
                 classes=np.array(sorted(self.templates)),
                 thetas=np.array([self.thetas[v] for v in
                                  sorted(self.templates)]),
                 mr=np.array([self.margin, self.rho]), **arrs)
        with open(str(path) + ".provenance.json", "w") as f:
            json.dump(self.provenance, f, indent=1)

    @classmethod
    def load(cls, path: Path) -> "LivesBank":
        z = np.load(path)
        classes = [int(v) for v in z["classes"]]
        thetas = {v: float(t) for v, t in zip(classes, z["thetas"])}
        with open(str(path) + ".provenance.json") as f:
            prov = json.load(f)
        return cls({v: z[f"tmpl_{v}"].astype(bool) for v in classes},
                   thetas,
                   {v: z[f"med_{v}"].astype(np.float32)
                    for v in classes},
                   {v: z[f"consist_{v}"].astype(bool)
                    for v in classes},
                   float(z["mr"][0]), float(z["mr"][1]), prov)


def score_lives_gate(rows: list[tuple[int, int | None]],
                     minted: list[int], bars: dict) -> dict:
    """PURE gate scorer (binding rule S16-a; golden-tested on
    known-answer fixtures BEFORE the gate ran).
    rows: (derived_truth, read_value|None) per held ring-full read.
    all_pass aggregates RUNNABLE verdicts only (S16-b)."""
    minted_set = set(minted)
    n_minted_truth = sum(1 for t, _v in rows if t in minted_set)
    reads = [(t, v) for t, v in rows if v is not None]
    misreads = [(t, v) for t, v in reads if v != t]
    reads_on_minted = sum(1 for t, v in reads if t in minted_set)
    correct_by_val: dict[int, int] = {}
    named_of: dict[int, int] = {}
    conf: dict[str, dict] = {}
    for t, v in reads:
        named_of[v] = named_of.get(v, 0) + 1
        if v == t:
            correct_by_val[v] = correct_by_val.get(v, 0) + 1
        else:
            conf.setdefault(str(t), {})
            conf[str(t)][str(v)] = conf[str(t)].get(str(v), 0) + 1
    per_digit = {}
    truths = sorted({t for t, _v in rows} | set(named_of))
    for t in truths:
        n_t = sum(1 for tt, _v in rows if tt == t)
        per_digit[str(t)] = {
            "n_truth_reads": n_t,
            "n_read_correct": correct_by_val.get(t, 0),
            "n_predictions_of_value": named_of.get(t, 0),
            "precision": (correct_by_val.get(t, 0) / named_of[t]
                          if named_of.get(t) else None),
            "minted": t in minted_set}
    coverage = (reads_on_minted / n_minted_truth
                if n_minted_truth else None)
    distinct_ok = [v for v in minted_set
                   if correct_by_val.get(v, 0)
                   >= bars["LD_distinct_min_n"]]
    verdicts: dict[str, object] = {
        "LD_MISREAD0": bool(len(misreads) == bars["LD_misreads"]),
        "LD_COVERAGE": ("NOT-RUNNABLE" if coverage is None else
                        bool(coverage >= bars["LD_coverage"])),
        "LD_DISTINCT": (bool(len(distinct_ok)
                             >= bars["LD_distinct_min_classes"])
                        if len(minted_set) >= 2 else "NOT-RUNNABLE"),
    }
    runnable = {k: v for k, v in verdicts.items()
                if v != "NOT-RUNNABLE"}
    return {"n_rows": len(rows), "n_reads": len(reads),
            "n_misreads": len(misreads),
            "n_minted_truth_rows": n_minted_truth,
            "coverage_on_minted_truth":
                (round(coverage, 4) if coverage is not None
                 else None),
            "distinct_correct_classes": sorted(distinct_ok),
            "per_digit": per_digit, "confusions": conf,
            "verdicts": verdicts,
            "all_pass": bool(runnable and all(runnable.values())),
            "not_runnable": [k for k, v in verdicts.items()
                             if v == "NOT-RUNNABLE"]}


def _log(msg: str) -> None:
    print(f"[livesdigit] {msg}", flush=True)


def _replay(units, on_read, sample_every: int | None = None,
            cap: int | None = None):
    """Shared replay: in-world keyframes, 3a exclusions verbatim,
    lives-band ring; calls on_read(unit, t, truth, patch, med_win)
    at each ring-full parse with a valid digit fragment."""
    from PIL import Image
    for corpus, unit, fdir, npz, _split in units:
        level, death, _stars = hudread._load_truth(npz)
        lives = derive_lives(death, level)
        excl = hudread.exclusion_windows(level, death)
        ring: list[np.ndarray] = []
        seen = kept = 0
        for jp in sorted(fdir.glob("t*.jpg")):
            t = int(jp.stem[1:])
            if t >= len(level) or level[t] not in hudread.IN_WORLD \
                    or excl[t] or lives[t] < 0:
                ring.clear()
                continue
            frame = np.asarray(Image.open(jp))
            ring.append(hudread._crop(frame, hudread.LIVES_BOX))
            if len(ring) > hudread.RING:
                ring.pop(0)
            if len(ring) < hudread.RING:
                continue
            med, stable = hudread._stable(np.stack(ring))
            patch = hudread._patch(stable, hudread.LIVES_DIGIT_WIN)
            if int(patch.sum()) < hudread.MIN_DIGIT_PX:
                continue
            seen += 1
            if sample_every and (seen % sample_every != 1
                                 or (cap and kept >= cap)):
                continue
            kept += 1
            on_read(unit, t, int(lives[t]), patch,
                    hudread._medwin(med, hudread.LIVES_DIGIT_WIN))
        _log(f"replay {corpus}/{unit}: parses={seen} used={kept}")


def mint() -> int:
    units = [u for u in hudread._units() if u[4] == "train"]
    _log(f"mint: {len(units)} train units; bars={GATE_BARS} "
         f"(frozen pre-run)")
    ex: dict[int, list] = {}
    meds: dict[int, list] = {}
    def keep(unit, t, truth, patch, med_win):
        ex.setdefault(truth, []).append(patch)
        meds.setdefault(truth, []).append(med_win)
    _replay(units, keep, sample_every=MINT_EVERY, cap=MINT_CAP)
    counts = {v: len(p) for v, p in ex.items()}
    _log(f"exemplars by derived value: {counts}")
    templates, thetas, med_tmpl, consists = {}, {}, {}, {}
    stats = {}
    for v in sorted(ex):
        stack = np.stack(ex[v]).astype(np.float32)
        rough = stack.mean(axis=0) >= hudread.TEMPLATE_MIN_FRAC
        inl_mask = [hudread.glyph_dist(p, rough)
                    < hudread.OUTLIER_DIST for p in ex[v]]
        inl = [p for p, ok in zip(ex[v], inl_mask) if ok]
        if len(inl) < MIN_EXEMPLARS:
            stats[str(v)] = {"n": len(ex[v]), "inliers": len(inl),
                             "minted": False}
            _log(f"class {v}: NOT-MINTED ({len(inl)} inliers "
                 f"< {MIN_EXEMPLARS})")
            continue
        tmpl = (np.stack(inl).astype(np.float32).mean(axis=0)
                >= hudread.TEMPLATE_MIN_FRAC)
        dists = [hudread.glyph_dist(p, tmpl) for p in inl]
        p99 = float(np.percentile(dists, 99))
        med_inl = np.stack([m for m, ok in zip(meds[v], inl_mask)
                            if ok])
        mt = np.median(med_inl, axis=0).astype(np.float32)
        sd = med_inl.std(axis=0)
        cs = sd < np.percentile(sd, 50)
        nccs = [hudread._ncc(m, mt, cs) for m in med_inl]
        templates[v], med_tmpl[v], consists[v] = tmpl, mt, cs
        thetas[v] = min(3 * p99, THETA_CAP)
        stats[str(v)] = {"n": len(ex[v]), "inliers": len(inl),
                         "minted": True, "p99": round(p99, 4),
                         "theta": round(thetas[v], 4),
                         "ncc_p01": round(float(
                             np.percentile(nccs, 1)), 4)}
        _log(f"class {v}: minted n={len(inl)} p99={p99:.4f} "
             f"theta={thetas[v]:.4f}")
    if len(templates) < 1:
        _log("MINT FAILED: no class reached the exemplar minimum")
        return 1
    prov = {
        "instrument": "livesdigit-v1", "module": "livesdigit",
        "date": time.strftime("%Y-%m-%d"),
        "config_version": C.config_version,
        "construct": ("SV1 parse stack verbatim on the lives band; "
                      "per-class templates/thetas; margin active; "
                      "strict-position NCC rho .6"),
        "truth": ("DERIVED lives v2: reset to 4 at title spans, "
                  "minus ring-2 death edges, sub-zero INVALID; "
                  "assumptions (fresh entry=4, no 1-up) recorded "
                  "in the module contract — NOT ring-2 truth"),
        "train_units": [u[1] for u in units],
        "class_stats": stats, "theta_rule": hudread.THETA_RULE,
        "margin": MARGIN, "rho_ncc": RHO_NCC,
        "spec": "audit repair D21-F3; v2 §10 HUD value readers",
    }
    LivesBank(templates, thetas, med_tmpl, consists, MARGIN,
              RHO_NCC, prov).save(BANK_PATH)
    _log(f"minted classes {sorted(templates)} -> {BANK_PATH}")
    return 0


def validate() -> int:
    bank = LivesBank.load(BANK_PATH)
    units = [u for u in hudread._units() if u[4] == "held"]
    minted = sorted(bank.templates)
    _log(f"validate: {len(units)} held units; minted={minted}; "
         f"bars={GATE_BARS}")
    rows: list[tuple[str, int, int | None]] = []
    per_unit: dict[str, dict] = {}
    spot: list[dict] = []
    def read(unit, t, truth, patch, med_win):
        val, dist = bank.classify(patch, med_win)
        rows.append((unit, truth, val))
        pu = per_unit.setdefault(unit, {"reads": 0, "named": 0,
                                        "misreads": 0})
        pu["reads"] += 1
        if val is not None:
            pu["named"] += 1
            if val != truth:
                pu["misreads"] += 1
                _log(f"MISREAD {unit} t{t}: read {val} "
                     f"derived-truth {truth} dist {dist:.4f}")
        if len(spot) < SPOT_SAMPLES * 40 \
                and len(rows) % 997 == 1:
            spot.append({"unit": unit, "tick": t,
                         "derived_truth": truth, "read": val})
    _replay(units, read)
    scored = score_lives_gate([(t, v) for _u, t, v in rows],
                              minted, GATE_BARS)
    valid_rows = [(t, v) for u, t, v in rows
                  if u not in TRUTH_INVALID_UNITS]
    scored_valid = score_lives_gate(valid_rows, minted, GATE_BARS)
    # spot rows: thin to a spread across distinct derived values
    by_val: dict[int, list] = {}
    for s in spot:
        by_val.setdefault(s["derived_truth"], []).append(s)
    spot_rows = [v[0] for _k, v in sorted(by_val.items())]
    for _k, v in sorted(by_val.items()):
        if len(v) > 1 and len(spot_rows) < SPOT_SAMPLES:
            spot_rows.append(v[-1])
    report = {
        "module": "livesdigit", "date": time.strftime("%Y-%m-%d"),
        "config_version": C.config_version,
        "instrument": "livesdigit-v1",
        "truth_class": ("DERIVED (lives = 4 - cumulative ring-2 "
                        "deaths); NOT ring-2-emitted — assumptions "
                        "(start=4, no 1-up collected) recorded; "
                        "per-unit misread anomalies + visual spot-"
                        "verification are the mitigations"),
        "minted_classes": minted,
        "bank_provenance": bank.provenance["class_stats"],
        "n_held_units": len(units),
        "registered_all_units": scored,
        "truth_invalid_units": TRUTH_INVALID_UNITS,
        "excluding_truth_invalid": scored_valid,
        "exclusion_note": ("the exclusion is POST-HOC and MEASURED "
                           "(module constant + visual evidence): "
                           "the registered-bars all-units verdict "
                           "stands in the record; the operative "
                           "verdict scores only units whose derived "
                           "truth survived verification — the D16c "
                           "truth-assertion pattern"),
        **scored_valid,
        "per_unit": per_unit,
        "visual_spot_verification": {
            "rows": spot_rows,
            "protocol": ("builder views the keyframe at each row "
                         "and confirms the lives digit equals "
                         "derived_truth; result recorded here"),
            "result": "PENDING"},
        "claim_ceiling": ("gates HUD-font digit discrimination on "
                          "the LIVES band vs DERIVED truth only; "
                          "positive STAR values remain NOT-RUNNABLE "
                          "(different crop/background) until the "
                          "first-star re-confirmation, D15b"),
        "bars": GATE_BARS,
    }
    M3.mkdir(parents=True, exist_ok=True)
    from options import write_gate_report
    write_gate_report(GATES_PATH, report)
    _log(f"gate: registered-all-units {scored['verdicts']} "
         f"all_pass={scored['all_pass']}; excluding-truth-invalid "
         f"{scored_valid['verdicts']} "
         f"all_pass={scored_valid['all_pass']} -> {GATES_PATH}")
    return 0 if scored_valid["all_pass"] else 1


if __name__ == "__main__":
    if "--mint" in sys.argv:
        sys.exit(mint())
    if "--validate" in sys.argv:
        sys.exit(validate())
    print(__doc__)
    sys.exit(2)
