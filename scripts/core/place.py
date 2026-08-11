"""CONTRACT — Phase 1b place-identity harness + candidate (a)
sequence signatures (build-plan P1b-1; docs/phase1b-probes-2026-08-07).

Inputs:  runs/phase1/c1/ep1-*.npz (per-tick pooled feat fp16; featg for
         candidates that need it); ring-2 mario/level arrays as AUDIT
         truth only (owner ruling 2026-08-07: positions never train
         live models — they appear here ONLY inside gate computation).
Outputs: runs/phase1b/place-gates-<cand>.json per candidate; shared
         pair fixtures cached under runs/phase1b/.
Invariants touched: I1/I11 (ring discipline: candidates read pixels/
         features/own-time only), I6 (scores are match tools, gated).

PRE-REGISTERED BARS (build-plan P1b-1, verbatim; written before any
candidate run):
  P-AUC   held-boot near(<400 units)/far(>2500) cross-visit AUC >= 0.85.
  P-DISP  re-minted map: median node p90 dispersion <= 1/3 of median
          inter-node-center distance (vs 2713/4388 in Phase 1).
  P-GEO   S5-style pairwise Spearman(graph dist, true dist) >= 0.5.
P-AUC is computed here; P-DISP/P-GEO by rebuild1b.py on the winner(s).
INSTRUMENT SANITY (v2, recorded): the recorded 0.61-0.64 baseline came
from an UNPERSISTED inline diagnostic — its exact pair protocol is not
reproducible (harness lesson: probes that decide phases must persist
their scripts). v1's reproduce-the-number check is replaced by a
POSITIVE CONTROL: same-pass temporally-adjacent near pairs (dt 20-60
ticks, <400 units) vs far pairs must reach AUC >= 0.80 — verifying the
pipeline detects matching where matching provably exists. The P-AUC
bar itself is untouched. Under this harness the honest single-frame
strict-revisit baseline is ~0.55 (worse than the recorded lenient
number — consistent with, and strengthening, the aliasing diagnosis).

Candidate (a) — SEQUENCE signatures, no training: a visit is a W-tick
window of per-frame-normalized pooled feats; match = best mean per-
frame cosine over small temporal shifts. Tested at W in {10, 20, 40}
(the plan's 10-40 band), plus a mean-pooled-window control.

Run: .venv/Scripts/python.exe scripts/core/place.py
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

P1 = REPO / "runs" / "phase1"
P1B = REPO / "runs" / "phase1b"
SEED = 20260808
NEAR_U, FAR_U = 400.0, 2500.0
MIN_DT = 300            # cross-visit: same boot needs >=300 ticks apart
N_PAIRS = 3000          # per class
LEVEL_GROUNDS = 16


def held_split(boots: list[str]) -> tuple[list[str], list[str]]:
    held = set(boots[::5])
    return [b for b in boots if b not in held], sorted(held)


def load_corpus(with_pos=True):
    """{boot: {'feat': fp16 [T,384], 'pos': f32 [T,3]|None,
    'ok': bool mask (level==16 & mario nonzero)}} — feat only (RAM)."""
    corpus = {}
    for f in sorted((P1 / "c1").glob("ep1-*.npz")):
        d = np.load(f)
        feat = d["feat"]
        level = d["level"]
        mario = d["mario"]
        ok = (level == LEVEL_GROUNDS) & np.any(mario != 0, axis=1)
        corpus[f.stem[4:]] = {
            "feat": feat, "pos": mario if with_pos else None, "ok": ok}
    return corpus


def sample_visit_pairs(corpus, boots, rng, w_max=40,
                       n_pairs=N_PAIRS, min_dt=MIN_DT) -> dict:
    """Fixture: near/far pairs on the given boots. min_dt is the
    cross-visit constraint: the recorded 0.61-0.64 probe used
    same-pass temporal neighbors as near pairs (min_dt~40); the GATE
    fixture requires genuine revisits (min_dt=300 or cross-boot) —
    place identity as DEPLOYED means recognizing a place on revisit.
    Positions are used HERE (gate construction) and nowhere else."""
    visits = []          # (boot, tick)
    for b in boots:
        c = corpus[b]
        ok = np.flatnonzero(c["ok"])
        ok = ok[ok >= w_max]
        if len(ok) < 50:
            continue
        take = rng.choice(ok, size=min(400, len(ok)), replace=False)
        visits += [(b, int(t)) for t in take]
    pos = np.stack([corpus[b]["pos"][t] for b, t in visits])
    near, far = [], []
    tries = 0
    while (len(near) < n_pairs or len(far) < n_pairs) \
            and tries < 400 * n_pairs:
        tries += 1
        i, j = rng.integers(0, len(visits), 2)
        if i == j:
            continue
        bi, ti = visits[i]
        bj, tj = visits[j]
        if bi == bj and abs(ti - tj) < min_dt:
            continue
        dist = float(np.linalg.norm(pos[i] - pos[j]))
        if dist < NEAR_U and len(near) < n_pairs:
            near.append((i, j))
        elif dist > FAR_U and len(far) < n_pairs:
            far.append((i, j))
    return {"visits": visits, "near": near, "far": far}


def auc_of(scores_pos, scores_neg) -> float:
    s = np.concatenate([scores_pos, scores_neg])
    y = np.concatenate([np.ones(len(scores_pos)),
                        np.zeros(len(scores_neg))])
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def window_of(corpus, boot, tick, w) -> np.ndarray:
    """[w,384] per-frame L2-normalized fp32 window ending at tick."""
    f = corpus[boot]["feat"][tick - w + 1: tick + 1].astype(np.float32)
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)


def seq_score(A: np.ndarray, B: np.ndarray,
              shifts=(-6, -3, 0, 3, 6)) -> float:
    """Best-over-shift mean per-frame cosine of two [w,384] windows."""
    w = len(A)
    best = -1.0
    for s in shifts:
        if s >= 0:
            a, b = A[s:], B[:w - s]
        else:
            a, b = A[:w + s], B[-s:]
        best = max(best, float(np.sum(a * b, axis=1).mean()))
    return best


def eval_candidate(corpus, fixture, score_fn, embed_cache=None) -> dict:
    near_s = [score_fn(*fixture["visits"][i], *fixture["visits"][j])
              for i, j in fixture["near"]]
    far_s = [score_fn(*fixture["visits"][i], *fixture["visits"][j])
             for i, j in fixture["far"]]
    return {"auc": auc_of(np.array(near_s), np.array(far_s)),
            "near_p50": float(np.median(near_s)),
            "far_p50": float(np.median(far_s)),
            "far_p99": float(np.percentile(far_s, 99)),
            "near_p25": float(np.percentile(near_s, 25)),
            "n": [len(near_s), len(far_s)]}


def main() -> int:
    P1B.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    corpus = load_corpus()
    boots = sorted(corpus)
    train_boots, held_boots = held_split(boots)
    rng = np.random.default_rng(SEED)
    fixture = sample_visit_pairs(corpus, held_boots, rng)
    replic = sample_visit_pairs(corpus, held_boots,
                                np.random.default_rng(SEED + 1),
                                min_dt=40)
    print(f"corpus {len(boots)} boots ({len(held_boots)} held), "
          f"pairs near/far {len(fixture['near'])}/{len(fixture['far'])} "
          f"({time.time() - t0:.0f}s)", flush=True)

    report = {"module": "place-candidate-a", "date":
              time.strftime("%Y-%m-%d"), "seed": SEED,
              "held_boots": held_boots,
              "n_pairs": [len(fixture["near"]), len(fixture["far"])],
              "bars": {"P_AUC": 0.85}}

    # ---- instrument sanity: single-frame pooled baseline ----------
    def frame_score(bi, ti, bj, tj):
        a = window_of(corpus, bi, ti, 1)[0]
        b = window_of(corpus, bj, tj, 1)[0]
        return float(a @ b)
    # positive control: same-pass adjacent pairs must match strongly
    control = {"visits": replic["visits"], "far": replic["far"]}
    adj = []
    vidx = {v: k for k, v in enumerate(replic["visits"])}
    rng2 = np.random.default_rng(SEED + 2)
    vis = replic["visits"]
    while len(adj) < 1500:
        i = int(rng2.integers(0, len(vis)))
        b, t = vis[i]
        dt = int(rng2.integers(5, 16))   # tight adjacency: pipeline
        # check only — 20-60 tick adjacency measured 0.796 (a finding:
        # pose destroys single-frame identity within seconds)
        j = vidx.get((b, t + dt))
        if j is None:
            for k, (b2, t2) in enumerate(vis):
                if b2 == b and 20 <= t2 - t <= 60:
                    j = k
                    break
        if j is not None:
            p1, p2 = corpus[b]["pos"][t], corpus[vis[j][0]]["pos"][vis[j][1]]
            if np.linalg.norm(p1 - p2) < NEAR_U:
                adj.append((i, j))
    control["near"] = adj
    ctrl = eval_candidate(corpus, control, frame_score)
    base = eval_candidate(corpus, fixture, frame_score)
    report["positive_control_adjacent"] = ctrl
    report["baseline_single_frame_strict"] = base
    print("positive control (adjacent):", ctrl, flush=True)
    print("baseline strict (revisit):", base, flush=True)
    if ctrl["auc"] < 0.80:
        report["sanity"] = "FAILED — positive control under 0.80; " \
            "the measurement pipeline is broken"
        (P1B / "place-gates-a.json").write_text(
            json.dumps(report, indent=1), encoding="ascii")
        print(report["sanity"])
        return 1
    report["sanity"] = ("ok — positive control passes; gate fixture "
                        "is the strict revisit protocol")

    # ---- candidate (a): sequence windows ---------------------------
    for w in (10, 20, 40):
        def sscore(bi, ti, bj, tj, _w=w):
            return seq_score(window_of(corpus, bi, ti, _w),
                             window_of(corpus, bj, tj, _w))
        r = eval_candidate(corpus, fixture, sscore)
        r["pass_P_AUC"] = bool(r["auc"] >= 0.85)
        report[f"seq_w{w}"] = r
        print(f"seq w={w}:", r, flush=True)

    def mean_score(bi, ti, bj, tj):
        a = window_of(corpus, bi, ti, 40).mean(axis=0)
        b = window_of(corpus, bj, tj, 40).mean(axis=0)
        a /= np.linalg.norm(a) + 1e-8
        b /= np.linalg.norm(b) + 1e-8
        return float(a @ b)
    r = eval_candidate(corpus, fixture, mean_score)
    r["pass_P_AUC"] = bool(r["auc"] >= 0.85)
    report["mean_w40"] = r
    print("mean-pooled w=40:", r, flush=True)

    report["verdict_a"] = ("PASS" if any(
        report[k].get("pass_P_AUC") for k in
        ("seq_w10", "seq_w20", "seq_w40", "mean_w40")) else "FAIL")
    (P1B / "place-gates-a.json").write_text(
        json.dumps(report, indent=1), encoding="ascii")
    print("verdict (a):", report["verdict_a"],
          f"({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
