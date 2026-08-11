"""CONTRACT — Odometer v0 (temporal distance) + Phase 0a gates.

Spec: docs/architecture-distilled-2026-08-06.md §4.3, §9 Phase 0a.
Inputs:  runs/core/c1/{ep,eval}-*.npz via episodes.load_episodes.
Outputs: runs/phase0/odometer-v0.pt (ensemble + config),
         runs/phase0/odometer-v0-gate.json (all gate numbers + verdicts
         + data provenance). Pure pair-sampling seam: sample_pairs().
Invariants touched: I2 (pairs never span a segment cut NOR a level
         change), I9 (this gate is an offline necessity check, NOT a
         promotion — promotion is behavioral, Phase 1+), I11 (per-file
         provenance recorded).

PRE-REGISTERED GATE BARS (written before first run; do not tune):
  G1 ranking    same-anchor triple ordering accuracy >= 0.70 and its
                bootstrap 95% CI lower bound > 0.60 (chance 0.50).
  G2 calibration top-1-within-one-bucket (adjacent accuracy) >= 0.55
                and expected-calibration-error (10 bins) <= 0.10.
  G3 optimism   |mean signed bucket error| <= 0.50 in each half-swap
                direction AND the two directions differ by <= 0.25.
  G4 audits     (report-only, no pass/fail): ensemble disagreement vs
                |error| Spearman; predicted distance vs ring-2 spatial
                distance Spearman on same-level held-out pairs.
FAIL of G1 => representation pivot (short-clip embeddings) BEFORE any
other Phase 0 debugging (spec §4.1 escape hatch).

Offline test: .venv/Scripts/python.exe scripts/core/odometer.py
Time unit is TICKS (the corpus' native clock); the seconds conversion
is a constant to be measured live and does not affect ordering gates.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[2]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from episodes import Episode, load_episodes  # noqa: E402

BUCKET_EDGES = (15, 30, 60, 120, 240, 480)   # ticks, log-spaced
N_BUCKETS = len(BUCKET_EDGES) + 1
MAX_K = 480                                   # trust radius, ticks
ENSEMBLE = 5
SEED = 20260806


def bucket_of(k: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.asarray(BUCKET_EDGES), k, side="left")


def split_on_level(ep: Episode) -> list[tuple[int, int]]:
    """Sub-segment [start, end) ranges with constant level id (I2:
    pairs must not span a level transition; portals are cuts)."""

    if ep.level is None:
        return [(0, len(ep.feat))]
    lv = np.asarray(ep.level)
    cuts = np.flatnonzero(np.diff(lv) != 0) + 1
    bounds = [0, *cuts.tolist(), len(lv)]
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= 2]


def sample_pairs(eps: list[Episode], n: int, rng: np.random.Generator,
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure sampling seam: (feat_s, feat_g, k, pair_meta).

    k log-uniform in [1, MAX_K]; forward-in-time; never spans a level
    change (segments are already cut at deaths/restarts upstream).
    pair_meta rows: (episode_idx, tick_s, tick_g) for audits.
    """

    ranges = []
    for ei, ep in enumerate(eps):
        for a, b in split_on_level(ep):
            if b - a >= 8:
                ranges.append((ei, a, b))
    if not ranges:
        raise RuntimeError("no usable ranges")
    weights = np.array([b - a for _, a, b in ranges], np.float64)
    weights /= weights.sum()
    fs, fg, ks, meta = [], [], [], []
    while len(ks) < n:
        ri = rng.choice(len(ranges), p=weights)
        ei, a, b = ranges[ri]
        span = b - a - 1
        if span < 1:
            continue
        k = int(np.exp(rng.uniform(0.0, np.log(min(MAX_K, span)))) + 0.5)
        k = max(1, min(k, span))
        s = int(rng.integers(a, b - k))
        fs.append(eps[ei].feat[s])
        fg.append(eps[ei].feat[s + k])
        ks.append(k)
        meta.append((ei, s, s + k))
    return (np.stack(fs).astype(np.float32),
            np.stack(fg).astype(np.float32),
            np.array(ks, np.int64), np.array(meta, np.int64))


class OdoHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(768)
        self.net = nn.Sequential(
            nn.Linear(768, 512), nn.GELU(),
            nn.Linear(512, 256), nn.GELU(),
            nn.Linear(256, N_BUCKETS))

    def forward(self, fs: torch.Tensor, fg: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(torch.cat([fs, fg], dim=-1)))


class Odometer(nn.Module):
    """Ensemble of independently-initialized heads; asymmetric by
    construction (input order is (s, g))."""

    def __init__(self, members: int = ENSEMBLE) -> None:
        super().__init__()
        self.heads = nn.ModuleList(OdoHead() for _ in range(members))

    def logits(self, fs, fg):
        return torch.stack([h(fs, fg) for h in self.heads])  # [M,B,C]

    @torch.no_grad()
    def expected_bucket(self, fs, fg) -> tuple[torch.Tensor, torch.Tensor]:
        """(mean E[bucket] over members, std over members)."""
        probs = torch.softmax(self.logits(fs, fg), dim=-1)
        idx = torch.arange(N_BUCKETS, device=fs.device, dtype=torch.float32)
        eb = (probs * idx).sum(-1)            # [M, B]
        return eb.mean(0), eb.std(0)


class OdoBank:
    """Inference wrapper: batched numpy -> (mean ticks, bucket-unit
    ensemble std). The std is the SAME quantity Phase 0a G4 validated
    (Spearman 0.659 vs |error|), so confidence gates cite it directly.
    Also exports the atlas/goals-style dhat callable."""

    def __init__(self, path, device: str,
                 mid_ticks=(8.0, 21.0, 42.0, 85.0, 170.0, 339.0, 640.0)):
        ck = torch.load(path, map_location=device, weights_only=False)
        members = ck.get("config", {}).get("ensemble", ENSEMBLE)
        self.model = Odometer(members=members).to(device)
        self.model.load_state_dict(ck["state"])
        self.model.eval()
        self.device = device
        self.mid = torch.tensor(mid_ticks, device=device)
        self.path = str(path)

    @torch.no_grad()
    def expected(self, fs: np.ndarray, fg: np.ndarray, batch: int = 8192
                 ) -> tuple[np.ndarray, np.ndarray]:
        fs = np.asarray(fs, np.float32)
        fg = np.asarray(fg, np.float32)
        if fs.ndim == 1:
            fs, fg = fs[None], fg[None]
        ticks = np.empty(len(fs), np.float64)
        stds = np.empty(len(fs), np.float64)
        for i in range(0, len(fs), batch):
            a = torch.tensor(fs[i:i + batch], device=self.device)
            b = torch.tensor(fg[i:i + batch], device=self.device)
            logits = self.model.logits(a, b)          # [M,B,C]
            probs = torch.softmax(logits, dim=-1)
            ticks[i:i + batch] = (probs.mean(0) @ self.mid).cpu().numpy()
            idx = torch.arange(N_BUCKETS, device=self.device,
                               dtype=torch.float32)
            eb = (probs * idx).sum(-1)                # [M,B]
            stds[i:i + batch] = eb.std(0).cpu().numpy()
        return ticks, stds

    def dhat(self):
        """(A[N,384], B[N,384]) -> (mean_ticks[N], std[N]) callable."""
        return lambda a, b: self.expected(a, b)


def train(model: Odometer, fs, fg, ks, device, steps=4000, batch=4096,
          seed=SEED, log_every=1000) -> None:
    torch.manual_seed(seed)
    ys = torch.tensor(bucket_of(ks), device=device)
    fs_t = torch.tensor(fs, device=device)
    fg_t = torch.tensor(fg, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    model.train()
    for step in range(steps):
        loss = 0.0
        for m, head in enumerate(model.heads):
            idx = torch.randint(0, len(ys), (batch,), generator=gen)
            logits = head(fs_t[idx], fg_t[idx])
            loss = loss + nn.functional.cross_entropy(logits, ys[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % log_every == 0:
            print(f"  step {step + 1}/{steps} loss {float(loss):.4f}",
                  flush=True)
    model.eval()


@torch.no_grad()
def evaluate(model: Odometer, eps, device, rng, n_pairs=40000,
             n_triples=20000) -> dict:
    fs, fg, ks, meta = sample_pairs(eps, n_pairs, rng)
    fs_t = torch.tensor(fs, device=device)
    fg_t = torch.tensor(fg, device=device)
    ys = bucket_of(ks)
    eb, dis = model.expected_bucket(fs_t, fg_t)
    eb = eb.cpu().numpy()
    dis = dis.cpu().numpy()
    err = eb - ys

    # G1 — same-anchor triple ranking. Reuse pair pool: group by anchor
    # is sparse, so sample fresh triples directly.
    correct = []
    ranges = [(ei, a, b) for ei, ep in enumerate(eps)
              for a, b in split_on_level(ep) if b - a >= 32]
    weights = np.array([b - a for _, a, b in ranges], np.float64)
    weights /= weights.sum()
    tf_s, tf_n, tf_f = [], [], []
    while len(tf_s) < n_triples:
        ei, a, b = ranges[rng.choice(len(ranges), p=weights)]
        span = b - a - 1
        k1 = int(np.exp(rng.uniform(0.0, np.log(max(2, span // 4)))) + 0.5)
        k2 = min(span, 2 * k1 + int(rng.integers(1, max(2, k1 + 1))))
        if k2 < 2 * k1 or k2 > span:
            continue
        s = int(rng.integers(a, b - k2))
        tf_s.append(eps[ei].feat[s])
        tf_n.append(eps[ei].feat[s + k1])
        tf_f.append(eps[ei].feat[s + k2])
    sT = torch.tensor(np.stack(tf_s).astype(np.float32), device=device)
    nT = torch.tensor(np.stack(tf_n).astype(np.float32), device=device)
    fT = torch.tensor(np.stack(tf_f).astype(np.float32), device=device)
    eb_near, _ = model.expected_bucket(sT, nT)
    eb_far, _ = model.expected_bucket(sT, fT)
    correct = (eb_near < eb_far).cpu().numpy().astype(np.float64)
    boot = [correct[np.random.default_rng(SEED + i).integers(
        0, len(correct), len(correct))].mean() for i in range(200)]
    g1 = {"ranking_acc": float(correct.mean()),
          "ci95_low": float(np.quantile(boot, 0.025)),
          "ci95_high": float(np.quantile(boot, 0.975)),
          "n_triples": int(len(correct))}

    # G2 — calibration of the ensemble-mean class distribution.
    probs = torch.softmax(model.logits(fs_t, fg_t), dim=-1).mean(0)
    conf, pred = probs.max(-1)
    conf = conf.cpu().numpy()
    pred = pred.cpu().numpy()
    top1 = float((pred == ys).mean())
    adj = float((np.abs(pred - ys) <= 1).mean())
    ece = 0.0
    for lo in np.linspace(0.0, 0.9, 10):
        mask = (conf >= lo) & (conf < lo + 0.1)
        if mask.sum():
            ece += mask.mean() * abs((pred[mask] == ys[mask]).mean()
                                     - conf[mask].mean())
    g2 = {"top1": top1, "adjacent_acc": adj, "ece": float(ece)}

    # G4 audits — uncertainty validity + spatial correlation.
    def spearman(a, b):
        ra = np.argsort(np.argsort(a)).astype(np.float64)
        rb = np.argsort(np.argsort(b)).astype(np.float64)
        return float(np.corrcoef(ra, rb)[0, 1])
    unc = spearman(dis, np.abs(err))
    sp = None
    dists, prds = [], []
    for row, e, kk in zip(meta, eb, ks):
        ep = eps[row[0]]
        if ep.mario is None:
            continue
        p1, p2 = ep.mario[row[1]], ep.mario[row[2]]
        if not (np.any(p1) or np.any(p2)):
            continue
        dists.append(float(np.linalg.norm(p2 - p1)))
        prds.append(float(e))
    if len(dists) > 500:
        sp = spearman(np.array(prds), np.array(dists))
    g4 = {"uncertainty_error_spearman": unc,
          "spatial_spearman": sp, "n_spatial": len(dists)}
    return {"g1": g1, "g2": g2,
            "signed_bucket_bias": float(err.mean()),
            "abs_bucket_err": float(np.abs(err).mean()),
            "g4": g4, "n_pairs": int(n_pairs)}


def main() -> int:
    out = REPO / "runs" / "phase0"
    out.mkdir(parents=True, exist_ok=True)
    from vlm import pick_device
    device = f"cuda:{pick_device()}"
    print("device:", device, torch.cuda.get_device_name(device))

    files = sorted((REPO / "runs" / "core" / "c1").glob("ep-*.npz")) \
        + sorted((REPO / "runs" / "core" / "c1").glob("eval-*.npz"))
    boots = sorted({f.name.split("-s")[0] for f in files})
    held_boots = set(boots[::5])              # 20% of boots held out
    train_files = [f for f in files
                   if f.name.split("-s")[0] not in held_boots]
    held_files = [f for f in files if f.name.split("-s")[0] in held_boots]
    print(f"{len(train_files)} train files, {len(held_files)} held files "
          f"({len(held_boots)}/{len(boots)} boots held)")
    t0 = time.time()
    train_eps = load_episodes(train_files)
    held_eps = load_episodes(held_files)
    print(f"{len(train_eps)} train segs, {len(held_eps)} held segs "
          f"({time.time() - t0:.0f}s)")

    rng = np.random.Generator(np.random.PCG64(SEED))
    fs, fg, ks, _ = sample_pairs(train_eps, 400_000, rng)
    print("train pairs:", len(ks), "bucket histogram:",
          np.bincount(bucket_of(ks), minlength=N_BUCKETS).tolist())

    model = Odometer().to(device)
    train(model, fs, fg, ks, device)
    report = evaluate(model, held_eps, device,
                      np.random.Generator(np.random.PCG64(SEED + 1)))

    # G3 — optimism stability across corpus halves (smaller ensembles).
    half_a = [f for f in files
              if boots.index(f.name.split("-s")[0]) % 2 == 0]
    half_b = [f for f in files
              if boots.index(f.name.split("-s")[0]) % 2 == 1]
    g3 = {}
    for tag, tr_f, ev_f in (("A_to_B", half_a, half_b),
                            ("B_to_A", half_b, half_a)):
        tr = load_episodes(tr_f)
        ev = load_episodes(ev_f)
        r2 = np.random.Generator(np.random.PCG64(SEED + 7))
        hfs, hfg, hks, _ = sample_pairs(tr, 200_000, r2)
        m2 = Odometer(members=3).to(device)
        train(m2, hfs, hfg, hks, device, steps=2500, log_every=2500)
        sub = evaluate(m2, ev, device,
                       np.random.Generator(np.random.PCG64(SEED + 8)),
                       n_pairs=20000, n_triples=4000)
        g3[tag] = {"signed_bucket_bias": sub["signed_bucket_bias"],
                   "ranking_acc": sub["g1"]["ranking_acc"]}
        print(f"half {tag}: bias {sub['signed_bucket_bias']:+.3f} "
              f"rank {sub['g1']['ranking_acc']:.3f}")
    bias_a = g3["A_to_B"]["signed_bucket_bias"]
    bias_b = g3["B_to_A"]["signed_bucket_bias"]

    verdicts = {
        "G1_ranking": bool(report["g1"]["ranking_acc"] >= 0.70
                           and report["g1"]["ci95_low"] > 0.60),
        "G2_calibration": bool(report["g2"]["adjacent_acc"] >= 0.55
                               and report["g2"]["ece"] <= 0.10),
        "G3_optimism": bool(abs(bias_a) <= 0.50 and abs(bias_b) <= 0.50
                            and abs(bias_a - bias_b) <= 0.25),
    }
    gate = {
        "module": "odometer-v0", "date": "2026-08-06",
        "bars_preregistered_in": "scripts/core/odometer.py docstring",
        "config": {"bucket_edges": BUCKET_EDGES, "max_k": MAX_K,
                   "ensemble": ENSEMBLE, "seed": SEED,
                   "time_unit": "ticks"},
        "data": {"train_files": len(train_files),
                 "held_files": len(held_files),
                 "held_boots": sorted(held_boots),
                 "corpus_sha": hashlib.sha256(
                     ",".join(f.name for f in files).encode()
                 ).hexdigest()[:16]},
        "report": report, "g3": g3, "verdicts": verdicts,
        "all_pass": bool(all(verdicts.values())),
    }
    torch.save({"state": model.state_dict(),
                "config": gate["config"]}, out / "odometer-v0.pt")
    (out / "odometer-v0-gate.json").write_text(
        json.dumps(gate, indent=1), encoding="ascii")
    print(json.dumps({"verdicts": verdicts,
                      "g1": report["g1"], "g2": report["g2"],
                      "bias": report["signed_bucket_bias"],
                      "g4": report["g4"]}, indent=1))
    return 0 if gate["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
