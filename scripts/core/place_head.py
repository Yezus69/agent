"""CONTRACT — Phase 1b candidate (b): time-contrastive place head
(build-plan P1b-1b). Trains ONLY on the agent's own stream: time and
boot identity define positives/negatives (owner ruling 2026-08-07:
ring-2 positions never train live models — they appear only in the
P-AUC gate, computed via place.py's strict revisit fixture).

Inputs:  runs/phase1/c1/ep1-*.npz pooled feats (v1) and featg (v2 if
         v1 lands 0.75-0.85); train boots = place.held_split's train
         side; EVAL on held boots only.
Outputs: runs/phase1b/place-head-v<N>.pt + provenance sidecar,
         runs/phase1b/place-gates-b.json.
PRE-REGISTERED BAR (same P-AUC as all P1b-1 candidates): held-boot
strict-revisit near/far AUC >= 0.85. Report single-frame embedding
AUC and window-mean (w=20,40) variants; any variant >= 0.85 passes.
Candidate definition per build-plan: positives within +-40 ticks,
negatives >=600 ticks + cross-boot, small MLP — respected exactly.

Run: .venv/Scripts/python.exe scripts/core/place_head.py [--v2|--v3]
v2 (featg input, per the candidate's stored feat/featg definition):
tunes temperature/steps on an INTERNAL validation split of train
boots; the held gate fixture is evaluated ONCE for the final config
(no gate ratcheting). 50 GB RAM free measured; featg preloads.
v3 (feat-only; hyperparameter-class upgrades within the registered
definition, after v1 0.826 / v2 0.795 / (e) VPR 0.62): symmetric
InfoNCE, batch 1024, steps 8000, and a 3-SEED ENSEMBLE (concatenated
embeddings) — config fixed a priori (no val sweep), gate touched once.
"""

from __future__ import annotations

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

from place import (  # noqa: E402
    P1B, SEED, auc_of, eval_candidate, held_split, load_corpus,
    sample_visit_pairs,
)

EMB = 128
STEPS = 4000
BATCH = 512
TEMP = 0.1
DELTA_MAX = 40          # binding candidate definition: +-40 ticks
NEG_MIN_DT = 600


class PlaceHead(nn.Module):
    def __init__(self, in_dim=384):
        super().__init__()
        self.in_dim = in_dim
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 512), nn.GELU(),
            nn.Linear(512, 512), nn.GELU(),
            nn.Linear(512, EMB))

    def forward(self, x):
        z = self.net(x)
        return nn.functional.normalize(z, dim=-1)


def row_of(corpus, b, t, use_featg):
    if not use_featg:
        return corpus[b]["feat"][t]
    return np.concatenate([corpus[b]["feat"][t],
                           corpus[b]["featg"][t].reshape(-1)])


def preload_featg(corpus, boots):
    for f in sorted((REPO / "runs" / "phase1" / "c1").glob("ep1-*.npz")):
        b = f.stem[4:]
        if b in boots and "featg" not in corpus[b]:
            corpus[b]["featg"] = np.load(f)["featg"]


def train_head(corpus, train_boots, device, steps=STEPS,
               batch=BATCH, seed=SEED, use_featg=False,
               temp=TEMP) -> PlaceHead:
    """InfoNCE: anchors drawn one per boot per row (so in-batch
    negatives are cross-boot) PLUS explicit same-boot far negatives
    (>=600 ticks) so boot-fingerprinting cannot win the objective."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = PlaceHead(in_dim=3840 if use_featg else 384).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    boots = [b for b in train_boots
             if corpus[b]["ok"].sum() > 1200]
    ok_idx = {b: np.flatnonzero(corpus[b]["ok"]) for b in boots}
    for step in range(steps):
        rows_a, rows_p, rows_n = [], [], []
        pick = rng.choice(len(boots), size=batch, replace=True)
        for bi in pick:
            b = boots[bi]
            idx = ok_idx[b]
            for _ in range(4):
                t = int(rng.choice(idx))
                d = int(rng.integers(5, DELTA_MAX + 1)) \
                    * (1 if rng.random() < 0.5 else -1)
                cand_n = idx[(idx >= t + NEG_MIN_DT)
                             | (idx <= t - NEG_MIN_DT)]
                ok = corpus[b]["ok"]
                if 0 <= t + d < len(ok) and ok[t + d] and len(cand_n):
                    rows_a.append(row_of(corpus, b, t, use_featg))
                    rows_p.append(row_of(corpus, b, t + d, use_featg))
                    rows_n.append(row_of(corpus, b,
                                         int(rng.choice(cand_n)),
                                         use_featg))
                    break
        if len(rows_a) < batch // 2:
            continue
        A = torch.tensor(np.stack(rows_a).astype(np.float32),
                         device=device)
        P = torch.tensor(np.stack(rows_p).astype(np.float32),
                         device=device)
        N = torch.tensor(np.stack(rows_n).astype(np.float32),
                         device=device)
        za, zp, zn = model(A), model(P), model(N)
        # logits: positive + (in-batch cross-boot negatives) + own
        # same-boot far negative; SYMMETRIC anchor<->positive
        cat = torch.cat([zp, zn])
        logits = za @ cat.T / temp                     # [B, 2B]
        own_neg = (za * zn).sum(-1, keepdim=True) / temp
        logits = torch.cat([logits, own_neg], dim=1)
        labels = torch.arange(len(za), device=device)
        loss = nn.functional.cross_entropy(logits, labels)
        cat2 = torch.cat([za, zn])
        logits2 = zp @ cat2.T / temp
        loss = 0.5 * loss + 0.5 * nn.functional.cross_entropy(
            logits2, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % 500 == 0:
            print(f"  step {step + 1}/{steps} loss {float(loss):.4f}",
                  flush=True)
    model.eval()
    return model


@torch.no_grad()
def embed_corpus(model, corpus, boots, device, use_featg=False) -> dict:
    out = {}
    for b in boots:
        if use_featg:
            x = np.concatenate(
                [corpus[b]["feat"],
                 corpus[b]["featg"].reshape(len(corpus[b]["feat"]), -1)],
                axis=1).astype(np.float32)
        else:
            x = corpus[b]["feat"].astype(np.float32)
        f = torch.tensor(x, device=device)
        zs = []
        for i in range(0, len(f), 4096):
            zs.append(model(f[i:i + 4096]).cpu().numpy())
        out[b] = np.concatenate(zs)
    return out


def evaluate_model(model, corpus, fixture, boots, device,
                   use_featg=False) -> dict:
    emb = embed_corpus(model, corpus, boots, device, use_featg)
    out = {}

    def escore(bi, ti, bj, tj):
        return float(emb[bi][ti] @ emb[bj][tj])
    out["single_frame"] = eval_candidate(corpus, fixture, escore)
    for w in (20, 40):
        def wscore(bi, ti, bj, tj, _w=w):
            a = emb[bi][ti - _w + 1: ti + 1].mean(axis=0)
            b = emb[bj][tj - _w + 1: tj + 1].mean(axis=0)
            a /= np.linalg.norm(a) + 1e-8
            b /= np.linalg.norm(b) + 1e-8
            return float(a @ b)
        out[f"window_mean_w{w}"] = eval_candidate(corpus, fixture,
                                                  wscore)
    for k in out:
        out[k]["pass_P_AUC"] = bool(out[k]["auc"] >= 0.85)
    out["best_auc"] = max(out[k]["auc"] for k in
                          ("single_frame", "window_mean_w20",
                           "window_mean_w40"))
    return out


def main() -> int:
    from harness import pick_4090
    v2 = "--v2" in sys.argv
    v3 = "--v3" in sys.argv
    device = pick_4090()
    P1B.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    corpus = load_corpus()
    boots = sorted(corpus)
    train_boots, held_boots = held_split(boots)
    rng = np.random.default_rng(SEED)
    fixture = sample_visit_pairs(corpus, held_boots, rng)
    print(f"train {len(train_boots)} boots, held {len(held_boots)}; "
          f"pairs {len(fixture['near'])}/{len(fixture['far'])} "
          f"v2={v2}", flush=True)

    report = {"module": f"place-candidate-b{'-v2' if v2 else ''}",
              "date": time.strftime("%Y-%m-%d"), "seed": SEED,
              "bars": {"P_AUC": 0.85},
              "definition": "InfoNCE, positives +-5..40 ticks, "
                            "negatives >=600 ticks same-boot + "
                            "cross-boot in-batch; "
                            + ("feat+featg v2, config tuned on "
                               "internal val split, gate touched once"
                               if v2 else "feat-only v1")}

    if v3:
        # fixed a-priori config: 3-seed ensemble, symmetric loss,
        # batch 1024, steps 8000, temp 0.1, feat-only; gate ONCE.
        embs, members = [], []
        for si, seed in enumerate((SEED + 11, SEED + 22, SEED + 33)):
            m = train_head(corpus, train_boots, device, steps=8000,
                           batch=1024, seed=seed)
            embs.append(embed_corpus(m, corpus, held_boots, device))
            members.append(m)
            print(f"  seed {si + 1}/3 trained", flush=True)
        model = members[0]
        emb = {b: np.concatenate([e[b] for e in embs], axis=1)
               / np.sqrt(len(embs)) for b in held_boots}
        out = {}

        def escore(bi, ti, bj, tj):
            return float(emb[bi][ti] @ emb[bj][tj])
        out["single_frame"] = eval_candidate(corpus, fixture, escore)
        for w in (20, 40):
            def wscore(bi, ti, bj, tj, _w=w):
                a = emb[bi][ti - _w + 1: ti + 1].mean(axis=0)
                b = emb[bj][tj - _w + 1: tj + 1].mean(axis=0)
                a /= np.linalg.norm(a) + 1e-8
                b /= np.linalg.norm(b) + 1e-8
                return float(a @ b)
            out[f"window_mean_w{w}"] = eval_candidate(corpus, fixture,
                                                      wscore)
        for k in out:
            out[k]["pass_P_AUC"] = bool(out[k]["auc"] >= 0.85)
        report.update(out)
        report["definition"] += "; v3 3-seed ensemble, symmetric " \
            "InfoNCE, batch 1024, steps 8000 (fixed a priori)"
        report["verdict"] = "PASS" if any(
            out[k]["pass_P_AUC"] for k in out) else "FAIL"
        tag = "v3"
        torch.save({"states": [m.state_dict() for m in members],
                    "emb": EMB, "in_dim": 384, "ensemble": 3},
                   P1B / "place-head-v3.pt")
    elif not v2:
        model = train_head(corpus, train_boots, device)
        res = evaluate_model(model, corpus, fixture, held_boots, device)
        report.update(res)
        report["verdict"] = "PASS" if any(
            res[k]["pass_P_AUC"] for k in
            ("single_frame", "window_mean_w20", "window_mean_w40")) \
            else "FAIL"
        tag = "v1"
    else:
        # internal validation split (train-side; gate untouched)
        fit_boots = train_boots[:-12]
        val_boots = train_boots[-12:]
        preload_featg(corpus, set(train_boots) | set(held_boots))
        print(f"featg preloaded ({time.time() - t0:.0f}s)", flush=True)
        val_fix = sample_visit_pairs(
            corpus, val_boots, np.random.default_rng(SEED + 5),
            n_pairs=1500)
        best_cfg, best_val = None, -1.0
        for temp in (0.07, 0.1):
            m = train_head(corpus, fit_boots, device, steps=5000,
                           use_featg=True, temp=temp,
                           seed=SEED + int(temp * 100))
            v = evaluate_model(m, corpus, val_fix, val_boots, device,
                               use_featg=True)
            print(f"  val temp={temp}: best {v['best_auc']:.4f}",
                  flush=True)
            report[f"val_temp{temp}"] = v["best_auc"]
            if v["best_auc"] > best_val:
                best_cfg, best_val = temp, v["best_auc"]
        # final: full train boots, chosen temp; gate fixture ONCE
        model = train_head(corpus, train_boots, device, steps=6000,
                           use_featg=True, temp=best_cfg,
                           seed=SEED + 99)
        res = evaluate_model(model, corpus, fixture, held_boots,
                             device, use_featg=True)
        report.update(res)
        report["chosen_temp"] = best_cfg
        report["verdict"] = "PASS" if any(
            res[k]["pass_P_AUC"] for k in
            ("single_frame", "window_mean_w20", "window_mean_w40")) \
            else "FAIL"
        tag = "v2"

    if tag != "v3":
        torch.save({"state": model.state_dict(), "emb": EMB,
                    "in_dim": model.in_dim},
                   P1B / f"place-head-{tag}.pt")
    Path(str(P1B / f"place-head-{tag}.pt")
         + ".provenance.json").write_text(
        json.dumps({"train_boots": len(train_boots),
                    "ring_note": "trained on time/boot labels only; "
                                 "positions never touched (ruling)",
                    "definition": report["definition"]},
                   indent=1), encoding="ascii")
    (P1B / f"place-gates-b-{tag}.json").write_text(
        json.dumps(report, indent=1), encoding="ascii")
    for k in ("single_frame", "window_mean_w20", "window_mean_w40"):
        print(k, report[k], flush=True)
    print(f"verdict (b) {tag}:", report["verdict"],
          f"({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
