"""CONTRACT — P1-LEARN part 1: WILD-frame pointing distillation
(servo-report recommendation; Asav's ruling "solve the core problem").

The servo probes measured weak link (a): VLM pointing on arbitrary
live frames is far below the curated 75% (skip spirals, wrong cells).
This module distills pointing into a DETECTOR head over the live
encoder pathway (FrozenEncoder@168px tokens — frozen features are
legal as head inputs, spec amendment 2026-08-07-c), trained on VLM
labels over the WILD corpus:
  capture (control-rate, stride 2, ~18k), servo keyframes (~3.6k),
  phase-1 keyframes (sampled ~20k). The deployed live loop then makes
  ZERO VLM calls (restores I10 for the steering channel; the VLM was
  probe-sanctioned only) and can re-point every few ticks instead of
  every 40.

Classes: "the castle building" (the servo target; 0c-measured phrase)
on ALL frames; "trees" and "stone wall" (elicited, screen-passing) on
a subset (Phase-2 value). "sky" is excluded FOR THE DETECTOR: no
bearing content for steering (recorded; the visibility-screen kept it
only for the retired candidate-(d) signature use).

EVAL SET: 1,500 held-boot wild frames (capture s1, servo *s1*, every
5th phase-1 boot), castle labeled by 3-vote MAJORITY (de-noised);
never used in training.

PRE-REGISTERED GATES (written before the first full run; the
rehearsal exercises plumbing only):
  D-COL  castle COLUMN accuracy on held majority-visible frames
         >= 0.80 (the servo's operative signal).
  D-VIS  castle visible-vs-NONE AUC on held frames >= 0.90.
  D-CELL within-1-cell (Chebyshev on the 3x3) among visible >= 0.75
         (report-strength; wiring cites D-COL + D-VIS).
  Report: per-source breakdown; agreement vs single-vote VLM;
  VLM self-agreement (the teacher's own ceiling) on the 3-vote set.

Stages (invoked by overnight1.py; resumable, append-only):
  L  label (llama; watchdogged; quality alarms; done-set resume)
  F  feature cache (FrozenEncoder tokens 12x12 -> 2x2-avg -> 6x6x384)
  T  train head (boot-split; early stop on val)
  G  gate + report
Outputs: runs/phase1c/distill/{labels.jsonl, eval-labels.jsonl,
feats-*.npy, index-*.json, detector-v1.pt (+provenance), gates.json}.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

P1 = REPO / "runs" / "phase1"
P1C = REPO / "runs" / "phase1c"
D = P1C / "distill"
CELLS = ("TL", "TC", "TR", "ML", "MC", "MR", "BL", "BC", "BR")
CELL_IDX = {c: i for i, c in enumerate(CELLS)}
CELL_IDX["NONE"] = 9
CLASSES = ("the castle building", "trees", "stone wall")
POINT_PROMPT = (
    "Look at this game scene. The image is divided into a 3x3 grid: "
    "rows T (top), M (middle), B (bottom); columns L (left), C "
    "(center), R (right). Where is {thing} in this image? Consider "
    "only the 3D game world, never interface elements. If it is "
    "clearly visible, answer with exactly one cell code (e.g. TC). "
    "If it is not visible, answer exactly NONE.")
SEED = 20260808


class QualityAlarm(RuntimeError):
    pass


def held_boot(rel: str) -> bool:
    """Held split by boot, across all three sources."""
    if rel.startswith("capture/"):
        return "s1g" in rel
    if rel.startswith("servo/"):
        return "-s1g" in rel
    # phase-1 keyframes: every 5th boot (same rule as place.held_split)
    boot = rel.split("/")[1]
    return (hash(boot) % 5) == 0


def frame_inventory(rehearsal=False) -> dict:
    """{relpath: abspath}; rel encodes source for splits/reporting."""
    inv = {}
    for bd in sorted(P1C.glob("capture/cap-s*")):
        for f in sorted(bd.glob("t*.jpg"))[::2]:
            inv[f"capture/{bd.name}/{f.name}"] = f
    for sv in sorted(P1C.glob("servo-live*")):
        for bd in sorted(sv.glob("sv-*")):
            if bd.is_dir():
                for f in sorted(bd.glob("t*.jpg")):
                    inv[f"servo/{sv.name}-{bd.name}/{f.name}"] = f
    rng = np.random.default_rng(SEED)
    p1_boots = sorted((P1 / "frames").glob("p1*"))
    for bd in p1_boots:
        files = sorted(bd.glob("t*.jpg"))
        take = rng.choice(len(files), size=min(170, len(files)),
                          replace=False) if files else []
        for i in sorted(take):
            inv[f"phase1/{bd.name}/{files[i].name}"] = files[i]
    if rehearsal:
        keys = sorted(inv)
        rng2 = np.random.default_rng(SEED + 1)
        keep = set(rng2.choice(len(keys), size=min(400, len(keys)),
                               replace=False))
        inv = {k: inv[k] for i, k in enumerate(keys) if i in keep}
    return inv


# ---------------- stage L: labeling ----------------------------------

def stage_label(inv: dict, log, rehearsal=False) -> dict:
    from judge import ensure_server
    from vlm import LlamaVLM
    D.mkdir(parents=True, exist_ok=True)
    ensure_server(P1C / "distill" / "llama-server.log")
    vlm = LlamaVLM(thinking=False)

    done = set()
    for path in (D / "labels.jsonl", D / "eval-labels.jsonl"):
        if path.exists():
            for line in path.open(encoding="ascii"):
                r = json.loads(line)
                done.add((r["img"], r["cls"], r.get("vote", 0)))
    log(f"labeling: {len(inv)} frames, {len(done)} labels already done")

    # work plan: castle everywhere; trees/wall on every 6th frame;
    # eval 3-vote castle on held frames (capped)
    keys = sorted(inv)
    held = [k for k in keys if held_boot(k)
            and not k.startswith("phase1/")]
    rng = np.random.default_rng(SEED + 2)
    n_eval = 60 if rehearsal else 1500
    eval_set = set(rng.choice(held, size=min(n_eval, len(held)),
                              replace=False).tolist())
    work = []
    for i, k in enumerate(keys):
        if k in eval_set:
            for v in (0, 1, 2):
                work.append((k, 0, v, "eval"))
        else:
            work.append((k, 0, 0, "train"))
            if i % 6 == 0:
                work.append((k, 1, 0, "train"))
                work.append((k, 2, 0, "train"))
    work = [w for w in work if (w[0], w[1], w[2]) not in done]
    # Deterministic SHUFFLE (instrument v2, recorded): sequential
    # order made the quality window temporally correlated — a real
    # 100-second castle-blind stretch reads as "degenerate NONE-rate
    # 1.00" (first live fire, 2026-08-07 20:39, ten minutes before
    # completion). Shuffled, a degenerate window can only be systemic;
    # partial runs also become unbiased samples.
    np.random.default_rng(SEED + 7).shuffle(work)
    log(f"labeling: {len(work)} calls to make (shuffled)")

    stats = {"parse_fail": 0, "server_retries": 0, "n": 0}
    window = deque(maxlen=500)
    t0 = time.time()
    fh_train = (D / "labels.jsonl").open("a", encoding="ascii")
    fh_eval = (D / "eval-labels.jsonl").open("a", encoding="ascii")
    consec_fail = 0
    for wi, (k, ci, vote, kind) in enumerate(work):
        if (P1C / "STOP").exists():
            log("STOP honored mid-labeling (resumable)")
            break
        prompt = POINT_PROMPT.format(thing=CLASSES[ci])
        reply = None
        for attempt in range(3):
            try:
                reply = vlm.vqa(str(inv[k]), prompt, max_new_tokens=8,
                                salt=f"pd-{k}-{ci}-{vote}").upper()
                consec_fail = 0
                break
            except Exception as err:
                consec_fail += 1
                stats["server_retries"] += 1
                log(f"vlm error ({err}); re-ensuring server "
                    f"(consec {consec_fail})")
                if consec_fail >= 30:
                    raise QualityAlarm(
                        "30 consecutive VLM failures — halting loudly")
                try:
                    ensure_server(D / "llama-server.log")
                except Exception:
                    time.sleep(10)
        if reply is None:
            continue
        cell = "NONE" if "NONE" in reply else next(
            (c for c in CELLS if c in reply), "?")
        if cell == "?":
            stats["parse_fail"] += 1
        row = {"img": k, "cls": ci, "cell": cell}
        if kind == "eval":
            row["vote"] = vote
            fh_eval.write(json.dumps(row) + "\n")
        else:
            fh_train.write(json.dumps(row) + "\n")
        stats["n"] += 1
        if ci == 0:
            window.append(cell)
        if stats["n"] % 500 == 0:
            fh_train.flush()
            fh_eval.flush()
            rate = stats["n"] / (time.time() - t0)
            eta = (len(work) - wi) / max(rate, 1e-9) / 60
            log(f"labels {stats['n']}/{len(work)} rate {rate:.1f}/s "
                f"ETA {eta:.0f} min")
            # ---- quality alarms (halt loudly, never waste a night)
            if len(window) == 500:
                pf = sum(1 for c in window if c == "?") / 500
                if pf > 0.10:
                    raise QualityAlarm(f"parse-fail rate {pf:.2f}")
                none_r = sum(1 for c in window if c == "NONE") / 500
                if not 0.02 <= none_r <= 0.98:
                    raise QualityAlarm(
                        f"degenerate NONE-rate {none_r:.2f}")
                top = Counter(c for c in window
                              if c not in ("NONE", "?"))
                if top and top.most_common(1)[0][1] > \
                        0.85 * sum(top.values()):
                    stats["collapse_warns"] = \
                        stats.get("collapse_warns", 0) + 1
                    log(f"WARN cell-mode collapse "
                        f"{top.most_common(1)[0]}")
                    if stats["collapse_warns"] >= 3:
                        raise QualityAlarm("sustained cell collapse")
    fh_train.close()
    fh_eval.close()
    stats["wall_s"] = round(time.time() - t0, 1)
    return stats


# ---------------- stage F: feature cache -----------------------------

def stage_feats(inv: dict, device, log) -> None:
    import torch
    from PIL import Image
    from features import FrozenEncoder
    need = sorted(inv)
    idx_path = D / "feat-index.json"
    old = json.loads(idx_path.read_text()) if idx_path.exists() else []
    if old == need and (D / "feats.npy").exists():
        log("feature cache current")
        return
    enc = FrozenEncoder(device)
    out = np.zeros((len(need), 36 * 384), np.float16)
    B = 96
    t0 = time.time()
    for i in range(0, len(need), B):
        imgs = np.stack([np.asarray(Image.open(inv[k]).convert("RGB"))
                         for k in need[i:i + B]])
        with torch.no_grad():
            tok = enc._tokens(imgs).float()            # [B,144,384]
            g = tok.reshape(len(imgs), 12, 12, 384)
            g = g.reshape(len(imgs), 6, 2, 6, 2, 384).mean(dim=(2, 4))
        out[i:i + len(imgs)] = g.reshape(len(imgs), -1).cpu().numpy()
        if i // B % 40 == 0:
            log(f"feats {i}/{len(need)} "
                f"({(time.time() - t0):.0f}s)")
    np.save(D / "feats.npy", out)
    idx_path.write_text(json.dumps(need), encoding="ascii")
    log(f"feature cache written: {out.shape}")


# ---------------- stage F2: full-token cache (student v2) ------------

def stage_feats_full(inv: dict, device, log) -> None:
    """Unpooled 144x384 tokens (student-v2 input): the v1 student
    (MLP over 6x6 pooled) measured D-COL 0.594 against a MEASURED
    teacher ceiling of 0.874 — student-limited, not label-limited.
    v2 bakes the spatial prior in (per-patch scoring)."""
    import torch
    from PIL import Image
    from features import FrozenEncoder
    need = sorted(inv)
    idx_path = D / "feat-index.json"
    if (D / "feats144.npy").exists() and idx_path.exists() and \
            json.loads(idx_path.read_text()) == need:
        log("full-token cache current")
        return
    enc = FrozenEncoder(device)
    out = np.lib.format.open_memmap(
        D / "feats144.npy", mode="w+", dtype=np.float16,
        shape=(len(need), 144, 384))
    B = 96
    t0 = time.time()
    for i in range(0, len(need), B):
        imgs = np.stack([np.asarray(Image.open(inv[k]).convert("RGB"))
                         for k in need[i:i + B]])
        with torch.no_grad():
            tok = enc._tokens(imgs).float()
        out[i:i + len(imgs)] = tok.cpu().numpy().astype(np.float16)
        if i // B % 40 == 0:
            log(f"feats144 {i}/{len(need)} ({time.time() - t0:.0f}s)")
    out.flush()
    idx_path.write_text(json.dumps(need), encoding="ascii")
    log(f"full-token cache written: {out.shape}")


# ---------------- stage T/G: train + gate ----------------------------

def majority(cells: list) -> str | None:
    top = Counter(c for c in cells if c != "?").most_common(1)
    return top[0][0] if top and top[0][1] >= 2 else None


def stage_train_gate(device, log, rehearsal=False) -> dict:
    import torch
    from torch import nn
    idx = json.loads((D / "feat-index.json").read_text())
    pos = {k: i for i, k in enumerate(idx)}
    X = np.load(D / "feats.npy")
    rows = [json.loads(l) for l in
            (D / "labels.jsonl").open(encoding="ascii")]
    ev_rows = [json.loads(l) for l in
               (D / "eval-labels.jsonl").open(encoding="ascii")]
    by = {}
    for r in ev_rows:
        by.setdefault(r["img"], []).append(r["cell"])
    eval_rows = [(k, majority(v)) for k, v in by.items()
                 if majority(v) is not None and k in pos]
    self_agree = [Counter(v).most_common(1)[0][1] / len(v)
                  for v in by.values() if len(v) >= 3]

    Xt_r, Yt_r, Xv_r, Yv_r = [], [], [], []
    for r in rows:
        if r["cell"] == "?" or r["img"] not in pos:
            continue
        y = np.full(len(CLASSES), -1, np.int64)
        y[r["cls"]] = CELL_IDX[r["cell"]]
        if held_boot(r["img"]):
            Xv_r.append(pos[r["img"]])
            Yv_r.append(y)
        else:
            Xt_r.append(pos[r["img"]])
            Yt_r.append(y)
    log(f"train rows {len(Xt_r)}, val rows {len(Xv_r)}, "
        f"eval frames {len(eval_rows)}, "
        f"teacher self-agreement {np.mean(self_agree):.3f}"
        if self_agree else "no eval votes")

    torch.manual_seed(SEED)
    K = len(CLASSES)
    model = nn.ModuleDict({
        "trunk": nn.Sequential(
            nn.LayerNorm(36 * 384), nn.Linear(36 * 384, 768),
            nn.GELU(), nn.Dropout(0.1), nn.Linear(768, 512),
            nn.GELU()),
        "heads": nn.ModuleList(nn.Linear(512, 10) for _ in range(K)),
    }).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=8e-4,
                           weight_decay=1e-4)
    Xg = torch.tensor(X.astype(np.float32), device=device)
    ti = torch.tensor(np.array(Xt_r), device=device)
    ty = torch.tensor(np.stack(Yt_r), device=device)
    vi = torch.tensor(np.array(Xv_r), device=device) if Xv_r else None
    vy = torch.tensor(np.stack(Yv_r), device=device) if Yv_r else None
    steps = 600 if rehearsal else 6000
    gen = torch.Generator("cpu").manual_seed(SEED)
    best, best_state, patience = float("inf"), None, 0
    for step in range(steps):
        bi = torch.randint(0, len(ti), (512,), generator=gen)
        h = model["trunk"](Xg[ti[bi]])
        loss = 0
        for ci in range(K):
            m = ty[bi][:, ci] >= 0
            if m.any():
                loss = loss + nn.functional.cross_entropy(
                    model["heads"][ci](h[m]), ty[bi][:, ci][m])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 200 == 0 and vi is not None:
            model.eval()
            with torch.no_grad():
                hv = model["trunk"](Xg[vi])
                vl = 0.0
                for ci in range(K):
                    m = vy[:, ci] >= 0
                    if m.any():
                        vl += float(nn.functional.cross_entropy(
                            model["heads"][ci](hv[m]), vy[:, ci][m]))
            model.train()
            if vl < best - 1e-4:
                best, patience = vl, 0
                best_state = {k2: v2.detach().clone() for k2, v2
                              in model.state_dict().items()}
            else:
                patience += 1
                if patience >= 6:
                    log(f"early stop at {step + 1}")
                    break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()

    # ---- gates on the 3-vote held eval set (castle) -----------------
    ei = torch.tensor([pos[k] for k, _ in eval_rows], device=device)
    with torch.no_grad():
        h = model["trunk"](Xg[ei])
        logits = model["heads"][0](h).cpu().numpy()
    pred = logits.argmax(-1)
    truth = np.array([CELL_IDX[c] for _, c in eval_rows])
    vis_m = truth < 9
    vis_score = logits[:, 9] * -1.0          # higher = more visible
    from eye_probe import auc_of
    d_vis = float(auc_of(vis_score, (truth < 9).astype(np.int64)))
    col_ok = cell_ok = None
    if vis_m.sum() > 10:
        pv = pred[vis_m]
        tv = truth[vis_m]
        vis_pred = pv < 9                    # NONE counts wrong
        col_ok = float((vis_pred
                        & (pv % 3 == tv % 3)).mean())
        dr = np.abs(np.minimum(pv, 8) // 3 - tv // 3)
        dc = np.abs(np.minimum(pv, 8) % 3 - tv % 3)
        cell_ok = float((vis_pred
                         & (np.maximum(dr, dc) <= 1)).mean())
    report = {
        "module": "point-distill", "date": time.strftime("%Y-%m-%d"),
        "rehearsal": rehearsal,
        "n_train_rows": len(Xt_r), "n_eval_frames": len(eval_rows),
        "teacher_self_agreement": (float(np.mean(self_agree))
                                   if self_agree else None),
        "D_COL": col_ok, "D_VIS": d_vis, "D_CELL": cell_ok,
        "bars": {"D_COL": 0.80, "D_VIS": 0.90, "D_CELL_report": 0.75},
        "n_eval_visible": int(vis_m.sum()),
    }
    report["verdicts"] = {
        "D_COL": bool(col_ok is not None and col_ok >= 0.80),
        "D_VIS": bool(d_vis >= 0.90),
    }
    report["pass"] = all(report["verdicts"].values())
    torch.save({"state": model.state_dict(), "classes": CLASSES,
                "input": "FrozenEncoder@168 tokens 12x12->6x6 avg"},
               D / "detector-v1.pt")
    Path(str(D / "detector-v1.pt") + ".provenance.json").write_text(
        json.dumps({"labels": len(rows), "eval_frames": len(eval_rows),
                    "config": "trunk 768-512, heads 10-way",
                    "ring_note": "VLM teacher offline only; live "
                    "pathway = this head on frozen tokens (I10 "
                    "restored for steering)"}, indent=1),
        encoding="ascii")
    (D / "gates.json").write_text(json.dumps(report, indent=1),
                                  encoding="ascii")
    return report


# ---------------- student v2: per-patch spatial scorer ---------------

def stage_train_gate_v2(device, log) -> dict:
    """Per-patch scorer: shared MLP scores every 12x12 token per
    class; patch scores aggregate to 3x3 cells by construction (a
    cell IS its patches); visibility = logsumexp over patches vs a
    learned absent bias. Bars unchanged (D-COL 0.80 / D-VIS 0.90);
    teacher ceiling 0.874 measured (eval-labels 3-vote)."""
    import torch
    from torch import nn
    idx = json.loads((D / "feat-index.json").read_text())
    pos = {k: i for i, k in enumerate(idx)}
    X = np.load(D / "feats144.npy", mmap_mode="r")
    rows = [json.loads(l) for l in
            (D / "labels.jsonl").open(encoding="ascii")]
    ev_rows = [json.loads(l) for l in
               (D / "eval-labels.jsonl").open(encoding="ascii")]
    by = {}
    for r in ev_rows:
        by.setdefault(r["img"], []).append(r["cell"])
    eval_rows = [(k, majority(v)) for k, v in by.items()
                 if majority(v) is not None and k in pos]

    K = len(CLASSES)
    tr_i, tr_y, va_i, va_y = [], [], [], []
    for r in rows:
        if r["cell"] == "?" or r["img"] not in pos:
            continue
        y = np.full(K, -1, np.int64)
        y[r["cls"]] = CELL_IDX[r["cell"]]
        if held_boot(r["img"]):
            va_i.append(pos[r["img"]]); va_y.append(y)
        else:
            tr_i.append(pos[r["img"]]); tr_y.append(y)
    log(f"v2 train {len(tr_i)} rows, val {len(va_i)}")

    torch.manual_seed(SEED)

    class PatchScorer(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(384)
            self.mlp = nn.Sequential(nn.Linear(384, 256), nn.GELU(),
                                     nn.Linear(256, 128), nn.GELU())
            self.w = nn.Linear(128, K)
            self.absent = nn.Parameter(torch.zeros(K))

        def forward(self, tok):                    # [B,144,384]
            s = self.w(self.mlp(self.norm(tok)))   # [B,144,K]
            s = s.permute(0, 2, 1)                 # [B,K,144]
            grid = s.reshape(-1, K, 12, 12)
            cells = grid.reshape(-1, K, 3, 4, 3, 4)
            cells = torch.logsumexp(
                cells.permute(0, 1, 2, 4, 3, 5).reshape(
                    -1, K, 3, 3, 16), dim=-1)      # [B,K,3,3]
            cell_logits = cells.reshape(-1, K, 9)
            vis = torch.logsumexp(s, dim=-1)       # [B,K]
            full = torch.cat(
                [cell_logits,
                 self.absent[None, :, None].expand(
                     len(tok), K, 1) + vis[..., None] * 0
                 + self.absent[None, :, None]], dim=-1)
            return full                             # [B,K,10]

    model = PatchScorer().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=6e-4,
                           weight_decay=1e-4)
    ti = np.array(tr_i); ty = np.stack(tr_y)
    vi = np.array(va_i); vy = np.stack(va_y)
    gen = np.random.default_rng(SEED)
    best, best_state, patience = float("inf"), None, 0
    for step in range(9000):
        bi = gen.integers(0, len(ti), 384)
        xb = torch.tensor(np.asarray(X[ti[bi]], np.float32),
                          device=device)
        yb = torch.tensor(ty[bi], device=device)
        out = model(xb)
        loss = 0
        for ci in range(K):
            m = yb[:, ci] >= 0
            if m.any():
                loss = loss + nn.functional.cross_entropy(
                    out[m, ci], yb[:, ci][m])
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 300 == 0:
            model.eval()
            with torch.no_grad():
                vl = 0.0
                for j in range(0, len(vi), 1024):
                    xb = torch.tensor(np.asarray(X[vi[j:j+1024]],
                                                 np.float32),
                                      device=device)
                    yb = torch.tensor(vy[j:j+1024], device=device)
                    out = model(xb)
                    for ci in range(K):
                        m = yb[:, ci] >= 0
                        if m.any():
                            vl += float(nn.functional.cross_entropy(
                                out[m, ci], yb[:, ci][m],
                                reduction="sum"))
            model.train()
            if vl < best - 1e-3:
                best, patience = vl, 0
                best_state = {k2: v2.detach().clone() for k2, v2
                              in model.state_dict().items()}
            else:
                patience += 1
                if patience >= 8:
                    log(f"v2 early stop {step + 1}")
                    break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()

    ei = np.array([pos[k] for k, _ in eval_rows])
    with torch.no_grad():
        logits = []
        for j in range(0, len(ei), 1024):
            xb = torch.tensor(np.asarray(X[ei[j:j+1024]], np.float32),
                              device=device)
            logits.append(model(xb)[:, 0].cpu().numpy())
        logits = np.concatenate(logits)
    pred = logits.argmax(-1)
    truth = np.array([CELL_IDX[c] for _, c in eval_rows])
    vis_m = truth < 9
    from eye_probe import auc_of
    d_vis = float(auc_of(-logits[:, 9] + logits[:, :9].max(-1),
                         (truth < 9).astype(np.int64)))
    pv, tv = pred[vis_m], truth[vis_m]
    okv = pv < 9
    col_ok = float((okv & (np.minimum(pv, 8) % 3 == tv % 3)).mean())
    dr = np.abs(np.minimum(pv, 8) // 3 - tv // 3)
    dc = np.abs(np.minimum(pv, 8) % 3 - tv % 3)
    cell_ok = float((okv & (np.maximum(dr, dc) <= 1)).mean())
    report = {"module": "point-distill-v2", "date":
              time.strftime("%Y-%m-%d"),
              "arch": "per-patch scorer, cell=logsumexp(patches)",
              "teacher_ceiling_col": 0.874,
              "D_COL": col_ok, "D_VIS": d_vis, "D_CELL": cell_ok,
              "n_eval_visible": int(vis_m.sum()),
              "bars": {"D_COL": 0.80, "D_VIS": 0.90},
              "verdicts": {"D_COL": bool(col_ok >= 0.80),
                           "D_VIS": bool(d_vis >= 0.90)}}
    report["pass"] = all(report["verdicts"].values())
    import torch as _t
    _t.save({"state": model.state_dict(), "classes": CLASSES,
             "arch": "patch-scorer-v2",
             "input": "FrozenEncoder@168 tokens 144x384"},
            D / "detector-v2.pt")
    (D / "gates-v2.json").write_text(json.dumps(report, indent=1),
                                     encoding="ascii")
    return report


def stage_train_gate_v3(device, log) -> dict:
    """v3 student (recorded iteration; bars untouched): v2 measured
    D-CELL 0.906 vs D-COL 0.681 — errors are adjacent-column boundary
    cases. v3 adds (a) a COLUMN-marginal auxiliary loss (optimize the
    decision variable directly) and (b) adjacent-cell label smoothing
    (0.7 center / 0.3 spread to Chebyshev-1 neighbors). Also measures
    the DEPLOYED construct beside the registered bar: 5-frame
    control-rate temporal column vote (the live channel re-points
    every ~2 ticks and votes)."""
    import torch
    from torch import nn
    idx = json.loads((D / "feat-index.json").read_text())
    pos = {k: i for i, k in enumerate(idx)}
    X = np.load(D / "feats144.npy", mmap_mode="r")
    rows = [json.loads(l) for l in
            (D / "labels.jsonl").open(encoding="ascii")]
    ev_rows = [json.loads(l) for l in
               (D / "eval-labels.jsonl").open(encoding="ascii")]
    by = {}
    for r in ev_rows:
        by.setdefault(r["img"], []).append(r["cell"])
    eval_rows = [(k, majority(v)) for k, v in by.items()
                 if majority(v) is not None and k in pos]
    K = len(CLASSES)
    tr_i, tr_y, va_i, va_y = [], [], [], []
    for r in rows:
        if r["cell"] == "?" or r["img"] not in pos:
            continue
        y = np.full(K, -1, np.int64)
        y[r["cls"]] = CELL_IDX[r["cell"]]
        if held_boot(r["img"]):
            va_i.append(pos[r["img"]]); va_y.append(y)
        else:
            tr_i.append(pos[r["img"]]); tr_y.append(y)

    smooth = np.zeros((10, 10), np.float32)
    for c in range(9):
        r0, c0 = divmod(c, 3)
        nbrs = [n for n in range(9)
                if max(abs(n // 3 - r0), abs(n % 3 - c0)) == 1]
        smooth[c, c] = 0.7
        for n in nbrs:
            smooth[c, n] = 0.3 / len(nbrs)
    smooth[9, 9] = 1.0

    torch.manual_seed(SEED + 3)

    class PatchScorer3(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(384)
            self.mlp = nn.Sequential(nn.Linear(384, 256), nn.GELU(),
                                     nn.Linear(256, 128), nn.GELU())
            self.w = nn.Linear(128, K)
            self.absent = nn.Parameter(torch.zeros(K))

        def forward(self, tok):
            s = self.w(self.mlp(self.norm(tok))).permute(0, 2, 1)
            grid = s.reshape(-1, K, 12, 12)
            cells = grid.reshape(-1, K, 3, 4, 3, 4) \
                .permute(0, 1, 2, 4, 3, 5).reshape(-1, K, 3, 3, 16)
            cell_logits = torch.logsumexp(cells, dim=-1) \
                .reshape(-1, K, 9)
            none_l = self.absent[None, :, None].expand(
                len(tok), K, 1)
            return torch.cat([cell_logits, none_l], dim=-1)

    model = PatchScorer3().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=6e-4,
                           weight_decay=1e-4)
    ti = np.array(tr_i); ty = np.stack(tr_y)
    vi = np.array(va_i); vy = np.stack(va_y)
    Sm = torch.tensor(smooth, device=device)
    gen = np.random.default_rng(SEED + 4)
    best, best_state, patience = float("inf"), None, 0
    for step in range(9000):
        bi = gen.integers(0, len(ti), 384)
        xb = torch.tensor(np.asarray(X[ti[bi]], np.float32),
                          device=device)
        yb = torch.tensor(ty[bi], device=device)
        out = model(xb)
        loss = 0
        for ci in range(K):
            m = yb[:, ci] >= 0
            if not m.any():
                continue
            tgt = Sm[yb[:, ci][m]]
            logp = torch.log_softmax(out[m, ci], dim=-1)
            loss = loss - (tgt * logp).sum(-1).mean()
            vis = yb[:, ci][m] < 9
            if vis.any():
                cell_lp = out[m, ci][vis][:, :9].reshape(-1, 3, 3)
                col_logit = torch.logsumexp(cell_lp, dim=1)
                col_t = (yb[:, ci][m][vis] % 3)
                loss = loss + 0.5 * nn.functional.cross_entropy(
                    col_logit, col_t)
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 300 == 0:
            model.eval()
            with torch.no_grad():
                vl = 0.0
                for j in range(0, len(vi), 1024):
                    xb = torch.tensor(np.asarray(
                        X[vi[j:j + 1024]], np.float32), device=device)
                    yb2 = torch.tensor(vy[j:j + 1024], device=device)
                    out = model(xb)
                    for ci in range(K):
                        m = yb2[:, ci] >= 0
                        if m.any():
                            vl += float(nn.functional.cross_entropy(
                                out[m, ci], yb2[:, ci][m],
                                reduction="sum"))
            model.train()
            if vl < best - 1e-3:
                best, patience = vl, 0
                best_state = {k2: v2.detach().clone() for k2, v2
                              in model.state_dict().items()}
            else:
                patience += 1
                if patience >= 8:
                    log(f"v3 early stop {step + 1}")
                    break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()

    ei = np.array([pos[k] for k, _ in eval_rows])
    with torch.no_grad():
        outs = []
        for j in range(0, len(ei), 1024):
            xb = torch.tensor(np.asarray(X[ei[j:j + 1024]],
                                         np.float32), device=device)
            outs.append(model(xb)[:, 0].cpu().numpy())
    logits = np.concatenate(outs)
    pred = logits.argmax(-1)
    truth = np.array([CELL_IDX[c] for _, c in eval_rows])
    vis_m = truth < 9
    from eye_probe import auc_of
    d_vis = float(auc_of(logits[:, :9].max(-1) - logits[:, 9],
                         (truth < 9).astype(np.int64)))
    pv, tv = pred[vis_m], truth[vis_m]
    okv = pv < 9
    col_ok = float((okv & (np.minimum(pv, 8) % 3 == tv % 3)).mean())
    dr = np.abs(np.minimum(pv, 8) // 3 - tv // 3)
    dc = np.abs(np.minimum(pv, 8) % 3 - tv % 3)
    cell_ok = float((okv & (np.maximum(dr, dc) <= 1)).mean())

    voted_ok = []
    n_voted = 0
    from PIL import Image
    from features import FrozenEncoder
    enc = FrozenEncoder(device)
    for k, maj in eval_rows:
        if not k.startswith("capture/") or CELL_IDX[maj] >= 9:
            continue
        bd, fn = k.split("/")[1], k.split("/")[2]
        t = int(fn[1:6])
        prev = [P1C / "capture" / bd / f"t{t - dt:05d}.jpg"
                for dt in (8, 6, 4, 2, 0)]
        prev = [p for p in prev if p.exists()]
        if len(prev) < 3:
            continue
        imgs = np.stack([np.asarray(Image.open(p).convert("RGB"))
                         for p in prev])
        with torch.no_grad():
            tok = enc._tokens(imgs).float()
            lo = model(tok)[:, 0].cpu().numpy()
        cols = [int(np.argmax(l[:9])) % 3 for l in lo
                if l[:9].max() > l[9]]
        if not cols:
            continue
        n_voted += 1
        vote = Counter(cols).most_common(1)[0][0]
        voted_ok.append(1.0 if vote == CELL_IDX[maj] % 3 else 0.0)
    d_col_voted = float(np.mean(voted_ok)) if voted_ok else None

    report = {"module": "point-distill-v3",
              "date": time.strftime("%Y-%m-%d"),
              "arch": "patch scorer + column-marginal aux + "
                      "adjacent smoothing",
              "teacher_ceiling_col": 0.874,
              "D_COL": col_ok, "D_VIS": d_vis, "D_CELL": cell_ok,
              "D_COL_VOTED_5f": d_col_voted, "n_voted": n_voted,
              "n_eval_visible": int(vis_m.sum()),
              "bars": {"D_COL": 0.80, "D_VIS": 0.90},
              "verdicts": {"D_COL": bool(col_ok >= 0.80),
                           "D_VIS": bool(d_vis >= 0.90)}}
    report["pass"] = all(report["verdicts"].values())
    torch.save({"state": model.state_dict(), "classes": CLASSES,
                "arch": "patch-scorer-v3",
                "input": "FrozenEncoder@168 tokens 144x384"},
               D / "detector-v3.pt")
    (D / "gates-v3.json").write_text(json.dumps(report, indent=1),
                                     encoding="ascii")
    return report
