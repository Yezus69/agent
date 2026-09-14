import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from couch.configs import load
from couch.perception.tracker import Tracker

START, HORIZON = 750, 100


def similarity(frame, template, tracker):
    sim = frame @ template / np.maximum(np.linalg.norm(frame, axis=1) * np.linalg.norm(template), 1e-6)
    peak, rc = int(sim.argmax()), tracker.cfg["reacquire"]
    outside = ~tracker._window(*divmod(peak, tracker.C), rc["neighbourhood"])
    candidate = bool(sim[peak] >= rc["min_sim"])
    return sim, candidate, bool(candidate and sim[outside].max(initial=-1) < sim[peak] - rc["margin"])


def spatial(frame, template, inside, tracker):
    sim, candidate, unique = similarity(frame, template, tracker)
    window = tracker._window(int(tracker.cy[0] * tracker.R), int(tracker.cx[0] * tracker.C), tracker.cfg["window"])
    local = np.flatnonzero(window)[sim[window].argmax()]
    hot = sim > tracker.cfg["area_thresh"]
    _, labels = cv2.connectedComponents(hot.reshape(tracker.R, tracker.C).astype(np.uint8), connectivity=4)
    component = labels.ravel()[local]
    mask = labels.ravel() == component if component else np.zeros(len(sim), bool)
    return dict(
        margin=float(sim[inside].mean() - sim[~inside].mean()) if not inside.all() else None,
        inside_cos=float(sim[inside].mean()),
        outside_cos=float(sim[~inside].mean()) if not inside.all() else None,
        hot_fraction=float(hot.mean()),
        outside_hot_fraction=float(hot[~inside].mean()) if not inside.all() else None,
        component_patches=int(mask.sum()),
        component_precision=float(inside[mask].mean()) if mask.any() else None,
        global_candidate=candidate,
        unique=unique,
        local_in_box=bool(inside[local]),
    )


def measure(frames, inside, center, tick, cfg, R, C):
    template, tracker = frames[0, inside].mean(0), Tracker(cfg, R, C)
    tracker.t = tick
    tracker.set(0, template, center, tick, None)
    source = spatial(frames[0], template, inside, tracker)
    rows = []
    for t, frame in enumerate(frames[1:], tick + 1):
        tracker.update(frame, t)
        sim, candidate, unique = similarity(frame, template, tracker)
        rows.append(
            [tracker.conf[0], tracker.lost[0], tracker.area[0], (sim > cfg["area_thresh"]).mean(), candidate, unique]
        )
    confidence, lost, area, hot, candidate, unique = np.asarray(rows).T
    return dict(
        source=source,
        mean_confidence=float(confidence.mean()),
        lost_fraction=float(lost.mean()),
        mean_component_patches=float(area.mean() * R * C),
        zero_area_fraction=float((area == 0).mean()),
        image_hot_fraction=float(hot.mean()),
        global_candidate_fraction=float(candidate.mean()),
        unique_fraction=float(unique.mean()),
        ambiguous_fraction=float((candidate - unique).mean()),
        broad_fraction=float((area * R * C > max(10, 4 * inside.sum())).mean()),
    )


def means(rows):
    if not rows:
        return dict(count=0)
    out = {
        key: float(np.mean([r[key] for r in rows]))
        for key in rows[0]
        if key not in ("source", "tick", "box", "variant")
    }
    out["count"], out["source"], out["source_counts"] = len(rows), {}, {}
    for key in rows[0]["source"]:
        values = [r["source"][key] for r in rows if r["source"][key] is not None]
        out["source"][key] = float(np.mean(values)) if values else None
        out["source_counts"][key] = len(values)
    return out


def diagnose(run, pca):
    replay, cfg = run / "replay", load("sm64")
    width, height = cfg["adapter"]["framebuffer"]
    R, C = height // 16, width // 16
    header = json.loads((replay / "header.json").read_text())
    if header["P"] != R * C:
        raise ValueError("Replay must match the configured SM64 framebuffer")
    length = int(np.fromfile(replay / "n.bin", np.int64)[0])
    features = np.memmap(replay / "F.bin", np.float16, "r", shape=(header["capacity"], R * C, 128))
    pre_pca = np.memmap(replay / "pre_pca.bin", np.uint8, "r", shape=(header["capacity"],))
    weights = torch.load(pca, map_location="cpu", weights_only=True)["W_p"].float().numpy()
    norms = np.linalg.norm(weights, axis=0)
    if weights.shape != (768, 128) or not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("PCA must contain finite, nonzero 768 x 128 patch columns")
    scale, basis = 1 / norms, weights / norms
    orthogonality = float(np.max(np.abs(basis.T @ basis - np.eye(128))))
    if orthogonality > 1e-3:
        raise ValueError("PCA columns are not orthogonal; column norms cannot undo whitening")
    y, x = np.indices((R, C))
    ry, rx = (y + 0.5) * 1000 / R, (x + 0.5) * 1000 / C
    results, skipped = [], dict(empty_box=0, incomplete_or_pre_pca=0)
    for line in (run / "teacher.log").read_text().splitlines():
        reply = json.loads(line)
        if reply.get("kind") != "LIVE" or not reply.get("ok") or reply.get("verdict") not in ("keep", "new"):
            continue
        objects, tick = json.loads(reply["result"]).get("targets") or [], int(reply["tag"]["t"])
        if tick < START or not objects or "box_2d" not in objects[0]:
            continue
        if tick + HORIZON >= length or pre_pca[tick : tick + HORIZON + 1].any():
            skipped["incomplete_or_pre_pca"] += 1
            continue
        box = objects[0]["box_2d"]
        y1, x1, y2, x2 = box
        inside = ((ry >= y1) & (ry < y2) & (rx >= x1) & (rx < x2)).ravel()
        if not inside.any():
            skipped["empty_box"] += 1
            continue
        center = ((x1 + x2) / 2000, (y1 + y2) / 2000)
        clip = np.asarray(features[tick : tick + HORIZON + 1], np.float32)
        for name, multiplier in (("whitened", 1), ("unwhitened", scale)):
            results.append(
                dict(
                    tick=tick,
                    support=int(inside.sum()),
                    box=box,
                    variant=name,
                    **measure(clip * multiplier, inside, center, tick, cfg["perception"]["tracker"], R, C),
                )
            )
    return dict(
        run=str(run.resolve()),
        pca=str(pca.resolve()),
        ticks=length,
        grid=[R, C],
        cfg=cfg["perception"]["tracker"],
        subset=dict(start_tick=START, horizon_ticks=HORIZON, templates=len(results) // 2, skipped=skipped),
        method="CPU Tracker, primary box of successful LIVE replies with verdict new/keep; patch centers inside "
        "the half-open box. Complete post-PCA clips only. Each template starts at its sent-frame box center, "
        "with no later teacher corrections. Whitened uses stored fp16 F converted to fp32. Unwhitened scales "
        "every feature/template coordinate by 1 / column_norm(W_p), retaining the same 128 PCA dimensions.",
        deviation="Unwhitened matching changes spec 4.4 cosine geometry; Tracker rules and thresholds are unchanged.",
        denominators="Temporal metrics average all 100 future ticks per template, then templates equally; lost ticks "
        "are included. Source metrics use the sent frame; source_counts excludes undefined values. Full-frame boxes "
        "have no outside/margin metric; empty components have no precision. Ambiguous means a global candidate "
        "meets the floor but fails uniqueness. Broad means component patches > max(10, 4 * source-box support).",
        limitations="Teacher boxes are unverified labels. Source agreement is not future identity; larger temporal "
        "components can be growth or leakage. Higher confidence, fewer lost ticks and unique peaks do not establish "
        "correct tracking or control. Overlapping clips and repeated targets are not independent samples.",
        orthogonality_max_error=orthogonality,
        scale_min_max=[float(scale.min()), float(scale.max())],
        summary={
            name: {
                group: means([r for r in results if r["variant"] == name and lo <= r["support"] <= hi])
                for group, lo, hi in (("all", 1, R * C), ("small", 1, 3), ("medium", 4, 9), ("large", 10, R * C))
            }
            for name in ("whitened", "unwhitened")
        },
        templates=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CPU comparison of specified and unwhitened tracker geometry on SM64.")
    parser.add_argument("run", type=Path, help="Run directory containing replay/, teacher.log and pca.pt")
    parser.add_argument("--pca", type=Path, help="Override the run's pca.pt")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    result = diagnose(args.run, args.pca or args.run / "pca.pt")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({k: v for k, v in result.items() if k != "templates"}, indent=2, allow_nan=False))
