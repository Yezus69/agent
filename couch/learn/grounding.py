import json

import numpy as np

from couch.memory.replay import TABLES
from couch.perception.tracker import Tracker

CACHE_SIZE = 4096


def box_target(box, R, C):
    y1, x1, y2, x2 = box
    ry, rx = (np.arange(R) + 0.5) * 1000 / R, (np.arange(C) + 0.5) * 1000 / C
    return (((ry >= y1) & (ry < y2))[:, None] & ((rx >= x1) & (rx < x2))[None]).ravel().astype(np.float32)


def sources(contracts, macros, goals):
    contracts = np.zeros(0, np.dtype(TABLES["contracts"])) if contracts is None else contracts
    if macros is None or not len(macros):
        return contracts
    ids = np.flatnonzero((macros["instance"] > 0) & (macros["instance"] < len(goals)))
    ids = ids[goals["valid"][macros["instance"][ids]] > 0]
    kept, g = np.zeros(len(ids), contracts.dtype), goals[macros["instance"][ids]]
    for k in ("sent_frame_t", "boxes", "tgt_feats", "tgt_valid"):
        kept[k] = macros[k][ids]
    kept["proposal_id"], kept["e_g"], kept["type"] = -2 - ids, g["encoder_inputs"][:, :256], g["type"]
    return np.concatenate([contracts, kept])


def labels(win, rows, cfg, burnin, reset_ticks=(), cache=None):
    B, W, P = win["F"].shape[:3]
    shape = (B, W - burnin)
    out = dict(patch_target=np.zeros((*shape, P), np.float32), visible=np.zeros(shape, np.float32))
    out.update(ground_valid=np.zeros(shape, bool), ground_id=np.full(shape, -1, np.int64))
    out.update(ground_e_g=np.zeros((*shape, 256), np.float32), ground_type=np.zeros((*shape, 8), np.float32))
    if rows is None or not len(rows):
        return out
    width, height = cfg["adapter"]["framebuffer"]
    R = int(round((P * height / width) ** 0.5))
    C, horizon = P // R, int(cfg["student"]["grounder"]["propagate_labels_s"] * cfg["runtime"]["tick_hz"])
    tracks = None
    if cache is not None:
        signature = R, C, json.dumps(cfg["perception"]["tracker"], sort_keys=True)
        if cache.get("config") != signature:
            cache.clear()
            cache.update(config=signature, tracks={})
        tracks = cache["tracks"]
    rows = rows[rows["tgt_valid"][:, 0] > 0]
    rows = rows[np.lexsort((rows["proposal_id"], rows["sent_frame_t"]))]
    reset_ticks = np.asarray(reset_ticks, np.int64)
    rr, cc = np.indices((R, C)).reshape(2, -1)
    for b, ticks in enumerate(win["t"]):
        candidates = rows[(rows["sent_frame_t"] <= ticks[-1]) & (rows["sent_frame_t"] + horizon >= ticks[burnin])]
        for row in candidates:
            start = int(np.searchsorted(ticks, row["sent_frame_t"]))
            if ticks[start] != row["sent_frame_t"] or win["pre_pca"][b, start]:
                continue
            box = box_target(row["boxes"][0], R, C)
            if not box.any():
                continue
            stop = min(W, start + horizon + 1)
            bad = win["pre_pca"][b, start:stop].astype(bool)
            bad[1:] |= (np.diff(ticks[start:stop]) != 1) | np.isin(ticks[start + 1 : stop], reset_ticks)
            if bad.any():
                stop = start + int(np.flatnonzero(bad)[0])
            if stop <= burnin:
                continue
            key = int(row["sent_frame_t"]), row["boxes"][0].tobytes()
            track = None if tracks is None else tracks.get(key)
            if track is None or len(track) < stop - start:
                y1, x1, y2, x2 = row["boxes"][0] / 1000
                tracker = Tracker(cfg["perception"]["tracker"], R, C)
                tracker.set(
                    0,
                    win["F"][b, start, box > 0].astype(np.float32).mean(0),
                    ((x1 + x2) / 2, (y1 + y2) / 2),
                    ticks[start],
                    None,
                )
                track = np.zeros((stop - start, 3), np.uint16)
                for j in range(start + 1, stop):
                    tracker.update(win["F"][b, j], ticks[j])
                    track[j - start] = (
                        min(int(tracker.cy[0] * R), R - 1),
                        min(int(tracker.cx[0] * C), C - 1),
                        tracker.lost[0],
                    )
                if tracks is not None:
                    tracks[key] = track
                    if len(tracks) > CACHE_SIZE:
                        tracks.pop(next(iter(tracks)))
            lo = max(start, burnin)
            ix = (b, slice(lo - burnin, stop - burnin))
            state = track[lo - start : stop - start]
            target = ((abs(rr - state[:, :1]) <= 1) & (abs(cc - state[:, 1:2]) <= 1)).astype(np.float32)
            if lo == start:
                target[0] = box
            valid = state[:, 2] == 0
            out["ground_id"][ix], out["ground_e_g"][ix] = row["proposal_id"], row["e_g"]
            out["ground_type"][ix] = np.eye(8, dtype=np.float32)[row["type"]]
            out["ground_valid"][ix] = out["visible"][ix] = valid
            out["patch_target"][ix] = np.where(valid[:, None], target / target.sum(1, keepdims=True), 0)
    return out
