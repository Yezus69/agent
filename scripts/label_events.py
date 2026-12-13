"""Pure-pixel (H1) event labeler for shared CAWL transition folders (SM64).

Contract (Astra [0084]/[0093]):
  python -m scripts.label_events --input FOLDER --game sm64 --gpu 0 [--audit]
Reads:
  FOLDER/rgb.npy          uint8 [T+1, N, H, W, 3] (frame before pad[0] through post-pad[T-1] frame)
  FOLDER/transitions.npz  contains first [T+1, N] bool (external episode starts only)
Writes:
  FOLDER/events.npy       float32 [T, N, 5] columns = [obj_pos, obj_neg, prog_pos, hurt, dead]
                          events[t] = effect of pad[t] on RGB[t+1] vs RGB[t], backdated to exact first changed frame.
                          Zero labels emitted across first[t+1] == True. All values >= 0 or NaN if unreadable.
  FOLDER/events_meta.json explicit diagnostic provenance + readability stats + active-window audit.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

COLS = ("obj_pos", "obj_neg", "prog_pos", "hurt", "dead")


def _no_first_between(first: np.ndarray, b: int, k_start: int, k_end: int) -> bool:
    """True iff there is no external episode boundary in (k_start, k_end]."""
    if k_start < 0 or k_end >= len(first) or k_end <= k_start:
        return False
    return not bool(first[k_start + 1 : k_end + 1, b].any())


def _read_meter_wide_one(mr, frame: np.ndarray, y_pad_down: int = 90) -> int:
    """Scan MeterReader template over both top HUD slot and vertical slide-in zone (fixes 10-15t first-hit lag)."""
    h, w = frame.shape[:2]
    x, y, size, width, height = mr.box
    side = max(8, round(size * w / width))
    radius = side // 2
    left, top = round(x * w / width) - radius, round(y * h / height) - radius
    right = left + side + 2 * radius
    bottom = top + side + 2 * radius + round(y_pad_down * h / height)
    window = cv2.copyMakeBorder(
        frame[max(0, top) : min(h, bottom), max(0, left) : min(w, right)],
        max(0, -top),
        max(0, bottom - h),
        max(0, -left),
        max(0, right - w),
        cv2.BORDER_CONSTANT,
    )
    grid = mr.template.shape[0]
    wh, ww = window.shape[:2]
    scale = grid / float(side)
    gh, gw = max(grid, round(wh * scale)), max(grid, round(ww * scale))
    grey = cv2.resize(window, (gw, gh), interpolation=cv2.INTER_AREA).astype(np.float32).mean(-1)
    dx = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    dy = cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    edges = np.stack((dx, dy), -1) / np.sqrt(dx * dx + dy * dy + 16)[..., None]
    _, score, _, (u, v) = cv2.minMaxLoc(cv2.matchTemplate(edges, mr.template, cv2.TM_CCORR))
    col, row = round(u / scale), round(v / scale)
    crop = cv2.resize(window[row : row + side, col : col + side], (size, size), interpolation=cv2.INTER_AREA)
    rgb = cv2.resize(crop, mr.mask.shape[::-1], interpolation=cv2.INTER_AREA).astype(np.float32)
    light = rgb.mean(-1, keepdims=True)
    color = rgb / np.maximum(1, np.linalg.norm(rgb, axis=-1, keepdims=True))
    feature = (np.concatenate((color, light / (48 + light.mean())), -1) * mr.mask[..., None]).ravel()
    feat = feature / np.maximum(1, np.linalg.norm(feature))
    logits = feat @ mr.weight.T + mr.bias
    order = np.argsort(logits)[-2:]
    top_i = int(order[1])
    gap = float(logits[order[1]] - logits[order[0]])
    known = (score > mr.floor) and (
        (bool(mr.supported[top_i]) and (gap > float(mr.margin[top_i])))
        or ((not bool(mr.supported[top_i])) and (top_i <= mr.units) and (gap > 1.8))
    )
    return top_i if known else -1


def _read_meter_wide_batch(mr, frames: np.ndarray, pool: ThreadPoolExecutor, y_pad_down: int = 90) -> np.ndarray:
    futs = [pool.submit(_read_meter_wide_one, mr, frames[i], y_pad_down) for i in range(len(frames))]
    return np.array([f.result() for f in futs], dtype=np.int16)


@torch.inference_mode()
def label_sm64_events(
    rgb: np.ndarray,
    first: np.ndarray,
    device: torch.device,
    ready: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Pure-pixel SM64 event labeling with exact first-change backdating & slide-in health detection."""
    from couch.agent.hud import Ledger, MeterReader, Pain, Reader, SCENES, SHOWN, split
    from couch.configs import load as load_cfg

    t_plus, n = rgb.shape[:2]
    t_len = t_plus - 1
    events = np.zeros((t_len, n, 5), dtype=np.float32)

    root = Path(__file__).resolve().parents[1]
    cfg = load_cfg("sm64")["senses"]
    sdir = root / cfg["dir"]
    counters = Reader(str(sdir / cfg["reader"]), device)
    meter = MeterReader(str(root / cfg["meter"]))

    # hold=2 catches rapid consecutive coins (e.g. 0->1->2) with 0-tick lag while rejecting 1-frame glitches
    ledger = Ledger(n, hold=2, star_hold=4, star_sure=8, gap=120, calibrate=min(80, max(2, t_len // 2)))
    pain = Pain(n, hold=2, need=2, init_ref=8)
    menu_i = SCENES.index("menu")
    shown_coins_i = SHOWN.index("coins")
    shown_stars_i = SHOWN.index("stars")
    shown_lives_i = SHOWN.index("lives")

    # Track age since last external reset so mid-episode clips calibrate pre-existing damage cleanly
    age = np.zeros(n, dtype=np.int32)
    prev_lives = np.full(n, -1, dtype=np.int32)
    lives_cand = np.full(n, -1, dtype=np.int32)
    lives_run = np.zeros(n, dtype=np.int32)
    lives_start_k = np.full(n, -1, dtype=np.int64)
    zero_health_run = np.zeros(n, dtype=np.int32)
    zero_health_start_k = np.full(n, -1, dtype=np.int64)
    dead_fired_in_ep = np.zeros(n, dtype=bool)

    stats = {
        "active_frames": 0,
        "coins_readable": 0,
        "stars_readable": 0,
        "lives_readable": 0,
        "health_visible": 0,
        "fade_frames": 0,
    }

    def _decode_digits(d_arr: np.ndarray) -> np.ndarray:
        out = np.full(len(d_arr), -1, dtype=np.int32)
        for i in range(len(d_arr)):
            v, cnt, ok, ended = 0, 0, True, False
            for c in d_arr[i]:
                c = int(c)
                if c == 10:
                    ended = True
                elif ended:
                    ok = False
                    break
                else:
                    v = v * 10 + c
                    cnt += 1
            if ok and cnt > 0:
                out[i] = v
        return out

    amp_on = device.type == "cuda"
    with ThreadPoolExecutor(max_workers=8) as pool:
        for k in range(t_plus):
            fr = np.array(rgb[k], copy=True)
            f_k = first[k]
            if f_k.any():
                age[f_k] = 0
                prev_lives[f_k] = -1
                lives_cand[f_k] = -1
                lives_run[f_k] = 0
                lives_start_k[f_k] = -1
                zero_health_run[f_k] = 0
                zero_health_start_k[f_k] = -1
                dead_fired_in_ep[f_k] = False

            lum = fr.mean(axis=(1, 2, 3))
            lum_std = fr.std(axis=(1, 2, 3))
            is_fade = (lum < 14.0) | (lum > 232.0) | (lum_std < 18.0)

            fr_gpu = torch.from_numpy(fr).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                logits = counters.head(fr_gpu)
            parts = split(logits.float())
            arg = {key: val.argmax(-1).cpu().numpy() for key, val in parts.items()}
            scene = arg["scene"]
            shown = arg["shown"].astype(bool)
            is_menu = (scene == menu_i) & (~is_fade)
            dark = is_fade | is_menu

            coins = np.where(shown[:, shown_coins_i] & (~dark), _decode_digits(arg["coins"]), -1)
            stars = np.where(shown[:, shown_stars_i] & (~dark), _decode_digits(arg["stars"]), -1)
            lives = np.where(shown[:, shown_lives_i] & (~dark), _decode_digits(arg["lives"]), -1)
            visible_coins = shown[:, shown_coins_i] & (~dark)

            # Reset ledger on external boundaries
            ledger.reset(f_k)
            evs = ledger.step(k, coins, stars, visible_coins, dark)
            for b, k_src, kind, amt in evs:
                t_idx = int(k_src) - 1
                if 0 <= t_idx < t_len and _no_first_between(first, b, t_idx, k):
                    if kind == "coin":
                        events[t_idx, b, 2] += float(amt)
                    else:
                        events[t_idx, b, 0] += float(amt)

            # Wide-window health meter catches slide-in hits on frame 0 (fixes 10-15t lag)
            lv = _read_meter_wide_batch(meter, fr, pool, y_pad_down=90)
            # Mid-episode calibration: if meter is already visible on initial clip frames (age <= 2), adopt starting ref silently
            pre_ref = pain.ref.copy()
            lost, back = pain.step(lv, f_k, dark)
            for b in np.flatnonzero(lost > 0):
                k_src = int(k - int(back[b]))
                t_idx = k_src - 1
                # Suppress fake initial drop when a clip starts mid-episode already injured (within first 3 frames)
                if age[b] <= 3 and k_src <= 2:
                    continue
                if 0 <= t_idx < t_len and _no_first_between(first, b, t_idx, k):
                    events[t_idx, b, 3] += float(lost[b])

            # Death detection from BOTH confirmed 0-wedge power meter (after prior injury/visible meter) AND confirmed lives drop (4 frames)
            for b in range(n):
                if f_k[b]:
                    continue
                if (not dark[b]) and lv[b] == 0 and (1 <= pre_ref[b] <= 7):
                    if zero_health_run[b] == 0:
                        zero_health_start_k[b] = k
                    zero_health_run[b] += 1
                    if zero_health_run[b] == 3 and (not dead_fired_in_ep[b]):
                        t_idx = int(zero_health_start_k[b]) - 1
                        if 0 <= t_idx < t_len and _no_first_between(first, b, t_idx, k):
                            events[t_idx, b, 4] += 1.0
                            dead_fired_in_ep[b] = True
                else:
                    zero_health_run[b] = 0
                    zero_health_start_k[b] = -1

                v = int(lives[b])
                if v >= 0:
                    if v == lives_cand[b]:
                        lives_run[b] += 1
                    else:
                        lives_cand[b] = v
                        lives_run[b] = 1
                        lives_start_k[b] = k
                    if lives_run[b] >= 4:
                        if prev_lives[b] >= 0 and (v == prev_lives[b] - 1 or (prev_lives[b] <= 1 and v >= 3)):
                            if not dead_fired_in_ep[b]:
                                t_idx = int(lives_start_k[b]) - 1
                                if 0 <= t_idx < t_len and _no_first_between(first, b, t_idx, k):
                                    events[t_idx, b, 4] += 1.0
                                    dead_fired_in_ep[b] = True
                            else:
                                dead_fired_in_ep[b] = False
                        prev_lives[b] = v

            if ready is not None and k < len(ready):
                act = ready[k]
                if act.any():
                    stats["active_frames"] += int(act.sum())
                    stats["coins_readable"] += int((coins[act] >= 0).sum())
                    stats["stars_readable"] += int((stars[act] >= 0).sum())
                    stats["lives_readable"] += int((lives[act] >= 0).sum())
                    stats["health_visible"] += int((lv[act] >= 0).sum())
                    stats["fade_frames"] += int(is_fade[act].sum())

            age += 1

    events[first[1:]] = 0.0
    af = max(1, stats["active_frames"])
    meta = {
        "game": "sm64",
        "diagnostic_pretrained_pixel_cnn": True,
        "reader_files": {"counters": cfg["reader"], "meter": cfg["meter"]},
        "reader_note": (
            "Pure-pixel (H1) SM64 diagnostic HUD reader (pretrained reader.pt CNN + wide-window pain-reader.npz "
            "scanning y_pad_down=90 to eliminate 10-15t slide-in lag; coin hold=2 exact k_src backdating; "
            "dead from 0-wedge health OR lives drop). Pretrained for SM64 -> use as diagnostic/auxiliary event channel, "
            "NOT the sole general game-agnostic objective."
        ),
        "active_readability": {
            "active_frames": stats["active_frames"],
            "coins_pct": round(100.0 * stats["coins_readable"] / af, 2),
            "stars_pct": round(100.0 * stats["stars_readable"] / af, 2),
            "lives_pct": round(100.0 * stats["lives_readable"] / af, 2),
            "health_visible_pct": round(100.0 * stats["health_visible"] / af, 2),
            "fade_pct": round(100.0 * stats["fade_frames"] / af, 2),
        },
    }
    return events, meta


def _summarize(ev: np.ndarray) -> dict:
    return {
        c: round(float(np.nansum(ev[..., i])), 2) for i, c in enumerate(COLS)
    } | {"nan_count": int(np.isnan(ev).sum())}


def run_audit(
    rgb: np.ndarray,
    first: np.ndarray,
    device: torch.device,
    fwd_ev: np.ndarray,
    ready: np.ndarray | None = None,
) -> dict:
    """Reversal + unordered frame-shuffle falsification audit on the ACTIVE play window (where events occur)."""
    t_plus, n = rgb.shape[:2]
    if ready is not None and ready.any():
        t_start = max(0, int(np.where(ready.any(axis=1))[0][0]) - 20)
    else:
        ev_t = np.where((fwd_ev > 0).any(axis=(1, 2)))[0]
        t_start = max(0, int(ev_t[0]) - 20) if len(ev_t) else 0
    t_end = min(t_plus, t_start + 400)
    # Pick bodies with most events in [t_start, t_end)
    ev_per_body = np.nansum(fwd_ev[t_start : t_end - 1], axis=(0, 2))
    order = np.argsort(-ev_per_body)
    b_idx = np.sort(order[: min(n, 8)])

    rgb_s = np.array(rgb[t_start:t_end, b_idx], copy=True)
    first_s = first[t_start:t_end, b_idx].copy()
    first_s[0] = True

    rgb_rev = rgb_s[::-1].copy()
    first_rev = np.zeros_like(first_s)
    first_rev[0] = True
    ev_rev, _ = label_sm64_events(rgb_rev, first_rev, device)

    rng = np.random.default_rng(12345)
    perm = rng.permutation(len(rgb_s))
    rgb_shuf = rgb_s[perm].copy()
    ev_shuf, _ = label_sm64_events(rgb_shuf, first_rev, device)

    return {
        "slice_t": [int(t_start), int(t_end)],
        "bodies": [int(b) for b in b_idx],
        "forward_slice": _summarize(fwd_ev[t_start : t_end - 1, b_idx]),
        "reversed_slice": _summarize(ev_rev),
        "shuffled_slice": _summarize(ev_shuf),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--game", default="sm64", choices=("sm64",))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--audit", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    rgb_path = args.input / "rgb.npy"
    tr_path = args.input / "transitions.npz"
    rgb = np.load(rgb_path, mmap_mode="r")
    ready = None
    if tr_path.exists():
        tr = np.load(tr_path)
        first = np.asarray(tr["first"], dtype=bool)
        if "ready" in tr.files:
            ready = np.asarray(tr["ready"], dtype=bool)
    else:
        first = np.zeros(rgb.shape[:2], dtype=bool)
        first[0] = True

    if rgb.ndim != 5 or len(first) != len(rgb):
        raise ValueError(f"Expected rgb [T+1,N,H,W,3] and first [T+1,N], got {rgb.shape} and {first.shape}")

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    events, meta = label_sm64_events(rgb, first, device, ready=ready)

    assert events.shape == (rgb.shape[0] - 1, rgb.shape[1], 5)
    finite = np.isfinite(events)
    assert (events[finite] >= 0.0).all(), "Negative event value detected!"
    assert (events[first[1:]] == 0.0).all(), "Non-zero event across external first boundary!"

    out_path = args.input / "events.npy"
    np.save(out_path, events)
    meta["columns"] = list(COLS)
    meta["shape"] = list(events.shape)
    meta["totals"] = _summarize(events)
    meta["wall_s"] = round(time.time() - t0, 2)
    if args.audit:
        meta["audit"] = run_audit(rgb, first, device, events, ready=ready)
    (args.input / "events_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[label_events sm64] {args.input.name} shape={events.shape} totals={meta['totals']} read={meta['active_readability']} ({meta['wall_s']}s)", flush=True)
    if args.audit:
        print("  AUDIT:", json.dumps(meta["audit"]), flush=True)


if __name__ == "__main__":
    main()
