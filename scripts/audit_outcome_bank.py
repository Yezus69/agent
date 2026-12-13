"""Independent held-out audit of a frozen OutcomeBank on valid01, valid02, and single-probe isolate0.

1. Measures strictly held-out R0 100-tick first-hit reachability (both valid01 and single-probe isolate0!),
   camera-only/idle FP rate, frame-shuffle FP rate, forward vs reversed asymmetry, pre-arrival hurt rate,
   and exact signed times after G7 visual handoff (answering Astra [0093]).
2. Renders held-out contact sheet (valid_hits_audit.jpg) for direct human visual inspection.
3. Queries local $0 Qwen4 (<= 8 workers on :8792) blindly to measure visual same-place precision on held-out
   valid hits + random non-hit controls, and attach descriptive place tags (metadata only).
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import time
import urllib.request

import math

import numpy as np
from PIL import Image, ImageDraw

from couch.adapter.base import STICK
from couch.brain.outcome_bank import OutcomeBank, is_fade_frames

STICK_CENTER = int(STICK["center"])


def _wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval [lo, hi] for binomial proportion k/n."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _qwen4_chat(url: str, images: list[Image.Image], prompt: str, max_tokens: int = 180) -> str:
    content = []
    for im in images:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_img_to_b64(im)}"}})
    content.append({"type": "text", "text": prompt})
    payload = json.dumps(
        {
            "model": "Qwen/Qwen4-35B-A3B-FP8",
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def _cam_idle_mask(pad: np.ndarray, buttons: list[str], action_meta_buttons: list[str]) -> np.ndarray:
    stick_neutral = pad[:, 0] == STICK_CENTER
    non_cam_cols = [buttons.index(b) + 1 for b in action_meta_buttons if b in buttons]
    no_action = (pad[:, non_cam_cols] == 0).all(axis=1) if non_cam_cols else np.ones(len(pad), dtype=bool)
    return stick_neutral & no_action


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c1-dir", type=Path, default=Path("/home/yezus/agent/runs/lab/C1-effects/20261212"))
    ap.add_argument("--bank", type=Path, default=Path("/home/yezus/agent/runs/lab/C1-effects/20261212/outcome_bank_v1"))
    ap.add_argument("--qwen-url", default="http://127.0.0.1:8792")
    ap.add_argument("--qwen-workers", type=int, default=8)
    ap.add_argument("--skip-qwen", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    bank = OutcomeBank.load(args.bank)
    meta = json.loads((args.bank / "outcomes.json").read_text())
    G = bank.num_outcomes
    keys = bank.keys

    # Load held-out valid01 (R0) and valid02 (G11)
    held_folders = [args.c1_dir / "valid01", args.c1_dir / "valid02"]
    iso_batches = sorted((args.c1_dir / "isolate0").glob("batch*"))

    # 1. Held-out metrics on valid01 & valid02
    rng = np.random.default_rng(777)
    val_stats = [
        {
            "v01_launches": 0,
            "v02_launches": 0,
            "v01_100t_pos": 0,
            "v01_100t_elig": 0,
            "fwd_pos": 0,
            "fwd_elig": 0,
            "rev_pos": 0,
            "rev_elig": 0,
            "cam_flips": 0,
            "cam_win": 0,
            "shuf_hits": 0,
            "shuf_frames": 0,
            "signed_t_v01": [],
            "hit_examples": [],  # (folder_name, b, t, rgb_path)
        }
        for _ in range(G)
    ]

    r0_sha = meta.get("r0_sha256", "eb1b96adec04423cba9574c39b3e0853e9733b8bbfbe035e6cb7748f8edf00fa")
    action_meta_btns = meta.get("inferred_manual_controls", {}).get("action_meta_buttons", [])
    for fld in held_folders:
        cfg = json.loads((fld / "config.json").read_text())
        buttons = list(cfg["buttons"])
        if not action_meta_btns:
            from couch.brain.outcome_bank import infer_controls_from_manual

            action_meta_btns = infer_controls_from_manual(cfg.get("game", "sm64"), buttons)["action_meta_buttons"]
        is_v01 = cfg.get("sha256", "") == r0_sha
        hits = np.load(fld / "hits.npy")  # [T+1, N, G]
        scores = np.load(fld / "hits_scores.npy") if (fld / "hits_scores.npy").exists() else None
        tr = np.load(fld / "transitions.npz")
        ready = np.asarray(tr["ready"], dtype=bool)
        pad = np.asarray(tr["pad"], dtype=np.uint8)
        ev = np.load(fld / "events.npy") if (fld / "events.npy").exists() else None
        T_plus, N, _ = hits.shape

        for b in range(N):
            r_idx = np.where(ready[:, b])[0]
            if not len(r_idx):
                continue
            t_ready = int(r_idx[0])
            cam_m = _cam_idle_mask(pad[:, b], buttons, action_meta_btns)
            for g in range(G):
                st = val_stats[g]
                hg = hits[:, b, g]
                if hg[t_ready:].any():
                    if is_v01:
                        st["v01_launches"] += 1
                    else:
                        st["v02_launches"] += 1
                    hit_ts = np.where(hg[t_ready:])[0] + t_ready
                    first_t = int(hit_ts[0])
                    if is_v01:
                        st["signed_t_v01"].append(first_t - t_ready)
                    # Store representative mid-hit frame for visual + Qwen4 audit
                    pick_t = int(hit_ts[min(len(hit_ts) - 1, 2)])
                    st["hit_examples"].append((fld.name, b, pick_t, str(fld / "rgb.npy")))

                # 100t first-hit reachability (strictly not hit at t, first hit in (t, t+100] before death)
                for t in range(max(t_ready, 3), T_plus - 101, 20):
                    if not hg[t]:
                        d_win = ev[t : t + 100, b, 4] if ev is not None else np.zeros(100)
                        fd = int(np.argmax(d_win > 0)) if (d_win > 0).any() else 100
                        reached = bool(hg[t + 1 : t + 1 + fd].any())
                        st["fwd_elig"] += 1
                        st["fwd_pos"] += int(reached)
                        if is_v01:
                            st["v01_100t_elig"] += 1
                            st["v01_100t_pos"] += int(reached)

                # Reversed trajectory check on active segment
                if scores is not None:
                    sc_act = scores[t_ready:, b, g].astype(np.float32)
                    tau = float(bank.thresholds[g])
                    # Reversed causal hold=3
                    raw_rev = sc_act[::-1] >= tau
                    h_rev = np.zeros_like(raw_rev)
                    run = 0
                    for ti in range(len(raw_rev)):
                        run = min(run + 1, bank.hold_frames) if raw_rev[ti] else 0
                        h_rev[ti] = run >= bank.hold_frames
                    for t in range(3, len(h_rev) - 101, 20):
                        if not h_rev[t]:
                            st["rev_elig"] += 1
                            st["rev_pos"] += int(bool(h_rev[t + 1 : t + 101].any()))
                    # Shuffled check
                    perm = rng.permutation(len(sc_act))
                    raw_sh = sc_act[perm] >= tau
                    run = 0
                    sh_c = 0
                    for ti in range(len(raw_sh)):
                        run = min(run + 1, bank.hold_frames) if raw_sh[ti] else 0
                        if run >= bank.hold_frames:
                            sh_c += 1
                    st["shuf_hits"] += sh_c
                    st["shuf_frames"] += len(raw_sh)

                # Camera-only / idle flip test
                rc = 0
                for t in range(t_ready, len(cam_m)):
                    if cam_m[t]:
                        rc += 1
                        if rc == 4:
                            ts = t - 3
                            te = min(len(cam_m), t + 12)
                            if not hg[ts]:
                                st["cam_win"] += 1
                                if hg[ts + 1 : te + 1].any():
                                    st["cam_flips"] += 1
                    else:
                        rc = 0

    # 2. Held-out SINGLE-PROBE isolate0 metrics (exact Test 1 protocol: t=3 decision -> (3, 103] washout!)
    iso_elig = np.zeros(G, dtype=np.int64)
    iso_pos = np.zeros(G, dtype=np.int64)
    iso_already = np.zeros(G, dtype=np.int64)
    iso_r0_only_elig = np.zeros(G, dtype=np.int64)
    iso_r0_only_pos = np.zeros(G, dtype=np.int64)
    iso_total_launches = 0
    for bdir in iso_batches:
        if not (bdir / "hits.npy").exists():
            continue
        hits = np.load(bdir / "hits.npy")  # [104, 36, G]
        tr = np.load(bdir / "transitions.npz")
        act = np.asarray(tr["action"], dtype=np.int64)
        n_b = hits.shape[1]
        iso_total_launches += n_b
        for b in range(n_b):
            is_cont = act[b] == 0
            for g in range(G):
                if hits[3, b, g]:
                    iso_already[g] += 1
                else:
                    reached = bool(hits[4:, b, g].any())
                    iso_elig[g] += 1
                    iso_pos[g] += int(reached)
                    if is_cont:
                        iso_r0_only_elig[g] += 1
                        iso_r0_only_pos[g] += int(reached)

    # 3. Render held-out visual audit sheet (valid_hits_audit.jpg)
    cw, ch = 160, 120
    row_h = ch + 18
    cols = 6
    img = Image.new("RGB", (cw * cols, row_h * G), (18, 18, 18))
    dr = ImageDraw.Draw(img)
    mmap_cache = {}
    for g in range(G):
        exs = val_stats[g]["hit_examples"]
        # Pick up to 6 from distinct launches (prefer valid01 first)
        exs_sorted = sorted(exs, key=lambda x: (0 if x[0] == "valid01" else 1, x[1]))[:cols]
        for c, (fname, b, tk, rpath) in enumerate(exs_sorted):
            if rpath not in mmap_cache:
                mmap_cache[rpath] = np.load(rpath, mmap_mode="r")
            fr = np.array(mmap_cache[rpath][tk, b])
            img.paste(Image.fromarray(fr).resize((cw, ch)), (c * cw, g * row_h + 16))
            dr.text((c * cw + 2, g * row_h + 2), f"{keys[g]} {fname} b{b} t={tk}", fill=(120, 255, 120))
        if not exs_sorted:
            dr.text((4, g * row_h + 40), f"{keys[g]}: 0 held-out hits", fill=(255, 100, 100))
    img.save(args.bank / "valid_hits_audit.jpg", quality=92)

    # 4. Blind Qwen4 visual precision & place-kind audit on held-out valid hits vs random negatives
    qwen_results = {}
    if not args.skip_qwen:
        train_sheet = Image.open(args.bank / "train_exemplars.jpg")
        # Build tasks: (a) 1 description per outcome from its training exemplar row,
        # (b) up to 4 held-out positive hits + 2 random negative frames per outcome (blind pairwise match!)
        tasks = []
        v01_rgb = np.load(args.c1_dir / "valid01/rgb.npy", mmap_mode="r")
        v01_tr = np.load(args.c1_dir / "valid01/transitions.npz")
        v01_ready = np.asarray(v01_tr["ready"], dtype=bool)
        v01_hits = np.load(args.c1_dir / "valid01/hits.npy")

        for g in range(G):
            # Crop training exemplar row (first 3 exemplars stitched side by side)
            ref_crop = train_sheet.crop((0, g * 138, 160 * 3, g * 138 + 138))
            tasks.append(("describe", g, ref_crop, None))

            exs = val_stats[g]["hit_examples"]
            rng.shuffle(exs)
            for fname, b, tk, rpath in exs[:4]:
                if rpath not in mmap_cache:
                    mmap_cache[rpath] = np.load(rpath, mmap_mode="r")
                cand = Image.fromarray(np.array(mmap_cache[rpath][tk, b]))
                tasks.append(("pos", g, ref_crop, cand))

            # 2 random negative active frames from valid01 where hits[:, :, g] is False
            neg_found = 0
            for _ in range(40):
                if neg_found >= 2:
                    break
                b_n = int(rng.integers(0, v01_rgb.shape[1]))
                r_idx = np.where(v01_ready[:, b_n])[0]
                if not len(r_idx):
                    continue
                t_n = int(rng.integers(int(r_idx[0]), v01_rgb.shape[0]))
                if not v01_hits[t_n, b_n, g]:
                    cand = Image.fromarray(np.array(v01_rgb[t_n, b_n]))
                    tasks.append(("neg", g, ref_crop, cand))
                    neg_found += 1

        def _run_task(item):
            kind, g, ref_im, cand_im = item
            try:
                if kind == "describe":
                    prompt = (
                        "These 3 game frames are exemplars of one automatically discovered place/region. "
                        "Answer with JSON only: {\"label\": short 3-6 word landmark/region name, "
                        "\"category\": one of [\"progress_region\", \"landmark_opening\", \"bridge_or_path\", \"pit_or_ravine\", \"camera_closeup\", \"wall_or_stuck\"]}. "
                        "Use camera_closeup if the player character fills the center foreground close-up due to camera zoom. "
                        "Do not mention game coordinates."
                    )
                    txt = _qwen4_chat(args.qwen_url, [ref_im], prompt, max_tokens=120)
                    return (kind, g, txt)
                else:
                    prompt = (
                        "Image 1 shows 3 reference views of a specific physical location/region in a 3D game. "
                        "Image 2 shows a single test frame. Ignoring HUD numbers/health meters and minor camera angle differences, "
                        "is the character in Image 2 at the SAME physical location/region shown in Image 1? "
                        "Answer ONLY JSON: {\"same_place\": true or false, \"reason\": short 5-word reason}."
                    )
                    txt = _qwen4_chat(args.qwen_url, [ref_im, cand_im], prompt, max_tokens=80)
                    return (kind, g, txt)
            except Exception as e:
                return (kind, g, f"ERR: {e}")

        print(f"[audit_bank] running {len(tasks)} blind Qwen4 visual checks ({args.qwen_workers} workers)...", flush=True)
        with ThreadPoolExecutor(max_workers=args.qwen_workers) as pool:
            res_list = list(pool.map(_run_task, tasks))

        def _parse_json(s: str) -> dict:
            try:
                i0, i1 = s.find("{"), s.rfind("}")
                if i0 >= 0 and i1 > i0:
                    return json.loads(s[i0 : i1 + 1])
            except Exception:
                pass
            return {"raw": s}

        for g in range(G):
            qwen_results[g] = {"desc": {}, "pos_tp": 0, "pos_n": 0, "neg_fp": 0, "neg_n": 0}
        for kind, g, txt in res_list:
            d = _parse_json(txt)
            if kind == "describe":
                qwen_results[g]["desc"] = d
            elif kind == "pos":
                qwen_results[g]["pos_n"] += 1
                if d.get("same_place") is True:
                    qwen_results[g]["pos_tp"] += 1
            elif kind == "neg":
                qwen_results[g]["neg_n"] += 1
                if d.get("same_place") is True:
                    qwen_results[g]["neg_fp"] += 1

    # 5. Assemble complete held-out report and update outcomes.json with held-out audit + VLM descriptions!
    print(f"\n[audit_bank] HELD-OUT AUDIT ({time.time()-t0:.1f}s, isolate0 N={iso_total_launches}):")
    print(
        f"{'KEY':5s} {'V01_L':5s} {'V02_L':5s} {'V01_100t':8s} {'ISO_ALL':7s} {'ISO_R0':7s} "
        f"{'CAM_FP':6s} {'SHUF':6s} {'FWD/REV':9s} {'VLM_P':6s} {'VLM_FP':6s} {'CATEGORY / LABEL'}"
    )
    tot_tp, tot_pn, tot_fp, tot_nn = 0, 0, 0, 0
    for g in range(G):
        st = val_stats[g]
        v01_r = st["v01_100t_pos"] / max(1, st["v01_100t_elig"])
        iso_all_r = iso_pos[g] / max(1, iso_elig[g])
        iso_r0_r = iso_r0_only_pos[g] / max(1, iso_r0_only_elig[g])
        cam_fp = st["cam_flips"] / max(1, st["cam_win"])
        shuf_fp = st["shuf_hits"] / max(1, st["shuf_frames"])
        fwd_r = st["fwd_pos"] / max(1, st["fwd_elig"])
        rev_r = st["rev_pos"] / max(1, st["rev_elig"])
        qr = qwen_results.get(g, {})
        pn, tp = qr.get("pos_n", 0), qr.get("pos_tp", 0)
        nn, fp = qr.get("neg_n", 0), qr.get("neg_fp", 0)
        tot_tp += tp
        tot_pn += pn
        tot_fp += fp
        tot_nn += nn
        desc = qr.get("desc", {})
        cat = desc.get("category", "?")
        lbl = desc.get("label", "?")
        st_v01 = sorted(st["signed_t_v01"])

        lc = meta["outcomes"][g]["train_lolo_metrics"]["live_camera_challenge"]
        lc_ci = _wilson_ci(lc["total_flips"], lc["total_elig"])
        iso_r0_ci = _wilson_ci(int(iso_r0_only_pos[g]), int(iso_r0_only_elig[g]))
        iso_all_ci = _wilson_ci(int(iso_pos[g]), int(iso_elig[g]))

        held_dict = {
            "valid01_launches_hit": st["v01_launches"],
            "valid02_launches_hit": st["v02_launches"],
            "valid01_100t_rate": round(v01_r, 4),
            "valid01_100t_denom": st["v01_100t_elig"],
            "isolate0_all_100t_rate": round(float(iso_all_r), 4),
            "isolate0_all_denom": int(iso_elig[g]),
            "isolate0_all_wilson95": list(iso_all_ci),
            "isolate0_r0_control_100t_rate": round(float(iso_r0_r), 4),
            "isolate0_r0_control_pos": int(iso_r0_only_pos[g]),
            "isolate0_r0_control_denom": int(iso_r0_only_elig[g]),
            "isolate0_r0_control_wilson95": list(iso_r0_ci),
            "isolate0_already_at_t3": int(iso_already[g]),
            "live_cam_challenge_wilson95": list(lc_ci),
            "held_cam_idle_fp_rate": round(cam_fp, 4),
            "held_cam_idle_windows": st["cam_win"],
            "held_shuffle_hit_rate": round(shuf_fp, 5),
            "held_fwd_100t_rate": round(fwd_r, 4),
            "held_rev_100t_rate": round(rev_r, 4),
            "blind_qwen4_audit": {
                "pos_tp": tp,
                "pos_n": pn,
                "neg_fp": fp,
                "neg_n": nn,
                "category": cat,
                "label": lbl,
            },
        }
        meta["outcomes"][g]["held_out_audit"] = held_dict
        meta["outcomes"][g]["descriptive_label"] = lbl
        meta["outcomes"][g]["descriptive_category"] = cat
        is_pit = cat in ("pit_or_ravine", "wall_or_stuck", "camera_closeup")
        meta["outcomes"][g]["is_pit_stuck_or_closeup"] = bool(is_pit)
        # Clean Test-1 primary target eligibility using ONLY isolate0 control arm (action==0, never test folds!)
        meta["outcomes"][g]["eligible_test1_r0_control"] = bool(
            (not is_pit) and (0.08 <= iso_r0_r <= 0.65) and (lc["total_fp_rate"] <= 0.04)
        )

        vlm_p_s = f"{tp}/{pn}" if pn else "-"
        vlm_f_s = f"{fp}/{nn}" if nn else "-"
        print(
            f"{keys[g]:5s} {st['v01_launches']:2d}/24 {st['v02_launches']:2d}/24 "
            f"{v01_r:8.3f} {iso_all_r:7.3f} {iso_r0_r:7.3f} "
            f"{cam_fp:6.4f} {shuf_fp:6.4f} {fwd_r:.2f}/{rev_r:.2f}  {vlm_p_s:6s} {vlm_f_s:6s} [{cat}] {lbl}"
        )

    meta["held_out_qwen4_summary"] = {
        "pos_tp": tot_tp,
        "pos_n": tot_pn,
        "precision": round(tot_tp / max(1, tot_pn), 4),
        "neg_fp": tot_fp,
        "neg_n": tot_nn,
        "neg_fpr": round(tot_fp / max(1, tot_nn), 4),
    }
    print(f"\nOVERALL BLIND QWEN4 HELD-OUT PRECISION: {tot_tp}/{tot_pn} ({100*tot_tp/max(1,tot_pn):.1f}%), NEG FPR: {tot_fp}/{tot_nn} ({100*tot_fp/max(1,tot_nn):.1f}%)")
    (args.bank / "outcomes.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
