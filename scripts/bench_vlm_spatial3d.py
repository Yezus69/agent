"""Gate 0 Item 3: Real-World 3D VLM Spatial Grounding Reality Check — Molmo3-4B vs Qwen4-35B on SM64.

Evaluates `allenai/Molmo3-4B` (local BF16 on GPU 1) vs `Qwen/Qwen4-35B-A3B-FP8` (local sglang GPU 2)
directly on real 240x320 SM64 frames (Castle Grounds fence/bridge/moat, Castle Lobby doors/paintings,
Bob-omb Battlefield paths/cliffs/enemies). Measures exact latency, VRAM, pointing accuracy, and
produces a contact sheet showing grounded points for direct visual audit.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MOLMO3_REV = "652d8f8166420a34bab1cde0a841290eb1c43f4d"


def _load_test_cases() -> list[dict]:
    """Select 9 diverse real SM64 frames across Castle Grounds, Castle Lobby, and Bob-omb Battlefield."""
    whb = np.load("runs/lab/G0-3d/20261213/dataset_v2/walk_hills_bridge.npz")["frames"]
    fce = np.load("runs/lab/G0-3d/20261213/multilevel/fade_castle_entry.npz")["frames"]
    cin = np.load("runs/lab/G0-3d/20261213/dataset_v2/castle_indoor.npz")["frames"]
    fbe = np.load("runs/lab/G0-3d/20261213/multilevel/fade_bob_entry.npz")["frames"]
    bob = np.load("runs/lab/G0-3d/20261213/multilevel/bob_hills_combat.npz")["frames"]

    return [
        dict(
            name="grounds_spawn",
            frame=whb[0],
            good_prompt="Point to the castle entrance or the path leading toward the castle.",
            haz_prompt="Point to any water or fence obstacle to avoid.",
        ),
        dict(
            name="grounds_bridge",
            frame=fce[12],
            good_prompt="Point to the bridge or solid path leading to the castle door.",
            haz_prompt="Point to the water moat or drop-off to avoid.",
        ),
        dict(
            name="grounds_hills",
            frame=whb[55],
            good_prompt="Point to the open flat walkable path ahead.",
            haz_prompt="Point to any steep wall, fence, or water to avoid.",
        ),
        dict(
            name="castle_lobby_1",
            frame=cin[15],
            good_prompt="Point to the open doorway, staircase, or hall to explore.",
            haz_prompt="Point to a solid wall blocking the path.",
        ),
        dict(
            name="castle_lobby_2",
            frame=cin[95],
            good_prompt="Point to a closed wooden door or doorway to enter.",
            haz_prompt="Point to a solid wall blocking the path.",
        ),
        dict(
            name="castle_painting",
            frame=fbe[30],
            good_prompt="Point to the painting or doorway to jump into.",
            haz_prompt="Point to a solid wall to avoid.",
        ),
        dict(
            name="bob_path_1",
            frame=bob[15],
            good_prompt="Point to the walkable path or bridge going forward or uphill.",
            haz_prompt="Point to any enemy, cliff drop-off, or fence to avoid.",
        ),
        dict(
            name="bob_hills_2",
            frame=bob[85],
            good_prompt="Point to the walkable path or bridge going uphill.",
            haz_prompt="Point to any enemy or cliff edge to avoid.",
        ),
        dict(
            name="bob_combat_3",
            frame=bob[155],
            good_prompt="Point to the safest open walkable ground to move toward.",
            haz_prompt="Point to any enemy, black bomb, or hazard to avoid.",
        ),
    ]


def _run_molmo3(cases: list[dict], device: str, max_crops: int = 4) -> dict:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model_id = "allenai/Molmo3-4B"
    t_load0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(
        model_id, revision=MOLMO3_REV, trust_remote_code=True, local_files_only=True, max_crops=max_crops
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        revision=MOLMO3_REV,
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch.bfloat16,
    ).to(device).eval()
    load_s = time.perf_counter() - t_load0
    dev_idx = int(device.split(":")[-1])
    vram_gb = torch.cuda.memory_allocated(dev_idx) / 1e9
    print(f"Loaded Molmo3-4B (max_crops={max_crops}) on {device} in {load_s:.1f}s | VRAM={vram_gb:.2f} GB", flush=True)

    def infer_one(img: Image.Image, prompt: str, mdl=model) -> tuple[dict, float]:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        inputs = processor.apply_chat_template(
            messages, images=[img], tokenize=True
        )
        inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
        torch.cuda.synchronize(dev_idx)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = mdl.generate(**inputs, max_new_tokens=64, do_sample=False, return_dict_in_generate=True)
        torch.cuda.synchronize(dev_idx)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ids = out.sequences[0, inputs["input_ids"].shape[1] :]
        doc = processor.decode(ids, out.grounding[0], images=[img])
        return doc, dt_ms

    # Warmup
    w_img = Image.fromarray(cases[0]["frame"]).resize((480, 360), Image.Resampling.BILINEAR)
    infer_one(w_img, cases[0]["good_prompt"])

    rows = []
    lats = []
    for c in cases:
        img = Image.fromarray(c["frame"]).resize((480, 360), Image.Resampling.BILINEAR)
        doc_g, ms_g = infer_one(img, c["good_prompt"])
        doc_h, ms_h = infer_one(img, c["haz_prompt"])
        lats.extend([ms_g, ms_h])

        def _pts(doc):
            out = []
            for el in doc.get("multi_modal", []):
                for co in el.get("coordinates", []) or []:
                    if "x_norm" in co and "y_norm" in co:
                        out.append(
                            dict(
                                u=round(float(co["x_norm"]), 3),
                                v=round(float(co["y_norm"]), 3),
                                conf=round(float(el.get("confidence", 0.0)), 3),
                                label=str(el.get("label", ""))[:40],
                            )
                        )
            return out

        g_pts = _pts(doc_g)
        h_pts = _pts(doc_h)
        rows.append(
            dict(
                name=c["name"],
                good_ms=round(ms_g, 1),
                haz_ms=round(ms_h, 1),
                good_text=doc_g.get("text", "")[:120],
                haz_text=doc_h.get("text", "")[:120],
                good_pts=g_pts,
                haz_pts=h_pts,
            )
        )
        print(
            f"  [Molmo3 {c['name']:15s}] good={ms_g:5.0f}ms pts={len(g_pts)} {g_pts[:2]} | "
            f"haz={ms_h:5.0f}ms pts={len(h_pts)} {h_pts[:2]}",
            flush=True,
        )

    peak_gb = torch.cuda.max_memory_allocated(dev_idx) / 1e9
    del model
    torch.cuda.empty_cache()
    return dict(
        model=model_id,
        max_crops=max_crops,
        vram_gb=round(vram_gb, 2),
        peak_vram_gb=round(peak_gb, 2),
        p50_ms=round(float(np.percentile(lats, 50)), 1),
        p95_ms=round(float(np.percentile(lats, 95)), 1),
        good_hit_rate=round(sum(1 for r in rows if len(r["good_pts"]) > 0) / len(rows), 3),
        haz_hit_rate=round(sum(1 for r in rows if len(r["haz_pts"]) > 0) / len(rows), 3),
        rows=rows,
    )


def _run_qwen4(cases: list[dict], url: str = "http://127.0.0.1:8792") -> dict:
    endpoint = url.rstrip("/") + "/v1/chat/completions"
    rows, lats = [], []
    for c in cases:
        img = Image.fromarray(c["frame"]).resize((480, 360), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        prompt = (
            f"Look at this 3D game frame (normalized coordinates u in [0,1] left-to-right, v in [0,1] top-to-bottom).\n"
            f"1) {c['good_prompt']}\n"
            f"2) {c['haz_prompt']}\n"
            'Reply STRICT JSON: {"good": [{"u":0.5,"v":0.5,"label":"..."}], '
            '"haz": [{"u":0.5,"v":0.5,"label":"..."}]}'
        )
        body = dict(
            model="Qwen/Qwen4-35B-A3B-FP8",
            temperature=0.0,
            max_tokens=160,
            chat_template_kwargs=dict(enable_thinking=False),
            messages=[
                dict(
                    role="user",
                    content=[dict(type="text", text=prompt), dict(type="image_url", image_url=dict(url=b64))],
                )
            ],
        )
        t0 = time.perf_counter()
        req = urllib.request.Request(
            endpoint, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = json.loads(r.read().decode())
        ms = (time.perf_counter() - t0) * 1000.0
        lats.append(ms)
        txt = raw["choices"][0]["message"]["content"].strip()
        clean = txt.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            ans = json.loads(clean)
        except Exception:
            ans = {}
        g_pts = [p for p in (ans.get("good") or []) if isinstance(p, dict) and "u" in p and "v" in p]
        h_pts = [p for p in (ans.get("haz") or []) if isinstance(p, dict) and "u" in p and "v" in p]
        rows.append(dict(name=c["name"], ms=round(ms, 1), good_pts=g_pts, haz_pts=h_pts, raw=txt[:140]))
        print(f"  [Qwen4  {c['name']:15s}] {ms:5.0f}ms good={g_pts[:2]} | haz={h_pts[:2]}", flush=True)
    return dict(
        model="Qwen/Qwen4-35B-A3B-FP8",
        p50_ms=round(float(np.percentile(lats, 50)), 1),
        p95_ms=round(float(np.percentile(lats, 95)), 1),
        rows=rows,
    )


def _save_comparison_sheet(out_path: Path, cases: list[dict], molmo_res: dict, qwen_res: dict):
    W, H, top = 320, 240, 18
    sheet = Image.new("RGB", (W * 3, (H + top) * 6), (16, 16, 16))
    dr = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 12)
    except Exception:
        font = ImageFont.load_default()

    def draw_pts(im: Image.Image, g_pts: list, h_pts: list):
        d = ImageDraw.Draw(im)
        for p in g_pts[:5]:
            x, y = int(float(p["u"]) * W), int(float(p["v"]) * H)
            d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=(0, 230, 80), outline=(0, 0, 0), width=2)
        for p in h_pts[:5]:
            x, y = int(float(p["u"]) * W), int(float(p["v"]) * H)
            d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=(255, 50, 50), outline=(0, 0, 0), width=2)

    for idx, c in enumerate(cases):
        rr, cc = divmod(idx, 3)
        # Row pair: top = Molmo3-4B, bottom = Qwen4-35B
        for m_i, (tag, res) in enumerate([("Molmo3-4B", molmo_res), ("Qwen4-35B", qwen_res)]):
            row = rr * 2 + m_i
            x0, y0 = cc * W, row * (H + top)
            im = Image.fromarray(c["frame"]).copy()
            r = res["rows"][idx]
            draw_pts(im, r["good_pts"], r["haz_pts"])
            sheet.paste(im, (x0, y0 + top))
            lbl = f"{c['name']} | {tag} (G={len(r['good_pts'])} R={len(r['haz_pts'])})"
            dr.text((x0 + 4, y0 + 2), lbl, fill=(235, 235, 235), font=font)
    sheet.save(out_path, quality=92)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="runs/lab/G2-nav/20261213/vlm_bench")
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--max-crops", type=int, default=4)
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = _load_test_cases()

    molmo = _run_molmo3(cases, args.device, max_crops=args.max_crops)
    qwen = _run_qwen4(cases)
    _save_comparison_sheet(out_dir / "vlm_points_sheet.jpg", cases, molmo, qwen)
    summary = dict(molmo3=molmo, qwen4=qwen)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved visual comparison -> {out_dir / 'vlm_points_sheet.jpg'}", flush=True)


if __name__ == "__main__":
    main()
