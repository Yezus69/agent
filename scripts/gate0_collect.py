"""Collect the Gate 0 Real-World 3D Perception benchmark dataset on raw 240x320 SM64 video.

Six diverse blank-save SM64 regimes (zero savestates, H4 strict; TELEM2 saved strictly for post-hoc eval):
  1. walk_hills_bridge: flat sand, grass hills, trees, stone bridge, castle approach
  2. pure_cam_pan:      stationary Mario + C_LEFT/C_RIGHT/C_DOWN camera orbits (acid test for 0 avatar motion!)
  3. jump_and_ledge:    running single/double jumps and hill/ledge climbs (3D jump arc + elevation)
  4. wall_blockage:     pushing into solid walls/trees/cliffs WHILE orbiting camera (acid test for blockage separation!)
  5. first_person_look: SM64 C_UP first-person camera look-around (acid test for 1st-person reduction!)
  6. orbit_and_castle:  circling objects/trees and approaching Peach's Castle bridge & archway/doorway
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch.adapter.base import STICK
from couch.adapter.fleet import Fleet
from couch.adapter.sm64 import BUTTONS


def pad_row(stick: int = STICK["center"], **btns) -> np.ndarray:
    a = np.zeros(15, dtype=np.int64)
    a[0] = int(stick)
    for k, v in btns.items():
        a[1 + BUTTONS.index(k)] = int(v)
    return a


def run_clip(sim_dir: Path, seed: int, actions: list[np.ndarray], gpu: int = 0) -> dict:
    fleet = Fleet(1, sim_dir, seed=seed, gpus=(gpu,), legacy_boot=True)
    try:
        frames, tels, pads = [], [], []
        frames.append(fleet.recv()[0].copy())
        tels.append(fleet.telem()[0].copy())
        for a in actions:
            pads.append(a.copy())
            f = fleet.step(a[None])[0]
            frames.append(f.copy())
            tels.append(fleet.telem()[0].copy())
        # Pad final action with neutral so lengths match
        pads.append(pad_row())
        return {
            "frames": np.stack(frames, axis=0),  # (T, 240, 320, 3) uint8
            "telem": np.stack(tels, axis=0),     # (T,) TELEM2
            "pads": np.stack(pads, axis=0),      # (T, 15) int64
        }
    finally:
        fleet.close()


def make_clips() -> list[tuple[str, int, list[np.ndarray]]]:
    clips = []

    # 1. walk_hills_bridge (90 ticks): walk forward onto grass, turn left/right around sign/trees, up hill & toward bridge/castle
    a1 = []
    for t in range(90):
        if t < 22:
            a1.append(pad_row(STICK["forward"]))
        elif t < 38:
            a1.append(pad_row(STICK["forward_right"], C_LEFT=2 if t in (24, 25) else 0))
        elif t < 58:
            a1.append(pad_row(STICK["forward"], A=2 if t in (42, 43, 44) else 0))
        elif t < 75:
            a1.append(pad_row(STICK["forward_left"], C_RIGHT=2 if t in (62, 63) else 0))
        else:
            a1.append(pad_row(STICK["forward"]))
    clips.append(("walk_hills_bridge", 8101, a1))

    # 2. pure_cam_pan (55 ticks): walk 8 ticks onto grass, stop completely, then C_LEFT x3 and C_RIGHT x3 and C_DOWN
    a2 = []
    for t in range(55):
        if t < 8:
            a2.append(pad_row(STICK["forward"]))
        elif t < 14:
            a2.append(pad_row(STICK["center"]))
        elif t in (15, 16, 21, 22, 27, 28):
            a2.append(pad_row(STICK["center"], C_LEFT=2))
        elif t in (34, 35, 40, 41, 46, 47):
            a2.append(pad_row(STICK["center"], C_RIGHT=2))
        elif t in (51, 52):
            a2.append(pad_row(STICK["center"], C_DOWN=2))
        else:
            a2.append(pad_row(STICK["center"]))
    clips.append(("pure_cam_pan", 8102, a2))

    # 3. jump_and_ledge (75 ticks): run forward + single/double/triple jumps + jump onto raised green hill/embankment
    a3 = []
    for t in range(75):
        if t < 10:
            a3.append(pad_row(STICK["forward"]))
        elif t in (10, 11, 12, 18, 19, 20, 26, 27, 28):
            a3.append(pad_row(STICK["forward"], A=2))
        elif t < 38:
            a3.append(pad_row(STICK["forward_left"]))
        elif t in (38, 39, 40, 46, 47, 48, 56, 57, 58, 64, 65, 66):
            a3.append(pad_row(STICK["forward_right"], A=2))
        else:
            a3.append(pad_row(STICK["forward_right"]))
    clips.append(("jump_and_ledge", 8103, a3))

    # 4. wall_blockage (95 ticks): run across grass/hill straight into solid stone castle wall (z=-71),
    #    then keep pushing hard into the vertical wall while orbiting camera with C_LEFT / C_RIGHT!
    a4 = []
    for t in range(95):
        if t < 55:
            a4.append(pad_row(STICK["forward"]))
        else:
            # Dead-stopped against vertical stone castle wall while camera orbits!
            cl = 2 if t in (60, 61, 70, 71, 88, 89) else 0
            cr = 2 if t in (78, 79, 82, 83) else 0
            a4.append(pad_row(STICK["forward"], C_LEFT=cl, C_RIGHT=cr))
    clips.append(("wall_blockage", 8104, a4))

    # 5. first_person_look (65 ticks): stand idle, enter C_UP look mode, pan right/left/up/down!
    a5 = []
    for t in range(65):
        if t < 4:
            a5.append(pad_row(STICK["center"]))
        elif t == 4:
            a5.append(pad_row(STICK["center"], C_UP=2))
        elif t < 16:
            a5.append(pad_row(STICK["center"]))
        elif t < 28:
            a5.append(pad_row(STICK["right"]))
        elif t < 40:
            a5.append(pad_row(STICK["left"]))
        elif t < 52:
            a5.append(pad_row(STICK["back_right"]))  # pitch up + pan right (no avatar / sky+castle)
        else:
            a5.append(pad_row(STICK["back_left"]))   # pitch up + pan left
    clips.append(("first_person_look", 8105, a5))

    # 6. castle_indoor (175 ticks): cross stone bridge, open castle front door into indoor Peach's Castle foyer
    #    (tiled floor, vertical walls, arched doorways, stairs/ledges — house-like indoor 3D geometry!), then walk & pan!
    a6 = []
    for t in range(175):
        if t < 44:
            a6.append(pad_row(STICK["forward"]))
        elif t < 51:
            a6.append(pad_row(STICK["forward_right"]))
        elif t < 62:
            a6.append(pad_row(STICK["forward_left"]))
        elif t < 130:
            a6.append(pad_row(STICK["forward"]))
        elif t < 150:
            a6.append(pad_row(STICK["forward_left"], C_LEFT=2 if t in (136, 137) else 0))
        else:
            a6.append(pad_row(STICK["forward_right"], C_RIGHT=2 if t in (158, 159) else 0))
    clips.append(("castle_indoor", 8107, a6))

    return clips


def save_overview(out_dir: Path, clips_data: dict):
    W, H, top = 200, 150, 16
    names = list(clips_data.keys())
    cols = 8
    img = Image.new("RGB", (cols * W, len(names) * (H + top)), (16, 16, 16))
    dr = ImageDraw.Draw(img)
    for r, name in enumerate(names):
        fr = clips_data[name]["frames"]
        tl = clips_data[name]["telem"]
        ts = np.unique(np.linspace(0, len(fr) - 1, cols).round().astype(int))
        for c, t in enumerate(ts):
            x0, y0 = c * W, r * (H + top)
            img.paste(Image.fromarray(fr[t]).resize((W, H)), (x0, y0 + top))
            dr.text((x0 + 2, y0 + 2), f"{name[:10]} t{t} y={tl[t]['y']:.0f} act={hex(int(tl[t]['action']))[-3:]}", fill=(240, 240, 240))
    img.save(out_dir / "clips_overview.jpg", quality=90)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="runs/lab/G0-3d/20261213/dataset")
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clips_data = {}
    summary = {}
    for name, seed, actions in make_clips():
        d = run_clip(out / "sims" / name, seed, actions, gpu=args.gpu)
        np.savez_compressed(out / f"{name}.npz", frames=d["frames"], telem=d["telem"], pads=d["pads"])
        clips_data[name] = d
        tl = d["telem"]
        pos = np.stack([tl["x"], tl["y"], tl["z"]], axis=-1)
        cam = tl["cam"]
        act = tl["action"].astype(np.int64)
        fp = (act == 0x0C000227).sum()
        air = ((act & 0x1C0) == 0x80).sum()
        disp = float(np.linalg.norm(pos[1:, [0, 2]] - pos[:-1, [0, 2]], axis=-1).sum())
        cam_disp = float(np.linalg.norm(cam[1:] - cam[:-1], axis=-1).sum())
        summary[name] = dict(
            T=len(tl),
            y_range=[round(float(tl["y"].min()), 1), round(float(tl["y"].max()), 1)],
            mario_xz_path=round(disp, 1),
            cam_3d_path=round(cam_disp, 1),
            air_ticks=int(air),
            first_person_ticks=int(fp),
        )
        print(f"Collected {name:18s}: {summary[name]}", flush=True)
    save_overview(out, clips_data)
    (out / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
