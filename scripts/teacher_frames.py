"""Native, consecutive observations and their intervening controller packets for paid training reviews."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from couch.adapter.sm64_senses import BUTTONS
from scripts.prepare_effects import PRACTICE
from scripts.verify_practice import verify


@dataclass(frozen=True)
class Clip:
    path: Path
    slot: int
    first: int
    count: int


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _training_batch(path):
    report = json.loads((path / "verification.json").read_text())
    run = json.loads((path / "run.json").read_text())
    with np.load(path / "actions.npz") as a:
        if a["start"].item() != 0 or a["step"].item() != 1:
            raise ValueError("need native RGB at every decision")
        if not np.isin(a["seeds"], PRACTICE[:8]).all():
            raise ValueError("reserved starts cannot go to teachers")
        plans = a["plans"]
    if not run["blank"] or not report["streaming_start"] or not report["inputs_sha256"] or verify(path) != report:
        raise ValueError("unverified training observations")
    with np.load(path / "wire.npz") as w:
        sent = w["sent"][:, 1:]  # exclude the streaming startup packet
    return np.load(path / "rgb.npy", mmap_mode="r"), plans, sent


def _history(pads, wire):
    if len(pads) != len(wire):
        raise ValueError("incomplete intervening actions")
    lines = []
    for t, (pad, packet) in enumerate(zip(pads, wire, strict=True)):
        if t == 0 or not np.array_equal(pads[t - 1], pad):
            start = t
        if t + 1 == len(pads) or not np.array_equal(pads[t + 1], pad):
            keys = [k for k, pressed in zip(BUTTONS, pad[1:], strict=True) if pressed]
            lines.append(f"{start:02}..{t:02} ({packet[0]},{packet[1]}) {'+'.join(keys) or 'none'}")
    return lines


def prepare(out, clips):
    """Run only on a lead-approved practice cohort. Keep the episode mapping out of the model prompt."""
    if not clips or len(clips) > 26:
        raise ValueError("expected 1 to 26 independent sequences")
    out.mkdir(parents=True, exist_ok=False)
    data, pages, lines = {}, [], []
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    for i, clip in enumerate(clips):
        if clip.path not in data:
            data[clip.path] = _training_batch(clip.path)
        images, plans, sent = data[clip.path]
        end = clip.first + clip.count
        if not (0 <= clip.slot < len(images) and clip.first >= 0 and clip.count >= 2 and end <= images.shape[1]):
            raise ValueError("sequence outside its episode")
        frames = images[clip.slot, clip.first : end]
        commands = (clip.slot, slice(clip.first, end - 1))
        name = chr(65 + i)
        lines.append(f"Clip {name}, observations 00..{clip.count - 1:02}")
        lines.extend(_history(plans[commands], sent[commands]))
        for offset in range(0, clip.count, 12):
            chunk = frames[offset : offset + 12]
            sheet = Image.new("RGB", (4 * 320, (1 + (len(chunk) - 1) // 4) * 264), "#141922")
            ink = ImageDraw.Draw(sheet)
            for j, frame in enumerate(chunk):
                x, y = j % 4 * 320, j // 4 * 264
                ink.text((x + 6, y + 2), f"{name}  {offset + j:02}    +{(offset + j) * 100} ms", font=font)
                sheet.paste(Image.fromarray(frame), (x, y + 24))
            path = out / f"{len(pages):04}.png"
            sheet.save(path)
            with Image.open(path) as saved:
                decoded = np.array(saved).reshape(-1, 264, 4, 320, 3).transpose(0, 2, 1, 3, 4)
                recovered = decoded.reshape(-1, 264, 320, 3)[: len(chunk), 24:]
                if not np.array_equal(recovered, chunk):
                    raise ValueError("sequence changed during export")
            pages.append(
                dict(
                    file=path.name,
                    sha256=_digest(path.read_bytes()),
                    clip=name,
                    first=offset,
                    frames=[_digest(f) for f in chunk],
                )
            )
    manifest = dict(pages=pages, history="\n".join(lines))
    encoded = json.dumps(manifest, indent=2).encode()
    (out / "manifest.json").write_bytes(encoded)
    (out / "manifest.sha256").write_text(_digest(encoded))
    return manifest
