"""Clone the archive's discovery behaviour into a pixels-only policy.

The explorer's traj files are (frame, action) demonstrations of the
segments that extended the frontier. Cloning them yields a policy that
acts from pixels at decision rate with no savestates and no archive --
the thing a fresh boot can run. As the archive deepens, the same
training on the same budget clones deeper competence: retrain at
intervals and evaluate each checkpoint from fresh boots; the delta is
the improvement-with-experience curve.

Sampling weights favour rollouts whose minted anchors sit DEEP in the
lineage tree, so the clone imitates frontier-reaching behaviour rather
than the average wander.

Usage:
  python scripts/core/ge/bc.py --run runs/ge/main --steps 6000 \
      --out runs/ge/main/bc/bc-<tag>.pt
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "core"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HEAD_SIZES = {"stick": 25, "A": 2, "B": 2, "Z": 2, "C": 5}
HEAD_ORDER = ["stick", "A", "B", "Z", "Start", "C"]   # traj column order


class PolicyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.SiLU(),      # 96 -> 48
            nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(),     # 48 -> 24
            nn.Conv2d(64, 128, 4, 2, 1), nn.SiLU(),    # 24 -> 12
            nn.Conv2d(128, 192, 4, 2, 1), nn.SiLU(),   # 12 -> 6
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(192 * 36, 512),
                                nn.SiLU())
        self.heads = nn.ModuleDict({
            name: nn.Linear(512, size) for name, size in HEAD_SIZES.items()})

    def forward(self, x: torch.Tensor) -> dict:
        z = self.fc(self.conv(x / 127.5 - 1.0))
        return {name: head(z) for name, head in self.heads.items()}

    def act(self, x: torch.Tensor, temperature: float = 1.0) -> dict:
        with torch.no_grad():
            logits = self.forward(x)
        out = {}
        for name, logit in logits.items():
            if temperature <= 0:
                out[name] = logit.argmax(-1)
            else:
                out[name] = torch.distributions.Categorical(
                    logits=logit / temperature).sample()
        return out


def load_rollouts(run: Path, max_files: int | None = None) -> list[dict]:
    depth = {}
    snap_path = run / "archive" / "anchors-snapshot.json"
    if snap_path.exists():
        snap = json.loads(snap_path.read_text(encoding="ascii"))
        depth = {a["anchor_id"]: a["depth"] for a in snap["anchors"]}
    files = sorted((run / "traj").glob("r*.npz"))
    if max_files:
        files = files[-max_files:]
    rollouts = []
    for path in files:
        try:
            blob = np.load(path, allow_pickle=True)
            jpgs = blob["jpgs"]
            actions = blob["actions"]
            minted = [int(v) for v in blob["minted"]]
        except Exception:
            continue
        if len(jpgs) < 2:
            continue
        w = 1.0 + max((depth.get(m, 0) for m in minted), default=0) / 500.0
        rollouts.append({"jpgs": jpgs, "actions": actions, "weight": w,
                         "path": str(path)})
    return rollouts


def decode(jpg: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"))


def main(argv: list[str]) -> int:
    def arg(name: str, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    run = Path(arg("--run"))
    steps = int(arg("--steps", 6000))
    batch = int(arg("--batch", 192))
    out = Path(arg("--out", run / "bc" / "bc-latest.pt"))
    out.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    rollouts = load_rollouts(run)
    if not rollouts:
        print("no rollouts yet")
        return 1
    weights = np.array([r["weight"] for r in rollouts], dtype=np.float64)
    weights /= weights.sum()
    n_pairs = sum(len(r["jpgs"]) - 1 for r in rollouts)
    print(f"[bc] {len(rollouts)} rollouts, ~{n_pairs} pairs, device={device}")

    model = PolicyNet().to(device)
    optim = torch.optim.Adam(model.parameters(), lr=3e-4)
    rng = np.random.default_rng(0)
    started = time.time()
    losses = []
    for step in range(1, steps + 1):
        idx = rng.choice(len(rollouts), size=batch, p=weights)
        obs_batch, act_batch = [], []
        for ri in idx:
            r = rollouts[ri]
            n = len(r["jpgs"])
            for _ in range(4):
                t = int(rng.integers(0, n - 1))
                if r["jpgs"][t]:
                    break
            else:
                continue
            obs_batch.append(decode(r["jpgs"][t]))
            act_batch.append(r["actions"][t + 1])
        if len(obs_batch) < 8:
            continue
        x = torch.from_numpy(np.stack(obs_batch)).permute(0, 3, 1, 2) \
            .float().to(device)
        a = torch.from_numpy(np.stack(act_batch).astype(np.int64)).to(device)
        logits = model(x)
        loss = 0.0
        for hi, name in enumerate(HEAD_ORDER):
            if name == "Start":
                continue
            loss = loss + F.cross_entropy(logits[name], a[:, hi])
        optim.zero_grad()
        loss.backward()
        optim.step()
        losses.append(float(loss.item()))
        if step % 500 == 0:
            print(f"[bc] step {step} loss {np.mean(losses[-500:]):.3f} "
                  f"({time.time() - started:.0f}s)")
    torch.save({"model": model.state_dict(), "heads": HEAD_SIZES,
                "rollouts": len(rollouts), "pairs": n_pairs,
                "steps": steps, "date": time.strftime("%Y-%m-%dT%H:%M:%S")},
               out)
    print(f"[bc] saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
