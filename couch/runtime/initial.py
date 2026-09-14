import hashlib
import json
from pathlib import Path

import numpy as np
import torch

TRANSFER = ("student assessor opt v1_ema v2_ema mgr_ema psi_version w_v version_id S S_H step idm_steps").split()


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def stage(run, checkpoint, pca):
    run, checkpoint, pca = map(Path, (run, checkpoint, pca))
    root = run / "initial"
    root.mkdir()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    blob, sidecar = saved["blob"], saved["sidecar"]
    if blob.numel() != sidecar["params"] + sidecar["assessor_params"]:
        raise ValueError("Initial checkpoint publication size does not match its sidecar")
    (root / "checkpoint.pt").hardlink_to(checkpoint.resolve())
    (root / "pca.pt").write_bytes(pca.read_bytes())
    blob.view(torch.int16).numpy().tofile(root / "weights.bin")
    (root / "weights.json").write_text(json.dumps(sidecar))
    meta = dict(
        checkpoint=str(checkpoint.resolve()),
        checkpoint_sha256=digest(checkpoint),
        pca=str(pca.resolve()),
        pca_sha256=hashlib.sha256(pca.read_bytes()).hexdigest(),
        step=sidecar["step"],
        transfer=TRANSFER,
        fresh_replay=True,
        fresh_working_memory=True,
        fresh_validation=True,
    )
    (run / "initial.json").write_text(json.dumps(meta, indent=2))
    return meta


def learner(trainer, run):
    path = Path(run) / "initial" / "checkpoint.pt"
    if not path.exists():
        return False
    saved = torch.load(path, map_location="cpu", weights_only=False)["state"]
    state = trainer.state_dict()
    state.update({k: saved[k] for k in TRANSFER})
    trainer.load_state_dict(state)
    trainer.approved.accept(trainer, None)
    return True


@torch.no_grad()
def actor(actor, run):
    root = Path(run) / "initial"
    if not root.exists():
        return False
    sidecar = json.loads((root / "weights.json").read_text())
    n, m = actor.flat.numel(), actor.aflat.numel()
    raw = np.fromfile(root / "weights.bin", np.int16)
    if (n, m) != (sidecar["params"], sidecar["assessor_params"]) or raw.size != n + m:
        raise ValueError("Initial publication does not match actor parameter counts")
    weights = torch.from_numpy(raw).view(torch.bfloat16)
    actor.flat.copy_(weights[:n])
    actor.aflat.copy_(weights[n:])
    return True
