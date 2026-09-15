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


def stage(run, checkpoint, pca, model_blob=None, model_sidecar=None):
    run, checkpoint, pca = map(Path, (run, checkpoint, pca))
    if (model_blob is None) != (model_sidecar is None):
        raise ValueError("Model overlay blob and sidecar must be supplied together")
    root = run / "initial"
    root.mkdir()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    blob, sidecar = saved["blob"], saved["sidecar"]
    overlay = None
    if model_blob is not None:
        model_blob, model_sidecar = map(Path, (model_blob, model_sidecar))
        metadata = json.loads(model_sidecar.read_text())
        if (metadata["params"], metadata["assessor_params"]) != (sidecar["params"], sidecar["assessor_params"]):
            raise ValueError("Model overlay parameter counts do not match the checkpoint")
        blob = torch.from_numpy(np.fromfile(model_blob, np.int16)).view(torch.bfloat16)
        sidecar = metadata
        overlay = dict(
            blob=str(model_blob.resolve()),
            blob_sha256=digest(model_blob),
            sidecar=str(model_sidecar.resolve()),
            sidecar_sha256=digest(model_sidecar),
            model_step=int(sidecar["step"]),
            optimizer_step=int(saved["state"]["step"]),
            optimizer_ema_assessor_version_source="checkpoint",
        )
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
        training_step=max(int(saved["state"]["step"]), int(sidecar["step"]))
        if overlay
        else int(saved["state"]["step"]),
        overlay=overlay,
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
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    saved = checkpoint["state"]
    state = trainer.state_dict()
    state.update({k: saved[k] for k in TRANSFER})
    trainer.load_state_dict(state)
    meta = json.loads((Path(run) / "initial.json").read_text())
    if meta.get("overlay"):
        sidecar = json.loads((path.parent / "weights.json").read_text())
        weights = torch.from_numpy(np.fromfile(path.parent / "weights.bin", np.int16)).view(torch.bfloat16)
        counts = [sum(p.numel() for p in model.parameters()) for model in (trainer.student, trainer.assessor)]
        if counts != [sidecar["params"], sidecar["assessor_params"]] or weights.numel() != sum(counts):
            raise ValueError("Model overlay does not match learner parameter counts")
        with torch.no_grad():
            offset = 0
            for model in (trainer.student, trainer.assessor):
                for parameter in model.parameters():
                    parameter.copy_(weights[offset : offset + parameter.numel()].view_as(parameter))
                    offset += parameter.numel()
        trainer.step = int(meta["training_step"])
    elif checkpoint.get("approved", {}).get("state") is not None:
        approved = dict(state)
        approved.update({k: checkpoint["approved"]["state"][k] for k in TRANSFER})
        trainer.load_state_dict(approved)
        trainer.approved.accept(trainer, None)
        trainer.load_state_dict(state)
        return True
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
