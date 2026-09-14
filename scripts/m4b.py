import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from couch.perception.encoder import PCA
from couch.runtime.main import REPO, main
from scripts.m5 import Scored, score


def install(actor, weights, sidecar):
    n, m = actor.flat.numel(), actor.aflat.numel()
    if (n, m) != (sidecar["params"], sidecar["assessor_params"]) or weights.numel() != n + m:
        raise ValueError("Approved publication does not match the actor and assessor parameter counts.")
    actor.flat.copy_(weights[:n])
    actor.aflat.copy_(weights[n:])
    actor.sidecar = dict(sidecar)
    actor.manager.sidecar(sidecar)
    actor.f_star = int(sidecar.get("f_star", -1))
    actor.armed = actor.f_star >= 0 and bool(sidecar.get("idm_armed", False))
    actor.loc_on = sidecar.get("loc_cos") is not None and sidecar["loc_cos"] > actor.lochead_cos
    actor.cfg["teacher"]["eps_macro"].update(start=0.0, end=0.0)
    actor.cfg["perception"]["servo"]["goal_types"] = []


def start(
    run, blob, sidecar, pca, seed=1, minutes=15, url="http://127.0.0.1:8090", unwhiten_tracker=False, config=None
):
    run, blob, sidecar, pca = map(Path, (run, blob, sidecar, pca))
    if run.exists() and any(run.iterdir()):
        raise FileExistsError(f"Run directory is not empty: {run}")
    if minutes <= 0:
        raise ValueError("Evaluation duration must be positive.")
    metadata = sidecar.read_bytes()
    sc = json.loads(metadata)
    raw = np.fromfile(blob, np.int16)
    if blob.stat().st_size != 2 * (sc["params"] + sc["assessor_params"]):
        raise ValueError("Approved publication byte length does not match its sidecar.")
    weights, basis = torch.from_numpy(raw).view(torch.bfloat16), PCA.load(pca, "cpu")
    run.mkdir(parents=True, exist_ok=True)
    if config is not None:
        (run / "config.yaml").write_bytes(Path(config).read_bytes())
    (run / "pca.pt").write_bytes(pca.read_bytes())
    files = sorted(p for p in (REPO / "couch").rglob("*") if p.suffix in (".py", ".cu", ".yaml", ".txt"))
    files += [REPO / name for name in ("scripts/m4b.py", "scripts/m5.py", "docs/COUCH_agent_architecture.md")]
    manifest = dict(
        source_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        files={p.relative_to(REPO).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        native_manifest=json.loads((REPO / "binaries/manifest.json").read_text(encoding="utf-8-sig")),
        dxgi_adapter=os.environ.get("SM64_DXGI_ADAPTER"),
        seed=seed,
        minutes=minutes,
        teacher_url=url,
        config=None if config is None else str(Path(config).resolve()),
        weights=dict(
            path=str(blob.resolve()),
            sidecar=str(sidecar.resolve()),
            step=int(sc["step"]),
            sha256=hashlib.sha256(raw).hexdigest(),
            sidecar_sha256=hashlib.sha256(metadata).hexdigest(),
        ),
        pca=dict(path=str(pca.resolve()), sha256=hashlib.sha256((run / "pca.pt").read_bytes()).hexdigest()),
        tracker_matching="unwhitened" if unwhiten_tracker else "whitened",
        deviation="Spec 4.4: undo PCA whitening only in tracker cosine matching" if unwhiten_tracker else None,
        learner=False,
        teacher_guidance=True,
        teacher_macros=False,
        servo=False,
        confirm_reflex=True,
        recover=True,
        fresh_working_memory=True,
        standard_probe=True,
        clock="wall time from Scored construction, including startup and the standard probe",
    )
    (run / "evaluation.json").write_text(json.dumps(manifest, indent=2))
    game, actor = Scored(run, seed), None

    def stop(current):
        nonlocal actor
        if actor is None:
            install(current, weights, sc)
            actor = current
        if actor.t == actor.fit_t:
            actor.pca = basis
            actor.kernel.pca(basis)
            if unwhiten_tracker:
                actor.tracker.set_scale(basis.W_p.float().norm(dim=0).reciprocal().numpy())
            actor.calib.frames.clear()
            actor.adapter.native = None
        return time.monotonic() - game.started >= minutes * 60

    try:
        result = main(
            run,
            seed,
            minutes,
            url=url,
            learner=False,
            teacher=True,
            adapter=game,
            stop=stop,
            unwhiten_tracker=unwhiten_tracker,
        )
        n = actor.flat.numel()
        unchanged = (
            not actor.swaps
            and torch.equal(actor.flat.detach().cpu(), weights[:n])
            and torch.equal(actor.aflat.detach().cpu(), weights[n:])
        )
        result.update(loaded_step=int(sc["step"]), weights_unchanged=unchanged)
        (run / "run.json").write_text(json.dumps(result, indent=2))
        if not unchanged:
            raise RuntimeError("Frozen evaluation weights changed during play.")
    finally:
        game.close()
        game.raw.close()
        game.wall.close()
    outcome = score(run)
    outcome.update(
        loaded_step=int(sc["step"]),
        weights_sha256=manifest["weights"]["sha256"],
        weights_unchanged=unchanged,
        verified_castle_within_15min=outcome["castle"]["wall_s"] is not None and outcome["castle"]["wall_s"] <= 900,
    )
    (run / "m4b.json").write_text(json.dumps(outcome, indent=2))
    return outcome


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("run", "blob", "sidecar", "pca"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--minutes", type=int, default=15)
    parser.add_argument("--url", default="http://127.0.0.1:8090")
    parser.add_argument("--unwhiten-tracker", action="store_true")
    parser.add_argument("--config", type=Path)
    print(json.dumps(start(**vars(parser.parse_args())), indent=2))
