import json
from types import SimpleNamespace

import pytest
import torch

from couch.runtime import initial


def staged(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    checkpoint, pca = tmp_path / "source.pt", tmp_path / "pca.pt"
    state = {key: {"weight": torch.tensor([i])} for i, key in enumerate(initial.TRANSFER)}
    state.update(step=280, idm_steps=1800, metrics={"anchor_started": True}, anchor_refs={1700: "old"}, w_im=1)
    saved = dict(state=state, sidecar=dict(params=3, assessor_params=2, step=280), blob=torch.arange(5).bfloat16())
    torch.save(saved, checkpoint)
    pca.write_bytes(b"fixed PCA")
    initial.stage(run, checkpoint, pca)
    return run, checkpoint, pca, state


def test_initial_preserves_optimization_without_old_replay_gates(tmp_path):
    run, _, _, saved = staged(tmp_path)
    fresh = dict(metrics={"anchor_started": False}, anchor_refs={}, w_im=0, idm_armed=False, f_star=-1)
    observed = {}

    def load(state):
        observed.update(state)

    trainer = SimpleNamespace(
        state_dict=lambda: dict(fresh),
        load_state_dict=load,
        approved=SimpleNamespace(accept=lambda value, kl: observed.update(accepted=value is trainer)),
    )
    assert initial.learner(trainer, run)
    for key in initial.TRANSFER:
        assert observed[key] == saved[key]
    for key, value in fresh.items():
        assert observed[key] == value
    assert observed["accepted"]


def test_initial_actor_exact_weights_and_fresh_gates(tmp_path):
    run, _, _, _ = staged(tmp_path)
    actor = SimpleNamespace(flat=torch.zeros(3).bfloat16(), aflat=torch.zeros(2).bfloat16(), armed=False, sidecar={})
    assert initial.actor(actor, run)
    assert torch.equal(torch.cat([actor.flat, actor.aflat]), torch.arange(5).bfloat16())
    assert not actor.armed and actor.sidecar == {}


def test_initial_preserves_source_and_pca_after_retention(tmp_path):
    run, checkpoint, pca, _ = staged(tmp_path)
    checkpoint.unlink()
    assert torch.load(run / "initial/checkpoint.pt", weights_only=False)["state"]["step"] == 280
    assert (run / "initial/pca.pt").read_bytes() == pca.read_bytes()
    assert json.loads((run / "initial.json").read_text())["step"] == 280


def test_initial_dimension_mismatch_leaves_actor_unchanged(tmp_path):
    run, _, _, _ = staged(tmp_path)
    actor = SimpleNamespace(flat=torch.full((4,), 9.0), aflat=torch.full((2,), 9.0))
    with pytest.raises(ValueError, match="parameter counts"):
        initial.actor(actor, run)
    assert (actor.flat == 9).all() and (actor.aflat == 9).all()


def test_initial_absent_is_noop(tmp_path):
    assert not initial.actor(None, tmp_path)
    assert not initial.learner(None, tmp_path)


def test_initial_calibration_keeps_exact_learned_feature_basis(tmp_path, monkeypatch):
    from couch.perception.encoder import PCA
    from couch.runtime.actor import Actor

    root = tmp_path / "initial"
    root.mkdir()
    basis = PCA()
    basis.mu_p, basis.W_p = torch.arange(3).float(), torch.eye(3)
    basis.save(root / "pca.pt")
    seen = []
    actor = SimpleNamespace(
        pca=None,
        fit_t=600,
        run_dir=tmp_path,
        device="cpu",
        adapter=SimpleNamespace(native=[]),
        enc=None,
        calib=SimpleNamespace(push=lambda _: None, frames=[1, 2, 3]),
        cfg={"perception": {"tracker": {"unwhitened_matching": True}}},
        kernel=SimpleNamespace(pca=lambda value: seen.append(value)),
        tracker=SimpleNamespace(set_scale=lambda value: seen.append(value)),
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    Actor.calibrate(actor, 600)
    assert torch.equal(actor.pca.W_p, basis.W_p) and torch.equal(actor.pca.mu_p, basis.mu_p)
    assert torch.equal(PCA.load(tmp_path / "pca.pt", "cpu").W_p, basis.W_p)
    assert seen[0] is actor.pca and (seen[1] == 1).all()
    assert actor.calib.frames == [] and actor.adapter.native is None


def test_initial_model_overlay_preserves_optimizer_and_records_hybrid_provenance(tmp_path):
    _, checkpoint, pca, saved = staged(tmp_path)
    blob, sidecar = tmp_path / "model.bin", tmp_path / "model.json"
    weights = torch.arange(5).bfloat16() + 10
    blob.write_bytes(weights.view(torch.int16).numpy().tobytes())
    sidecar.write_text(json.dumps(dict(params=3, assessor_params=2, step=980)))
    run = tmp_path / "hybrid"
    run.mkdir()
    meta = initial.stage(run, checkpoint, pca, blob, sidecar)
    seen = {}
    trainer = SimpleNamespace(
        student=torch.nn.Linear(2, 1),
        assessor=torch.nn.Linear(1, 1),
        step=0,
        state_dict=lambda: dict(fresh_gates=True),
        load_state_dict=lambda state: seen.update(state),
        approved=SimpleNamespace(accept=lambda value, kl: seen.update(accepted=True)),
    )
    assert initial.learner(trainer, run)
    assert trainer.step == 980 and seen["accepted"] and seen["fresh_gates"]
    actual = torch.cat(
        [p.detach().flatten() for model in (trainer.student, trainer.assessor) for p in model.parameters()]
    )
    assert torch.equal(actual, weights.float())
    assert seen["opt"] == saved["opt"] and seen["v1_ema"] == saved["v1_ema"]
    assert seen["psi_version"] == saved["psi_version"] and seen["idm_steps"] == 1800
    assert meta["overlay"]["model_step"] == 980 and meta["overlay"]["optimizer_step"] == 280
    assert meta["pca_sha256"] == initial.digest(pca)


def test_initial_latest_training_state_does_not_promote_unapproved_model(tmp_path):
    _, checkpoint, pca, saved = staged(tmp_path)
    payload = torch.load(checkpoint, weights_only=False)
    payload["approved"] = dict(state=dict(saved, step=260))
    torch.save(payload, checkpoint)
    run = tmp_path / "resumed"
    run.mkdir()
    initial.stage(run, checkpoint, pca)
    seen = []
    trainer = SimpleNamespace(
        state_dict=lambda: {},
        load_state_dict=lambda state: seen.append(state["step"]),
        approved=SimpleNamespace(accept=lambda value, kl: seen.append("approved")),
    )
    assert initial.learner(trainer, run)
    assert seen == [280, 260, "approved", 280]
