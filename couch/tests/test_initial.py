import copy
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


def small_trainer():
    from couch.assessor.versions import Version
    from couch.learn.anchors import Approved
    from couch.learn.trainer import STATE, Trainer

    trainer = Trainer.__new__(Trainer)
    trainer.student, trainer.assessor = torch.nn.Linear(2, 1), torch.nn.Linear(1, 1)
    trainer.opt = {"WM": torch.optim.AdamW(list(trainer.student.parameters()) + list(trainer.assessor.parameters()))}
    loss = trainer.student(torch.ones(1, 2)).sum() + trainer.assessor(torch.ones(1, 1)).sum()
    loss.backward()
    trainer.opt["WM"].step()
    trainer.opt["WM"].zero_grad(set_to_none=True)
    trainer.v1_ema, trainer.v2_ema, trainer.mgr_ema = (copy.deepcopy(trainer.student) for _ in range(3))
    trainer.version = Version(trainer.assessor, 0.5)
    for key in STATE:
        setattr(trainer, key, 0)
    trainer.metrics, trainer.recovery = {"anchor_started": False}, None
    trainer.pair_hits, trainer.pair_n, trainer.device = 0, 0, torch.device("cpu")
    trainer.approved = Approved()
    trainer.sidecar = lambda: dict(step=trainer.step, params=3, assessor_params=2)
    return trainer


def tensors(value):
    if torch.is_tensor(value):
        return [value]
    if isinstance(value, dict):
        return [tensor for item in value.values() for tensor in tensors(item)]
    if isinstance(value, (tuple, list)):
        return [tensor for item in value for tensor in tensors(item)]
    return []


@pytest.mark.parametrize("overlay", [False, True])
def test_mapped_initial_state_is_read_only_and_optimizer_storage_is_owned(tmp_path, monkeypatch, overlay):
    source = small_trainer()
    source.step, source.idm_steps = 280, 1800
    source.approved.accept(source, None)
    checkpoint, pca, run = tmp_path / "source.pt", tmp_path / "pca.pt", tmp_path / "run"
    torch.save(dict(state=source.state_dict(), blob=source.approved.blob, sidecar=source.approved.sidecar), checkpoint)
    pca.write_bytes(b"fixed PCA")
    run.mkdir()
    weights = torch.arange(5).bfloat16() + 10
    blob, sidecar = tmp_path / "overlay.bin", tmp_path / "overlay.json"
    blob.write_bytes(weights.view(torch.int16).numpy().tobytes())
    sidecar.write_text(json.dumps(dict(params=3, assessor_params=2, step=980)))
    original = {path: path.read_bytes() for path in (checkpoint, pca, blob, sidecar)}
    load, mapped = torch.load, []

    def recorded(path, **kwargs):
        assert kwargs["mmap"] is True and kwargs["map_location"] == "cpu"
        result = load(path, **kwargs)
        values = tensors(result)
        mapped.append((values, [value.clone() for value in values]))
        return result

    monkeypatch.setattr(initial.torch, "load", recorded)
    meta = initial.stage(run, checkpoint, pca, blob if overlay else None, sidecar if overlay else None)
    trainer = small_trainer()
    assert initial.learner(trainer, run)
    assert len(mapped) == 2 and trainer.step == (980 if overlay else 280) and trainer.idm_steps == 1800
    source_pointers = {value.untyped_storage().data_ptr() for values, _ in mapped for value in values}
    assert all(value.untyped_storage().data_ptr() not in source_pointers for value in tensors(trainer.state_dict()))
    if overlay:
        actual = torch.cat(
            [
                parameter.detach().flatten()
                for model in (trainer.student, trainer.assessor)
                for parameter in model.parameters()
            ]
        )
        torch.testing.assert_close(actual, weights.float())
        assert meta["overlay"]["optimizer_step"] == 280
    before_step = next(iter(trainer.opt["WM"].state.values()))["step"].item()
    (trainer.student(torch.ones(1, 2)).sum() + trainer.assessor(torch.ones(1, 1)).sum()).backward()
    trainer.opt["WM"].step()
    assert next(iter(trainer.opt["WM"].state.values()))["step"].item() == before_step + 1
    with torch.no_grad():
        next(trainer.v1_ema.parameters()).add_(1)
    assert all(
        torch.equal(value, copy) for values, copies in mapped for value, copy in zip(values, copies, strict=True)
    )
    assert all(path.read_bytes() == value for path, value in original.items())
    assert (run / "initial/checkpoint.pt").read_bytes() == original[checkpoint]
