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
