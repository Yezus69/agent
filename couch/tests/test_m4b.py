import hashlib
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from couch.adapter.sm64 import SPEC
from couch.configs import load
from couch.manager.attempts import Manager
from couch.perception.encoder import PCA
from couch.perception.servo import Servo
from couch.runtime.actor import Actor, button_slots
from scripts import m4b


def actor():
    a = Actor.__new__(Actor)
    a.cfg, a.hz, a.lochead_cos = load("sm64"), 10, 0.7
    a.motor = False
    a.flat, a.aflat = torch.zeros(3, dtype=torch.bfloat16), torch.zeros(2, dtype=torch.bfloat16)
    a.manager = Manager.__new__(Manager)
    a.manager.lambda_prior, a.manager.S_H, a.manager.validation, a.manager.recover_step = 1.0, 1.0, {}, 1
    a.servo = Servo(a.cfg["perception"]["servo"], SPEC, a.hz, np.random.default_rng(0))
    a.buttons, a.pause_names, a.back = button_slots(SPEC), {"START"}, "B"
    a.confirm, a.ctl = a.buttons["A"], a.cfg["runtime"]["controllability"]
    a.t, a.fit_t, a.pca, a.swaps = 0, 600, None, []
    return a


def publication():
    return torch.arange(5).to(torch.bfloat16), dict(
        params=3,
        assessor_params=2,
        step=2460,
        f_star=1,
        idm_armed=True,
        loc_cos=0.8,
        lambda_prior=0.5,
        S_H=23.0,
        grounder_iou=0.45,
        tau_K=0.92,
        kappa_validated=True,
    )


def test_install_approved_parameters_gates_and_override_ablation():
    a, (weights, sc) = actor(), publication()
    confirm, control = a.confirm, a.ctl.copy()
    a.cfg["teacher"]["motor"] = dict(student_practice=True)
    a.policy_trial_until, a.practice_until = 20, 300
    a.pending_macro = (1, 300, [])
    m4b.install(a, weights, sc)
    assert not a.cfg["teacher"]["motor"]["student_practice"] and a.policy_trial_until == a.practice_until == 0
    assert a.pending_macro is None
    assert torch.equal(a.flat, weights[:3]) and torch.equal(a.aflat, weights[3:])
    assert a.sidecar == sc and a.f_star == 1 and a.armed and a.loc_on
    assert (a.manager.lambda_prior, a.manager.S_H, a.manager.validation["grounder_iou"]) == (0.5, 23, 0.45)
    assert a.eps_macro(0) == a.eps_macro(100000) == 0
    a.servo.yielded = False
    for lost in (0, 1):
        target = np.array([0.5, 0.5, 0.1, lost, 1, 0, 0, 0])
        assert a.servo.act(100, None, "navigate", target, True, False, None, None, None, None) is None
    assert a.confirm == confirm and a.ctl == control
    a.adapter = SimpleNamespace(action_spec=SPEC)
    a.tracker = SimpleNamespace(clear_all=lambda: None)
    a.verifier, a.f_window = SimpleNamespace(start=lambda *args: None), lambda: None
    inst = SimpleNamespace(targets=[], hazards=[], proposal_id=-1, kind="recover", macro=[], macro_run=False)
    a.on_commit(inst, 1, -1)
    assert a.macro[:, a.buttons["START"]].tolist() == [1]


@pytest.mark.parametrize("counts,size", [((4, 1), 5), ((3, 2), 4)])
def test_install_rejects_incompatible_publication_before_mutation(counts, size):
    a, (weights, sc) = actor(), publication()
    sc.update(zip(("params", "assessor_params"), counts, strict=True))
    before = json.dumps(a.cfg)
    with pytest.raises(ValueError, match="parameter counts"):
        m4b.install(a, weights[:size], sc)
    assert not a.flat.any() and not a.aflat.any() and not hasattr(a, "sidecar")
    assert json.dumps(a.cfg) == before


@pytest.mark.parametrize("unwhitened,failure", [(False, None), (True, None), (True, "weights"), (True, "startup")])
def test_frozen_evaluation_uses_saved_pca_at_normal_boundary_and_owner_score(
    tmp_path, monkeypatch, unwhitened, failure
):
    weights, sc = publication()
    blob, sidecar, pca = [tmp_path / name for name in ("weights.bin", "weights.json", "pca.pt")]
    blob.write_bytes(weights.view(torch.int16).numpy().tobytes())
    sidecar.write_text(json.dumps(sc))
    basis = PCA()
    for k in ("p", "c", "m"):
        setattr(basis, f"mu_{k}", torch.tensor([0.1, 0.2]))
        setattr(basis, f"W_{k}", torch.diag(torch.tensor([2.0, 4.0])))
    basis.save(pca)
    calls, now = {}, [100.0]
    game = SimpleNamespace(started=100, raw=io.BytesIO(), wall=io.BytesIO(), native=[], closed=False)
    game.close = lambda: setattr(game, "closed", True)
    monkeypatch.setattr(m4b, "Scored", lambda *args: game)
    monkeypatch.setattr(m4b.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(m4b.subprocess, "check_output", lambda *args, **kwargs: "pinned-head\n")
    monkeypatch.setenv("SM64_DXGI_ADAPTER", "2")
    startup_error = LookupError("original startup failure")

    def run(path, seed, minutes, **kwargs):
        assert (seed, minutes, kwargs["teacher"], kwargs["learner"]) == (7, 15, True, False)
        assert kwargs["unwhiten_tracker"] == unwhitened and kwargs["adapter"] is game
        if failure == "startup":
            (path / "replay").mkdir()
            (path / "replay" / "ledger_layout.json").touch()
            raise startup_error
        a, stop = actor(), kwargs["stop"]
        a.adapter, a.calib = game, SimpleNamespace(frames=[1, 2, 3])
        a.kernel = SimpleNamespace(pca=lambda p: calls.update(pca=p))
        a.tracker = SimpleNamespace(set_scale=lambda scale: calls.update(scale=scale))
        assert not stop(a) and a.pca is None and a.armed
        a.t = 599
        assert not stop(a) and a.pca is None and not calls
        a.t = 600
        assert not stop(a)
        a.calibrate(a.t)
        assert a.pca is calls["pca"] and not a.calib.frames and game.native is None
        for k, value in vars(basis).items():
            assert torch.equal(getattr(a.pca, k), value)
        if unwhitened:
            assert np.array_equal(calls["scale"], [0.5, 0.25])
        else:
            assert "scale" not in calls
        a.t, now[0] = 601, 1000.1
        assert stop(a)
        (path / "replay").mkdir()
        (path / "replay" / "ledger_layout.json").touch()
        if failure == "weights":
            a.flat[0] += 1
        return dict(ticks=a.t)

    def score(path):
        assert game.closed and game.raw.closed and game.wall.closed
        assert failure is None and json.loads((path / "run.json").read_text())["weights_unchanged"]
        return dict(castle=dict(wall_s=899.0))

    monkeypatch.setattr(m4b, "main", run)
    monkeypatch.setattr(m4b, "score", score)
    directory = tmp_path / "eval"
    if failure:
        with pytest.raises(RuntimeError if failure == "weights" else LookupError) as error:
            m4b.start(directory, blob, sidecar, pca, seed=7, unwhiten_tracker=unwhitened)
        if failure == "startup":
            assert error.value is startup_error
        assert game.closed and game.raw.closed and game.wall.closed
        assert not (directory / "m4b.json").exists()
        return
    result = m4b.start(directory, blob, sidecar, pca, seed=7, unwhiten_tracker=unwhitened)
    manifest = json.loads((directory / "evaluation.json").read_text())
    assert result["loaded_step"] == sc["step"] and result["verified_castle_within_15min"]
    assert result["weights_sha256"] == manifest["weights"]["sha256"] == hashlib.sha256(blob.read_bytes()).hexdigest()
    assert manifest["pca"]["sha256"] == hashlib.sha256(pca.read_bytes()).hexdigest()
    assert manifest["source_head"] == "pinned-head" and manifest["standard_probe"]
    assert manifest["tracker_matching"] == ("unwhitened" if unwhitened else "whitened")
    assert manifest["dxgi_adapter"] == "2"
    assert manifest["native_manifest"] == json.loads(
        (m4b.REPO / "binaries/manifest.json").read_text(encoding="utf-8-sig")
    )
    for name in ("scripts/m4b.py", "couch/runtime/main.py", "couch/configs/default.yaml"):
        assert manifest["files"][name] == hashlib.sha256((m4b.REPO / name).read_bytes()).hexdigest()


def test_evaluation_rejects_existing_run_before_reading_artifacts(tmp_path):
    sentinel = tmp_path / "keep"
    sentinel.write_text("original")
    with pytest.raises(FileExistsError):
        m4b.start(tmp_path, "missing", "missing", "missing")
    assert sentinel.read_text() == "original"


def test_evaluation_rejects_truncated_blob_before_creating_run(tmp_path):
    weights, sc = publication()
    blob, sidecar, run = tmp_path / "weights.bin", tmp_path / "weights.json", tmp_path / "eval"
    blob.write_bytes(weights[:-1].view(torch.int16).numpy().tobytes())
    sidecar.write_text(json.dumps(sc))
    with pytest.raises(ValueError, match="byte length"):
        m4b.start(run, blob, sidecar, "missing pca")
    assert not run.exists()


@pytest.mark.parametrize(
    "change,matched",
    [(None, True), ("pca", False), ("duration", False), ("weights", False), ("student_practice", False)],
)
def test_comparison_requires_frozen_weights_matching_conditions_and_complete_runs(tmp_path, change, matched):
    roots = [tmp_path / name for name in ("early", "late")]
    for i, root in enumerate(roots):
        root.mkdir()
        manifest = dict(
            files={"runtime.py": "abc"},
            native_manifest={},
            dxgi_adapter="2",
            seed=7,
            minutes=15,
            teacher_url="http://127.0.0.1:8090",
            effective_config_sha256="cfg",
            tracker_matching="unwhitened",
            learner=False,
            teacher_guidance=True,
            teacher_macros=False,
            student_practice=False,
            servo=False,
            confirm_reflex=True,
            recover=True,
            fresh_working_memory=True,
            standard_probe=True,
            clock="wall",
            pca=dict(sha256="basis"),
            weights=dict(step=20 + i * 100, sha256=f"model{i}"),
        )
        result = dict(
            wall_s=901,
            weights_unchanged=True,
            weights_sha256=f"model{i}",
            castle=dict(wall_s=400 if i else None),
            painting=dict(wall_s=None),
            verified_nonplace_completions=1 + i,
        )
        if i and change == "student_practice":
            manifest["student_practice"] = True
        if i and change == "pca":
            manifest["pca"]["sha256"] = "other"
        if i and change == "duration":
            result["wall_s"] = 400
        if i and change == "weights":
            result["weights_unchanged"] = False
        (root / "evaluation.json").write_text(json.dumps(manifest))
        (root / "m4b.json").write_text(json.dumps(result))
    output = tmp_path / "comparison.json"
    report = m4b.compare(*roots, output)
    assert report["matched"] == report["meets_1_5x_completions"] == matched
    assert report["paired_starts"] == 1 and bool(report["mismatches"]) != matched
    assert json.loads(output.read_text()) == report
