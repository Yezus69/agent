import hashlib
import json
from types import SimpleNamespace

import pytest

from couch.runtime import learner, rehearsal


def prepared(tmp_path):
    (tmp_path / "initial").mkdir()
    (tmp_path / "replay").mkdir()
    basis = b"retained fixed basis"
    (tmp_path / "initial/pca.pt").write_bytes(basis)
    (tmp_path / "initial.json").write_text(json.dumps(dict(pca_sha256=hashlib.sha256(basis).hexdigest())))
    (tmp_path / "replay/header.json").write_text(json.dumps(dict(P=300, S=15, L=67)))
    cfg = dict(
        learn=dict(rehearsal=dict(period=3, sources=[dict(run=str(tmp_path / "prior"))])), rewards=dict(her=dict(p=0.5))
    )
    return SimpleNamespace(cfg=cfg, lc=cfg["learn"], batch=None, n_sampled=0), basis


def test_staged_basis_installs_prior_before_active_pca_exists(tmp_path, monkeypatch):
    trainer, basis = prepared(tmp_path)
    seen = []

    def source(run, digest, layout, cfg, reviews, manifest):
        seen.append((digest, layout))
        return dict(run=tmp_path / "prior", replay=object(), clips=object(), meta=dict(pca_sha256=digest))

    monkeypatch.setattr(rehearsal, "source", source)
    monkeypatch.setattr(learner, "providers", lambda *args: dict(bound_to=args[0]))
    rehearsal.install(trainer, tmp_path)
    assert seen == [(hashlib.sha256(basis).hexdigest(), dict(P=300, S=15, L=67))]
    assert len(trainer.rehearsal) == 1 and trainer.rehearsal_counts == [0]
    assert trainer.n_sampled == 0 and not (tmp_path / "pca.pt").exists()
    assert trainer.cfg["rewards"]["her"]["p"] == 0.5


def test_corrupt_staged_basis_rejected_before_source_or_sampling(tmp_path, monkeypatch):
    trainer, _ = prepared(tmp_path)
    (tmp_path / "initial/pca.pt").write_bytes(b"different basis")
    monkeypatch.setattr(rehearsal, "source", lambda *args: pytest.fail("Corrupt basis reached replay admission"))
    with pytest.raises(ValueError, match="initialization provenance"):
        rehearsal.install(trainer, tmp_path)
    assert trainer.n_sampled == 0 and not hasattr(trainer, "rehearsal")
