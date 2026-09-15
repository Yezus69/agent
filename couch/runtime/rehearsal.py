import copy
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
import yaml

from couch.configs import _merge
from couch.learn import motor
from couch.learn.life_evidence import SourceEvidence
from couch.memory.replay import Replay, Table


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def reviewed_rows(original, reviews, manifest):
    records = [json.loads(line) for line in Path(reviews).read_text().splitlines() if line.strip()]
    meta = json.loads(Path(manifest).read_text())
    if meta["original_committed_clip_labels_sha256"] != hashlib.sha256(original.tobytes()).hexdigest():
        raise ValueError("Review source labels changed")
    if meta["output_sha256"] != digest(reviews):
        raise ValueError("Review output changed")
    indices = np.flatnonzero(original["kind"] == 2).tolist()
    expected = {index: ordinal for ordinal, index in enumerate(indices)}
    if len(records) != len(indices) or {int(r["clip_row_index"]) for r in records} != set(indices):
        raise ValueError("Reviews must preserve every original motor ordinal")
    rows = original.copy()
    for record in records:
        index = int(record["clip_row_index"])
        identity = tuple(int(record[k]) for k in ("start", "end", "instance"))
        if record["motor_ordinal"] != expected[index] or identity != tuple(
            int(original[index][k]) for k in ("t_start", "t_end", "instance")
        ):
            raise ValueError("Review interval identity changed")
        within, damage, weight = (record[k] for k in ("within", "damage", "weight"))
        if within not in (-2, -1, 0, 1) or damage not in (-1, 0, 1, 2) or not 0 <= weight <= 1:
            raise ValueError("Invalid review")
        if weight and (within == -2 or damage < 0):
            raise ValueError("Unknown review has nonzero weight")
        rows[index]["within"], rows[index]["damage"], rows[index]["weight"] = within, damage, weight
    rows.flags.writeable = False
    return rows


def source(run, pca_sha256, layout, cfg, reviews=None, manifest=None):
    run = Path(run)
    if not (run / "run.json").exists() or not (run / "checkpoints/final.json").exists():
        raise ValueError("Historical sources must be finalized")
    if json.loads((run / "run.json").read_text())["rc"] != [0, 0]:
        raise ValueError("Historical source did not close cleanly")
    if digest(run / "pca.pt") != pca_sha256:
        raise ValueError("Historical PCA differs from the live fixed basis")
    with tarfile.open(run / "source.tar") as archive:
        original_cfg = yaml.safe_load(archive.extractfile("couch/configs/default.yaml"))
        game = cfg["adapter"]["module"].rsplit(".", 1)[-1]
        _merge(original_cfg, yaml.safe_load(archive.extractfile(f"couch/configs/{game}.yaml")))
    _merge(original_cfg, yaml.safe_load((run / "config.yaml").read_text()))
    fields = (
        ("adapter", "module"),
        ("adapter", "framebuffer"),
        ("runtime", "tick_hz"),
        ("perception", "encoder"),
        ("teacher", "embed_model"),
    )
    semantics = {".".join(keys): original_cfg[keys[0]][keys[1]] for keys in fields}
    if any(semantics[".".join(keys)] != cfg[keys[0]][keys[1]] for keys in fields):
        raise ValueError("Historical adapter, timing or frozen representation differs")
    header = json.loads((run / "replay/header.json").read_text())
    if {k: header[k] for k in ("P", "S", "L")} != layout:
        raise ValueError("Historical observation/controller layout differs")
    replay = Replay.open(run / "replay", "r")
    original = Table.open(run / "replay", "clip_labels", "r").rows.copy()
    if (reviews is None) != (manifest is None):
        raise ValueError("Review overlay requires its provenance manifest")
    clips = original if reviews is None else reviewed_rows(original, reviews, manifest)
    clips.flags.writeable = False
    original_cfg["learn"]["independent_life_evidence"] = cfg["learn"].get("independent_life_evidence", False)
    evidence = SourceEvidence(run, original_cfg, closed=True, replay=replay)
    view = evidence.refresh()
    ledger = view["ledger"]
    episodes = {
        key: motor.episodes(replay, clips, ledger, cfg, held, sign)
        for key, held, sign in (
            ("positive", False, 1),
            ("negative", False, -1),
            ("positive_held", True, 1),
            ("negative_held", True, -1),
        )
    }
    if not episodes["positive"] and not episodes["negative"]:
        raise ValueError("Historical source has no valid motor training experience")
    meta = dict(
        run=str(run.resolve()),
        pca_sha256=pca_sha256,
        layout=layout,
        semantics=semantics,
        original_labels_sha256=hashlib.sha256(original.tobytes()).hexdigest(),
        labels_sha256=hashlib.sha256(clips.tobytes()).hexdigest(),
        reviews=None if reviews is None else str(Path(reviews).resolve()),
        review_sha256=None if reviews is None else digest(reviews),
        motor_rows=int((clips["kind"] == 2).sum()),
        episodes=episodes,
        life_evidence=view["meta"],
        unique_ticks={k: len({t for lo, hi, _ in values for t in range(lo, hi)}) for k, values in episodes.items()},
    )
    return dict(run=run, replay=replay, clips=clips, meta=meta, evidence=evidence)


def install(trainer, run_dir):
    from couch.runtime.learner import providers

    settings = trainer.lc.get("rehearsal", {})
    configured = settings.get("sources", [])
    if not configured:
        return
    period = settings.get("period", 3)
    if period < 2 or trainer.batch is not None or trainer.n_sampled:
        raise ValueError("Install rehearsal before sampling with at least one current batch per prior batch")
    run_dir = Path(run_dir)
    header = json.loads((run_dir / "replay/header.json").read_text())
    layout = {k: header[k] for k in ("P", "S", "L")}
    basis = run_dir / "pca.pt"
    if not basis.exists():
        basis = run_dir / "initial/pca.pt"
        expected = json.loads((run_dir / "initial.json").read_text())["pca_sha256"]
        if digest(basis) != expected:
            raise ValueError("Staged fixed PCA differs from initialization provenance")
    pca_sha256 = digest(basis)
    items = []
    for index, entry in enumerate(configured):
        item = source(entry["run"], pca_sha256, layout, trainer.cfg, entry.get("reviews"), entry.get("manifest"))
        if item["run"].resolve() == run_dir.resolve():
            raise ValueError("Current replay cannot also be a rehearsal source")
        prior_cfg = copy.deepcopy(trainer.cfg)
        prior_cfg["rewards"]["her"]["p"] = 0
        item["providers"] = providers(
            item["run"], prior_cfg, item["replay"], np.random.default_rng(index), item["clips"], item.get("evidence")
        )
        items.append(item)
    if len({str(item["run"].resolve()) for item in items}) != len(items):
        raise ValueError("Duplicate rehearsal source")
    trainer.rehearsal = items
    trainer.rehearsal_counts = [0] * len(items)
    trainer.rehearsal_period = period
    (run_dir / "rehearsal.json").write_text(
        json.dumps(dict(period=period, sources=[i["meta"] for i in items]), indent=2)
    )
