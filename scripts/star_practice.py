"""Screen-only practice and ordinary new boots from verified same-campaign battery files."""

import errno
import hashlib
import json
import os
import re
import shutil
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import numpy as np

from couch.adapter.fleet import SAVE
from couch.adapter.sm64_senses import copy_initial_save
from scripts import blank_practice, verify_practice
from scripts.prepare_effects import PRACTICE


def estimate_bytes(n, horizon, stride=10):
    """Budget the two RGB arrays, command and bridge records, headers and normal runtime logs."""
    for value in (n, horizon, stride):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value <= 0:
            raise ValueError("expected positive integer starts, horizon and stride")
    n, horizon, stride = int(n), int(horizon), int(stride)
    frames = (horizon + stride - 1) // stride
    return n * (frames * 240 * 320 * 3 + horizon * (60 * 80 * 3 + 128) + 65536)


def _field_path(path):
    if not os.environ.get("STAR_LAB"):
        raise ValueError("STAR_LAB is required for continuation")
    root = Path(os.environ["STAR_LAB"]).absolute()
    path = Path(path).absolute()
    if path.resolve() != path or not re.fullmatch(r"round-\d+/field/evidence/.+", str(path.relative_to(root))):
        raise ValueError("expected a field batch in this campaign")
    return path


def _checked_file(path):
    if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f"expected a regular file with no aliases: {path}")
    return path


def _saves(path, n):
    hashes = []
    for i in range(n):
        file = path / "sims" / f"sim{i}" / SAVE
        if not file.exists() and not file.is_symlink():
            hashes.append(None)
            continue
        if _checked_file(file).stat().st_size != 512:
            raise ValueError("invalid battery length")
        hashes.append(hashlib.sha256(file.read_bytes()).hexdigest())
    return hashes


def _link(path, slot, hashes):
    if isinstance(slot, np.integer):
        slot = int(slot)
    if type(slot) is not int or not 0 <= slot < len(hashes) or not hashes[slot]:
        raise ValueError("missing battery file or invalid parent slot")
    receipt = _checked_file(path / "verification.json").read_bytes()
    return dict(batch=str(path), slot=slot, receipt_sha256=hashlib.sha256(receipt).hexdigest(), sha256=hashes[slot])


@contextmanager
def _power_on(path, n, origin, parent):
    origin["campaign_batch"] = str(path)
    if parent:
        file = Path(parent["batch"]) / "sims" / f"sim{parent['slot']}" / SAVE
        initial = copy_initial_save(_checked_file(file), path / "sims", n)
        if initial["initial_save_sha256"] != parent["sha256"]:
            raise ValueError("source changed before power-on")
        origin.update(blank=False, parent=parent, initial_save_sha256=parent["sha256"])
    yield
    origin["final_save_sha256"] = _saves(path, n)


def _collect(path, actor, seeds, horizon, stride, gpus, parent=None):
    path = Path(path)
    seeds = np.asarray(seeds)
    if seeds.ndim != 1 or seeds.dtype.kind not in "iu" or (seeds < 0).any() or (seeds > 0xFFFFFFFF).any():
        raise ValueError("expected one uint32 game seed per start")
    campaign = "STAR_LAB" in os.environ
    if campaign:
        path = _field_path(path)
        if not np.isin(seeds, PRACTICE).all():
            raise ValueError("use only allocated practice starts")

    budget = estimate_bytes(seeds.size, horizon, stride)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(path.parent).free < budget:
        raise OSError(errno.ENOSPC, f"need approximately {budget} bytes for practice", str(path))
    args = (path, actor, seeds, int(horizon), int(stride), gpus)
    if not campaign:
        if parent is not None:
            raise ValueError("missing campaign for continuation")
        return blank_practice.collect(*args)
    return blank_practice._collect(*args, power_on=partial(_power_on, parent=parent))


def collect(path, actor, seeds, horizon, stride=10, gpus=(0, 1, 2)):
    """Blank start. Retain 60x80 at 10 Hz and 240x320 every stride ticks."""
    return _collect(path, actor, seeds, horizon, stride, gpus)


def continue_play(path, actor, seeds, horizon, *, parent, slot, stride=10, gpus=(0, 1, 2)):
    """Revalidate a parent batch, then power on fresh processes with its selected slot's battery file."""
    parent = _field_path(parent)
    _, hashes = _verify_chain(parent)
    return _collect(path, actor, seeds, horizon, stride, gpus, _link(parent, slot, hashes))


def _verify_chain(path):
    seen = set()
    link = first = None
    while True:
        if path in seen:
            raise ValueError("cyclic parent chain")
        seen.add(path)
        for file in ("run.json", "wire.npz", "actions.npz", "verification.json", "inputs.npy", "rgb.npy"):
            _checked_file(path / file)
        run = json.loads((path / "run.json").read_text())
        if not all(run.get(k) is True for k in ("streaming_start", "record_inputs")) or "initial_save" in run:
            raise ValueError("expected a verified streaming start")
        report = verify_practice.verify(path)
        if not report["inputs_sha256"] or report != json.loads((path / "verification.json").read_text()):
            raise ValueError("practice receipt mismatch")
        hashes = []
        if "campaign_batch" in run:
            if run["campaign_batch"] != str(path):
                raise ValueError("moved campaign batch")
            with np.load(path / "actions.npz") as log:
                if not np.isin(log["seeds"], PRACTICE).all():
                    raise ValueError("unallocated practice seed")
            hashes = _saves(path, report["starts"])
            if hashes != run["final_save_sha256"]:
                raise ValueError("changed battery after collection")
        if link is not None and link != _link(path, link["slot"], hashes):
            raise ValueError("parent provenance mismatch")
        first = first or (report, hashes)
        if run.get("blank") is True and "parent" not in run and "initial_save_sha256" not in run:
            return first
        link = run.get("parent")
        if not hashes or run.get("blank") is not False or not link or link["sha256"] != run["initial_save_sha256"]:
            raise ValueError("missing parent provenance")
        path = _field_path(link["batch"])


def verify_batch(path):
    """Recompute the delivery and image hashes back to a blank start."""
    return _verify_chain(Path(path).absolute())[0]
