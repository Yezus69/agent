import errno
import json
from types import SimpleNamespace

import numpy as np
import pytest

from couch.adapter import fleet
from couch.adapter.sm64 import MASKS, stick_xy
from couch.adapter.sm64_senses import BUTTONS
from scripts import star_practice as practice


class Endpoint:
    def __init__(self, index):
        self.index = index
        self.tick = 0
        self.proc = SimpleNamespace(sock=SimpleNamespace(sendall=lambda _: None), recv_frame=self.receive)

    def _send(self, x, y, mask, repeat):
        self.proc.sock.sendall(f"ACTFRAME {x} {y} {mask} {repeat}\n".encode())

    def receive(self):
        t = self.tick
        self.tick += 1
        return np.full((240, 320, 3), t + self.index, np.uint8), 3 + 3 * t, 2 + t


class FakeFleet:
    def __init__(self, n, run_dir, seed, *, gpus, legacy_boot, seeds):
        assert not run_dir.exists() and not legacy_boot and len(seeds) == n and seed is None
        self.sims = [Endpoint(i) for i in range(n)]

    def send(self, pads):
        for sim, pad in zip(self.sims, pads, strict=True):
            sim._send(*stick_xy(int(pad[0])), int(MASKS[pad[1:] == 2].sum()), 3)

    def recv(self):
        return np.stack([s.proc.recv_frame()[0] for s in self.sims])

    def close(self):
        pass


class Actor:
    def reset(self, n):
        self.n = n
        self.calls = 0

    def act(self, rgb):
        assert rgb.shape == (self.n, 240, 320, 3)
        self.calls += 1
        pad = np.zeros((self.n, len(BUTTONS) + 1), np.uint8)
        pad[:, 0] = rgb[:, 0, 0, 0]
        pad[:, 1] = pad[:, 0] % 2
        return pad


@pytest.fixture(autouse=True)
def fake_bridge(monkeypatch):
    monkeypatch.delenv("STAR_LAB", raising=False)
    monkeypatch.setattr(fleet, "Fleet", FakeFleet)


def test_capture_full_input_cadence_and_sampled_rgb(tmp_path):
    for i in range(2):
        path = tmp_path / str(i)
        actor = Actor()
        report = practice.collect(path, actor, [10, 20], 11)
        assert actor.calls == 11 and report["policy_pads"] == 22
        assert report["body_hours"] == 22 / 36000 and report["wire_replies"] == 24
        assert practice.verify_batch(path) == report
        assert sum(p.stat().st_size for p in path.iterdir()) < practice.estimate_bytes(2, 11)
        assert np.load(path / "rgb.npy").shape == (2, 2, 240, 320, 3)
        assert np.load(path / "inputs.npy").shape == (2, 11, 60, 80, 3)
        assert (path / "verification.json").is_file()
        with pytest.raises(FileExistsError):
            practice.collect(path, actor, [10, 20], 11)
    assert len(list(tmp_path.rglob("verification.json"))) == 2


@pytest.mark.parametrize("name", ["inputs.npy", "rgb.npy", "wire.npz", "actions.npz"])
def test_modified_evidence_fails_reverification(tmp_path, name):
    path = tmp_path / "batch"
    practice.collect(path, Actor(), [1], 3)
    if name.endswith(".npy"):
        frames = np.load(path / name, mmap_mode="r+")
        frames[0, int(name == "inputs.npy"), 0, 0, 0] ^= 1
        frames.flush()
    else:
        with np.load(path / name) as archive:
            data = dict(archive)
        if name == "wire.npz":
            data["sent"][0, 1, 0] += 1
        else:
            data["seeds"][0] += 1
        np.savez(path / name, **data)
    with pytest.raises(ValueError):
        practice.verify_batch(path)


def test_broken_actor_keeps_charged_partial(tmp_path):
    class Broken(Actor):
        def act(self, rgb):
            pad = super().act(rgb)
            if self.calls == 3:
                pad[0, 1] = 2
            return pad

    path = tmp_path / "partial"
    with pytest.raises(ValueError, match="invalid actor output"):
        practice.collect(path, Broken(), [1], 6)
    assert json.loads((path / "run.json").read_text())["ticks"] == 2
    assert (path / "wire.npz").is_file() and not (path / "verification.json").exists()


def test_preflight_preserves_blank_boundary_and_free_disk(tmp_path, monkeypatch):
    path = tmp_path / "batch"
    with pytest.raises(TypeError):
        practice.collect(path, Actor(), [1], 6, save=tmp_path)
    with pytest.raises(ValueError):
        practice.collect(path, Actor(), [-1], 6)
    monkeypatch.setattr(practice.shutil, "disk_usage", lambda _: SimpleNamespace(free=1))
    with pytest.raises(OSError) as exc:
        practice.collect(path, Actor(), [1], 6)
    assert exc.value.errno == errno.ENOSPC and not path.exists()


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    monkeypatch.setenv("STAR_LAB", str(tmp_path))
    snapshots = []

    class BatteryFleet(FakeFleet):
        def __init__(self, n, run_dir, seed, *, gpus, legacy_boot, seeds):
            assert not legacy_boot
            self.sims = [Endpoint(i) for i in range(n)]
            self.files = [run_dir / f"sim{i}" / fleet.SAVE for i in range(n)]
            snapshots.append([f.read_bytes() if f.exists() else None for f in self.files])

        def close(self):
            for i, file in enumerate(self.files):
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(bytes([len(snapshots) * 10 + i]) * 512)

    monkeypatch.setattr(fleet, "Fleet", BatteryFleet)
    paths = [tmp_path / f"round-{i:04}" / "field/evidence/batch" for i in (1, 2, 3)]
    return paths, snapshots


def test_campaign_links_frozen_native_saves_and_checks_ancestry(campaign):
    (a, b, c), boots = campaign
    seeds = practice.PRACTICE[:2]
    practice.collect(a, Actor(), seeds, 3)
    practice.continue_play(b, Actor(), seeds, 2, parent=a, slot=1)
    report = practice.continue_play(c, Actor(), seeds, 1, parent=b, slot=0)
    assert boots == [[None, None], [bytes([11]) * 512] * 2, [bytes([20]) * 512] * 2]
    assert practice.verify_batch(c) == report
    before = json.loads((a / "run.json").read_text())
    after = json.loads((b / "run.json").read_text())
    assert before["blank"] and not after["blank"]
    assert before["final_save_sha256"][1] == after["initial_save_sha256"] == after["parent"]["sha256"]
    assert after["parent"]["batch"] == str(a)
    raw = np.load(a / "inputs.npy", mmap_mode="r+")
    raw[0, 1, 0, 0, 0] ^= 1
    raw.flush()
    with pytest.raises(ValueError):
        practice.verify_batch(c)


def test_changed_after_verification_cannot_boot(campaign):
    (a, b, _), boots = campaign
    seeds = practice.PRACTICE[:1]
    practice.collect(a, Actor(), seeds, 2)

    class Changed(Actor):
        def reset(self, n):
            (a / "sims/sim0" / fleet.SAVE).write_bytes(bytes([33]) * 512)

    with pytest.raises(ValueError, match="source changed"):
        practice.continue_play(b, Changed(), seeds, 3, parent=a, slot=0)
    assert len(boots) == 1 and not (b / "verification.json").exists()


@pytest.mark.parametrize("bad", ["mutated", "hardlink", "symlink", "raw", "seeds", "slot", "other_campaign", "old"])
def test_reject_unverified_continuation(campaign, monkeypatch, bad):
    (a, b, _), boots = campaign
    seeds = practice.PRACTICE[:1]
    root = a.parents[3]
    if bad == "old":
        monkeypatch.delenv("STAR_LAB")
    practice.collect(a, Actor(), seeds, 2)
    monkeypatch.setenv("STAR_LAB", str(root))
    battery = a / "sims/sim0" / fleet.SAVE
    if bad == "mutated":
        battery.write_bytes(bytes([55]) * 512)
    elif bad == "hardlink":
        (a / "second-link").hardlink_to(battery)
    elif bad == "symlink":
        original = battery.rename(a / "battery")
        battery.symlink_to(original)
    elif bad == "raw":
        a = battery
    elif bad == "seeds":
        seeds = [0]
    elif bad == "other_campaign":
        monkeypatch.setenv("STAR_LAB", str(root / "other"))
    with pytest.raises((ValueError, OSError)):
        practice.continue_play(b, Actor(), seeds, 3, parent=a, slot=3 if bad == "slot" else 0)
    assert len(boots) == 1 and not b.exists()
