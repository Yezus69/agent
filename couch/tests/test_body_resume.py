import copy
import hashlib
import threading
from concurrent.futures import Future

import numpy as np
import pytest
import torch

from couch.agent import body, motor, play, point, s2, words
from couch.tests.test_body import BUTTONS, CAMERA, FACT, S2, Box, Eyes, Hud, Tokens, synth
from couch.tests.test_play_learner import Env
from couch.tests.test_point import fill


class StoredWords(words.Words):
    def __init__(self, device="cpu"):
        self.device, self.dim, self.lock = torch.device("cpu"), 256, threading.Lock()
        self.index, self.texts, self.table = {}, [], torch.zeros(0, self.dim)

    def embed(self, texts):
        seeds = [int.from_bytes(hashlib.sha256(t.encode()).digest()[:4], "little") for t in texts]
        return torch.stack([torch.nn.functional.normalize(torch.randn(self.dim, generator=torch.Generator().manual_seed(s)), dim=0) for s in seeds])


class Meter(S2):
    value = 0

    def __init__(self, **kw):
        super().__init__()
        self.weekly, self.max_weekly = self.value, kw.get("max_weekly")


@pytest.fixture(scope="session")
def resume_parent(tmp_path_factory):
    parent = tmp_path_factory.mktemp("resume_parent") / "parent.pt"
    notebook = parent.parent / "notebook"
    notebook.mkdir(parents=True)
    (notebook / "notebook.md").write_text("Experience retained across ordinary restarts.\n")
    torch.manual_seed(23)
    torch.save({"dyn": motor.Dyn(FACT).state_dict(), "foot": motor.Foot().state_dict(), "flow": motor.Flow(FACT).state_dict(), "reflex": motor.Head().state_dict()}, parent)
    return parent


@pytest.fixture
def factory(tmp_path, monkeypatch, resume_parent):
    monkeypatch.setattr(body, "CAPACITY", 512)
    monkeypatch.setattr(body, "BATCH", 8)
    monkeypatch.setattr(point, "FRAMES", 64)
    monkeypatch.setattr(point, "BATCH", 8)
    monkeypatch.setattr(words, "Words", StoredWords)
    monkeypatch.setattr(s2, "S2", Meter)
    monkeypatch.setattr(Meter, "value", 0)
    monkeypatch.setenv("BODY_WORDS_DEVICE", "cpu")
    monkeypatch.setenv("BODY_CAP", "25")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    agents = []

    def make(source=None, **kw):
        options = {"n": 8, "factors": FACT, "device": "cpu", "goals": "think", "samples": 16, "seed": 19, "learn": True,
                   "run": tmp_path / "agent", "brief": "BRIEF", "buttons": BUTTONS, "camera": CAMERA, "points": 5}
        options.update(kw)
        a = body.load(source or resume_parent, **options)
        agents.append(a)
        return a

    yield make
    for a in agents:
        a.halt = True
        if a.thread is not None:
            a.thread.join(10)
            assert not a.thread.is_alive()
        if a.th is not None:
            a.th.stop()
            a.th.embedder.shutdown(wait=True)
        a.disk.shutdown(wait=True)
    torch.set_num_threads(previous)


def equal(a, b):
    if torch.is_tensor(a):
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
    elif isinstance(a, np.ndarray):
        assert a.shape == b.shape and a.dtype == b.dtype
        if a.dtype.names:
            for k in a.dtype.names:
                equal(a[k], b[k])
        else:
            np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal(x, y)
    else:
        assert a == b


def populate(a):
    synth(a, 96, seed=41)
    fill(a.pt, 32, seed=8, did=100)
    a.th.did, a.sid = 200, 80
    a.chunks.gseq(1, 2, torch.device("cpu"))
    a.plan.rng.random(3)
    for _ in range(2):
        assert a.update()
        assert a.pt.train(a.t)
    assert set(a.loss) == {k + suffix for k in ("C", "R", "Q", "D") for suffix in ("", "_base")}
    assert a.opt.state and a.pt.opt.state
    assert any(not torch.equal(v, a.ctrl.state_dict()[k]) for k, v in a.live.state_dict().items())


def checkpoint(a):
    path = a.dir.parent / "learner.pt"
    done = a.save(path)
    assert isinstance(done, Future)
    done.result(timeout=15)
    assert torch.load(path, map_location="cpu", weights_only=False)["resume"]["version"] == 1
    return path


def observed(a):
    return copy.deepcopy({"live": a.live.state_dict(), "base": a.base.state_dict(), "ctrl": a.ctrl.state_dict(), "opt": a.opt.state_dict(),
                          "data": a.data[:a.ndata], "words": a.words.state(), "point": a.pt.resume_state(),
                          "body": {k: getattr(a, k) for k in ("t", "sid", "steps", "used", "above", "loss", "next_check", "next_pcheck", "w", "pw", "gates", "curves")}})


def continuation(a):
    for _ in range(3):
        assert a.update()
        assert a.pt.train(a.t)
    samples = {"actor": a.rng.integers(10000, size=12), "replay": a.replay_rng.integers(10000, size=12),
               "planner": a.plan.rng.integers(10000, size=12), "chunks_numpy": a.chunks.rng.integers(10000, size=12),
               "chunks": a.chunks.gseq(2, 3, torch.device("cpu")), "torch": torch.rand(12)}
    return observed(a), samples


@pytest.mark.parametrize("shuffle", [False, True])
def test_full_resume_matches_uninterrupted_updates_and_randomness(factory, monkeypatch, shuffle):
    a = factory(shuffle=shuffle)
    populate(a)
    path = checkpoint(a)
    saved = observed(a)
    expected, randoms = continuation(a)
    monkeypatch.setattr(StoredWords, "embed", lambda self, texts: pytest.fail("saved words must not be re-embedded"))
    b = factory(path, seed=9876, shuffle=shuffle)
    equal(saved, observed(b))
    torch.manual_seed(1927)
    torch.rand(99)
    b.prepare(saved["body"]["t"])
    actual, resumed_randoms = continuation(b)
    equal(expected, actual)
    equal(randoms, resumed_randoms)


def test_reset_optimizer_mutant_is_detected_by_continuation_comparison(factory):
    a = factory()
    populate(a)
    path = checkpoint(a)
    expected, _ = continuation(a)
    b = factory(path, seed=9876)
    b.prepare(b.t)
    b.opt.state.clear()
    b.pt.opt.state.clear()
    actual, _ = continuation(b)
    with pytest.raises(AssertionError):
        equal(expected, actual)


def test_production_live_restores_rng_after_encoder_warmup_before_start(factory, monkeypatch):
    a = factory()
    a.t = 77
    path = checkpoint(a)
    saved = torch.load(path, map_location="cpu", weights_only=False)["resume"]["rng"]
    b = factory(path, seed=9876)
    seen = {}

    class RandomEyes(Eyes):
        def __init__(self, *args, **kw):
            torch.rand(23)

        def __call__(self, frames):
            torch.rand(31)
            seen["warmup"] = torch.get_rng_state().clone()
            return super().__call__(frames)

    def start():
        seen["start"] = torch.get_rng_state().clone()
        seen["replay"] = copy.deepcopy(b.replay_rng.bit_generator.state)

    monkeypatch.setattr(play, "Eyes", RandomEyes)
    monkeypatch.setattr(b, "start", start)
    monkeypatch.setattr(b, "stop", lambda: None)
    play.live(Box(b.dir.parent, b.n, 10), b.dir.parent, 0, Tokens(), b, Hud(), film=0, device="cpu", tick0=77, seed=91)
    assert not torch.equal(seen["warmup"], saved["cpu"])
    equal(seen["start"], saved["cpu"])
    equal(seen["replay"], saved["replay"])
    monkeypatch.setattr(b, "prepare", lambda tick0: None)
    play.live(Box(b.dir.parent, b.n, 10), b.dir.parent, 0, Tokens(), b, Hud(), film=0, device="cpu", tick0=77, seed=91)
    with pytest.raises(AssertionError):
        equal(seen["start"], saved["cpu"])


def test_replay_quotas_and_counter_state_do_not_reset(factory):
    a = factory()
    populate(a)
    training = int((~a.data[:a.ndata]["held"]).sum())
    a.used.update({k: body.RATIO * training for k in ("C", "R", "Q", "D")})
    a.pt.used = point.RATIO * int((~a.pt.rows[:a.pt.nr]["held"]).sum())
    a.above.update({"R": 1, "Q": 2})
    a.next_check, a.next_pcheck = a.t + 123, a.t + 29
    a.pt.full = 7
    path = checkpoint(a)
    b = factory(path)
    equal(observed(a), observed(b))
    assert not b.update() and not b.pt.train(b.t)


@pytest.mark.parametrize("change", ["missing_optimizer", "missing_quota", "bad_replay_word", "bad_pointer_frame", "bad_words"])
def test_incomplete_or_corrupt_training_state_is_rejected(factory, change):
    a = factory()
    populate(a)
    path = checkpoint(a)
    sd = torch.load(path, map_location="cpu", weights_only=False)
    r = sd["resume"]
    if change == "missing_optimizer":
        del r["opt"]
    elif change == "missing_quota":
        del r["training"]["used"]
    elif change == "bad_replay_word":
        r["data"]["c"][0] = 100000
    elif change == "bad_pointer_frame":
        r["point"]["rows"]["f"][0] = 100000
    else:
        r["words"]["texts"][1] = r["words"]["texts"][0]
    bad = path.with_name(change + ".pt")
    torch.save(sd, bad)
    with pytest.raises(ValueError):
        factory(bad)


@pytest.mark.parametrize("options", [{"samples": 32}, {"shuffle": True}, {"replan": 5}, {"brief": "CHANGED BRIEF"}])
def test_continuation_rejects_changed_configuration(factory, options):
    a = factory()
    path = checkpoint(a)
    with pytest.raises(ValueError):
        factory(path, **options)


def test_changed_parent_and_missing_full_state_are_rejected(factory):
    a = factory()
    path = checkpoint(a)
    sd = torch.load(path, map_location="cpu", weights_only=False)
    legacy = copy.deepcopy(sd)
    del legacy["resume"]
    old = path.with_name("legacy.pt")
    torch.save(legacy, old)
    with pytest.raises(ValueError, match="inference-only"):
        factory(old)
    sd["meta"]["manifest"]["parent"] = "wrong parent"
    bad = path.with_name("wrong_parent.pt")
    torch.save(sd, bad)
    with pytest.raises(ValueError, match="parent"):
        factory(bad)


def test_frozen_reads_preserve_closed_gates_in_full_and_legacy_checkpoints(factory):
    a = factory()
    a.w, a.pw = 0.0, 0.0
    path = checkpoint(a)
    b = factory(path, learn=False, run=a.dir.parent.parent / "read_full")
    assert b.w == 0.0 and b.pw == 0.0
    sd = torch.load(path, map_location="cpu", weights_only=False)
    del sd["resume"]
    old = path.with_name("legacy.pt")
    torch.save(sd, old)
    c = factory(old, learn=False, run=a.dir.parent.parent / "read_old")
    assert c.w == 0.0 and c.pw == 0.0


def test_resume_preserves_notebook_save_budget_and_ids_but_clears_physical_history(factory, monkeypatch):
    a = factory()
    populate(a)
    a.rt.fill(a.t)
    a.queue[0] = [{"do": "stale movement"}]
    a.asktok[0] = (a.t, torch.zeros(15, 20, 64, dtype=torch.int8))
    a.buf_t.fill(a.t)
    a.shave.fill(True)
    a.open.append({"unresolved": True})
    normal_save = a.dir.parent / "sims" / "sim0" / "sm64_save_file.bin"
    normal_save.parent.mkdir(parents=True)
    normal_save.write_bytes(b"ordinary persistent game save")
    a.th.book.note(0, a.t, "A retained experience.")
    path = checkpoint(a)
    notebook = {str(p.relative_to(a.th.book.root)): p.read_bytes() for p in a.th.book.root.rglob("*") if p.is_file()}
    monkeypatch.setattr(Meter, "value", 7)
    b = factory(path, points=20)
    b.prepare(a.t)
    assert b.th.cap == a.th.cap == 25 and b.th.did == a.th.did and b.sid == a.sid
    assert b.t == a.t and b.ndata == a.ndata
    assert normal_save.read_bytes() == b"ordinary persistent game save"
    assert notebook == {str(p.relative_to(b.th.book.root)): p.read_bytes() for p in b.th.book.root.rglob("*") if p.is_file()}
    assert not b.open and not any(b.queue) and all(x is None for x in b.asktok)
    assert (b.rt == -1).all() and (b.buf_t < 0).all() and not b.shave.any()
    assert torch.load(path, map_location="cpu", weights_only=False)["resume"]["boundary_censored"] == 1
    with pytest.raises(ValueError, match="original run"):
        factory(path, run=a.dir.parent.parent / "different_run")


def test_async_checkpoint_keeps_previous_file_until_atomic_publish(factory, monkeypatch):
    a = factory()
    path = checkpoint(a)
    old = path.read_bytes()
    entered, release = threading.Event(), threading.Event()
    original = torch.save

    def blocked(*args, **kw):
        entered.set()
        assert release.wait(10)
        return original(*args, **kw)

    monkeypatch.setattr(torch, "save", blocked)
    a.start()
    try:
        done = a.save(path)
        assert isinstance(done, Future)
        assert entered.wait(5)
        assert not done.done() and path.read_bytes() == old
        assert a.lock.acquire(blocking=False)
        a.lock.release()
        release.set()
        done.result(timeout=10)
    finally:
        release.set()


def test_failed_write_keeps_the_previous_checkpoint(factory, monkeypatch):
    a = factory()
    path = checkpoint(a)
    old = path.read_bytes()

    def failed(*args, **kw):
        raise OSError("injected write failure")

    monkeypatch.setattr(torch, "save", failed)
    with pytest.raises(OSError, match="injected"):
        a.save(path)
    assert path.read_bytes() == old


def test_word_append_during_snapshot_keeps_both_id_tables_consistent(factory, monkeypatch):
    a = factory()
    a.words.ids(["known before snapshot"])
    state = a.words.state

    def append_before_capture():
        a.words.ids(["arrived during snapshot"])
        return state()

    monkeypatch.setattr(a.words, "state", append_before_capture)
    path = checkpoint(a)
    sd = torch.load(path, map_location="cpu", weights_only=False)
    assert sd["words"] == sd["resume"]["words"]["texts"] == ["known before snapshot", "arrived during snapshot"]
    b = factory(path)
    equal(a.words.state(), b.words.state())


def test_resumed_live_marks_first_appended_store_row_as_a_reset(factory, monkeypatch):
    a = factory()
    a.t = 77
    path = checkpoint(a)
    b = factory(path)
    monkeypatch.setattr(play, "Eyes", Eyes)
    monkeypatch.setattr(b, "start", lambda: None)
    monkeypatch.setattr(b, "stop", lambda: None)
    store = motor.Store(b.dir.parent / "store", b.n, FACT, extra=True)
    play.live(Env(b.dir.parent, b.n, 4), b.dir.parent, 1, Tokens(), b, Hud(), store=store, film=0, device="cpu", tick0=77)
    flags = store.view("flag")
    assert len(flags) >= 2
    assert (flags[0] & 1).all() and not (flags[1:] & 1).any()
    assert not b.cold and (b.reset_at == 77).all()


def test_yoke_refers_to_the_same_gate_across_launch_directories(factory, monkeypatch, tmp_path):
    first, second = tmp_path / "launch_one", tmp_path / "launch_two"
    first.mkdir()
    second.mkdir()
    gate = first / "gate.json"
    gate.write_text('{"open": false}')
    monkeypatch.chdir(first)
    a = factory(yoke="gate.json")
    path = checkpoint(a)
    monkeypatch.chdir(second)
    b = factory(path, yoke=str(gate))
    assert a.yoke == b.yoke == str(gate)
    with pytest.raises(ValueError):
        factory(path, yoke="gate.json")
