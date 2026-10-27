import json
import threading

import numpy as np
import torch

from couch.agent import body, motor, s2, words
from couch.tests.test_body import FACT, S2, Words


def test_local_encoding_cannot_block_the_controller_thread(monkeypatch):
    entered, released, returned = threading.Event(), threading.Event(), threading.Event()
    client = s2.Local(workers=1)
    future = []

    def encode(*args, **kwargs):
        entered.set()
        assert released.wait(5)
        return True, np.zeros(16, np.uint8)

    def invoke():
        future.append(client.ask("own frame", [np.zeros((8, 8, 3), np.uint8)], scale=1))
        returned.set()

    monkeypatch.setattr(s2.cv2, "imencode", encode)
    monkeypatch.setattr(client, "call", lambda *args, **kwargs: {"ok": True})
    caller = threading.Thread(target=invoke)
    caller.start()
    try:
        assert entered.wait(2)
        assert returned.wait(.2), "Local.ask blocks its caller while encoding images"
    finally:
        released.set()
        caller.join(5)
        if future:
            assert future[0].result(5) == {"ok": True}
        client.close()


def test_body_load_uses_local_provider_without_codex_or_point_budget(tmp_path, monkeypatch):
    parent = tmp_path / "parent.pt"
    notebook = tmp_path / "notebook"
    notebook.mkdir()
    (notebook / "notebook.md").write_text("Own retained observations.")
    torch.save({"dyn": motor.Dyn(FACT).state_dict(), "foot": motor.Foot().state_dict(),
                "flow": motor.Flow(FACT).state_dict(), "reflex": motor.Head().state_dict()}, parent)
    calls = []

    class Local(S2):
        def __init__(self, **kwargs):
            super().__init__()
            self.weekly = None
            calls.append(kwargs)

    def codex(*args, **kwargs):
        raise AssertionError("local Body.load tried to initialize Codex")

    monkeypatch.setattr(s2, "Local", Local)
    monkeypatch.setattr(s2, "S2", codex)
    monkeypatch.setattr(words, "Words", lambda *args, **kwargs: Words())
    actor = body.load(parent, 1, FACT, device="cpu", goals="think", learn=False,
                      run=str(tmp_path / "read"), notebook=str(notebook), brief="BRIEF", points=0,
                      thinker="local", local_model="cached-local-vlm", local_url="http://127.0.0.1:9999/v1/chat/completions")
    try:
        assert len(calls) == 1
        assert calls[0]["model"] == actor.th.model == "cached-local-vlm"
        assert calls[0]["url"] == "http://127.0.0.1:9999/v1/chat/completions"
        assert actor.th.cap is None and actor.th.s2.weekly is None
        assert actor.th.free()
        provider = json.loads((tmp_path / "read/body/provider.jsonl").read_text().splitlines()[-1])
        assert provider["provider"] == "local" and provider["model"] == "cached-local-vlm"
        saved = tmp_path / "saved.pt"
        torch.save({"heads": actor.ctrl.state_dict(), "ctrl": actor.ctrl.state_dict(), "w": actor.w, "pw": actor.pw,
                    "meta": actor.meta, "thinker_provider": actor.thinker_provider}, saved)
    finally:
        actor.stop()
    inherited = body.load(saved, 1, FACT, device="cpu", goals="think", learn=False,
                          run=str(tmp_path / "inherited"), notebook=str(notebook), brief="BRIEF", points=0)
    try:
        assert len(calls) == 2
        assert inherited.th.model == calls[1]["model"] == "cached-local-vlm"
        assert inherited.thinker_provider["provider"] == "local"
        assert inherited.th.cap is None
    finally:
        inherited.stop()
