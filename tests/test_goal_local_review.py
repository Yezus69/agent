import base64
import json
import subprocess
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

from couch.agent import body, motor, s2, words
from couch.tests.test_body import FACT, S2, Words


@pytest.mark.parametrize("provider", ["Local", "Claude"])
def test_local_encoding_cannot_block_the_controller_thread(monkeypatch, provider):
    entered, released, returned = threading.Event(), threading.Event(), threading.Event()
    client = getattr(s2, provider)(workers=1)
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


@pytest.mark.parametrize("provider_name,model", [("local", "cached-local-vlm"), ("claude", "haiku")])
def test_body_load_uses_local_provider_without_codex_or_point_budget(tmp_path, monkeypatch, provider_name, model):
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

    monkeypatch.setattr(s2, "Local" if provider_name == "local" else "Claude", Local)
    monkeypatch.setattr(s2, "S2", codex)
    monkeypatch.setattr(words, "Words", lambda *args, **kwargs: Words())
    actor = body.load(parent, 1, FACT, device="cpu", goals="think", learn=False,
                      run=str(tmp_path / "read"), notebook=str(notebook), brief="BRIEF", points=0,
                      thinker=provider_name, thinker_model=model, local_url="http://127.0.0.1:9999/v1/chat/completions")
    try:
        assert len(calls) == 1
        assert calls[0]["model"] == actor.th.model == model
        assert calls[0]["url"] == "http://127.0.0.1:9999/v1/chat/completions"
        assert actor.th.cap is None and actor.th.s2.weekly is None
        assert actor.th.free()
        provider = json.loads((tmp_path / "read/body/provider.jsonl").read_text().splitlines()[-1])
        assert provider["provider"] == provider_name and provider["model"] == model
        saved = tmp_path / "saved.pt"
        torch.save({"heads": actor.ctrl.state_dict(), "ctrl": actor.ctrl.state_dict(), "w": actor.w, "pw": actor.pw,
                    "meta": actor.meta, "thinker_provider": actor.thinker_provider}, saved)
    finally:
        actor.stop()
    inherited = body.load(saved, 1, FACT, device="cpu", goals="think", learn=False,
                          run=str(tmp_path / "inherited"), notebook=str(notebook), brief="BRIEF", points=0)
    try:
        assert len(calls) == 2
        assert inherited.th.model == calls[1]["model"] == model
        assert inherited.thinker_provider["provider"] == provider_name
        assert inherited.th.cap is None
    finally:
        inherited.stop()


@pytest.mark.parametrize("is_error,returncode", [(False, 0), (True, 0), (False, 1)])
def test_claude_structured_transport_preserves_actual_model_and_rejects_errors(tmp_path, monkeypatch, is_error, returncode):
    answer = {"preference": "equal", "evidence": "No change is visible.", "objective_event": False}
    captured = {}

    def run(command, **kwargs):
        captured.update(command=command, **kwargs)
        assert Path(kwargs["cwd"]).is_dir()
        assert list(Path(kwargs["cwd"]).iterdir()) == []
        raw = {"type": "result", "is_error": is_error, "structured_output": answer,
               "result": '{"wrong":"text fallback must not override structured output"}',
               "modelUsage": {"claude-haiku-5-5": {"inputTokens": 10}},
               "usage": {"input_tokens": 10}, "total_cost_usd": .031}
        stdout = json.dumps({"type": "system", "subtype": "init"}) + "\n" + json.dumps(raw) + "\n"
        return subprocess.CompletedProcess(command, returncode, stdout, "")

    monkeypatch.setattr(subprocess, "run", run)
    path = tmp_path / "claude.jsonl"
    client = s2.Claude(model="haiku", workers=1, log=str(path), timeout=23)
    schema = {"type": "object", "properties": {"preference": {"type": "string"}}}
    try:
        result = client.ask("Only own observations.", [np.full((8, 8, 3), 42, np.uint8)],
                            schema=schema, scale=1, key="own:1").result(5)
        assert result == (None if is_error or returncode else answer)
        command = captured["command"]
        for flag, value in (("--model", "haiku"), ("--input-format", "stream-json"),
                            ("--output-format", "stream-json"), ("--tools", ""),
                            ("--setting-sources", ""), ("--permission-mode", "dontAsk")):
            assert command[command.index(flag) + 1] == value
        for flag in ("--verbose", "--strict-mcp-config", "--no-session-persistence"):
            assert flag in command
        assert json.loads(command[command.index("--mcp-config") + 1]) == {"mcpServers": {}}
        assert json.loads(command[command.index("--json-schema") + 1]) == schema
        assert captured["timeout"] == 23
        message = json.loads(captured["input"])
        content = message["message"]["content"]
        assert content[0] == {"type": "text", "text": "Only own observations."}
        pixels = s2.cv2.imdecode(np.frombuffer(base64.b64decode(content[1]["source"]["data"]), np.uint8), s2.cv2.IMREAD_COLOR)
        assert pixels.shape == (8, 8, 3) and abs(float(pixels.mean()) - 42) < 1
        recorded = json.loads(path.read_text())
        assert recorded["meta"]["modelUsage"] == {"claude-haiku-5-5": {"inputTokens": 10}}
        assert client.stats()["claude_actual_models"] == ["claude-haiku-5-5"]
        assert client.stats()["s2_fails"] == int(is_error or bool(returncode))
    finally:
        client.close()


@pytest.mark.parametrize("mutate", [False, True])
def test_frozen_prepare_records_proof_and_detects_an_injected_weight_update(tmp_path, mutate):
    from couch.tests.test_body import make
    actor, _ = make(tmp_path, n=1, learn=False, think=False)
    actor.prepare(0)
    assert actor.frozen_hash is not None
    if mutate:
        with torch.no_grad():
            next(actor.ctrl.parameters()).add_(1.)
        with pytest.raises(RuntimeError, match="frozen learned state changed"):
            actor.stop()
    else:
        actor.stop()
    records = [json.loads(line) for line in (tmp_path / "body/frozen_state.jsonl").read_text().splitlines()]
    assert [r["phase"] for r in records] == ["start", "end"]
    assert records[-1]["unchanged"] is not mutate
