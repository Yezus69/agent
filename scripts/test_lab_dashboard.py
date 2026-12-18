import hashlib
import json
import threading
from http.client import HTTPConnection

import lab_dashboard as dashboard
import pytest


@pytest.fixture()
def study(tmp_path, monkeypatch):
    folder = tmp_path / "cycle-20261217-184434"
    e = folder / "evidence"
    e.mkdir(parents=True)
    state = dict(stage="experiment", start=1, updated=2, assignment="Can it learn?", peers={"claude": "skipped"})
    (folder / "state.json").write_text(json.dumps(state))
    (e / "protocol.md").write_text("testing\n")
    (e / "protocol.sha256").write_text(hashlib.sha256(b"testing\n").hexdigest() + "  protocol.md")
    monkeypatch.setattr(dashboard, "LAB", tmp_path)
    monkeypatch.setattr(dashboard, "service", lambda: dict(active="running", timer="running", result="success"))
    monkeypatch.setattr(dashboard, "devices", lambda _: [])
    return folder


def test_public_messages_incremental(study):
    trace = study / "experiment.jsonl"

    def message(kind, phase, body):
        return json.dumps(dict(type="item.completed", item=dict(type=kind, phase=phase, text=body))) + "\n"

    first = message("reasoning", "commentary", "hidden") + message("mcp_tool_call", "commentary", "a" * 80000)
    first += message("agent_message", "commentary", "working")
    partial = message("agent_message", "commentary", "ready")
    trace.write_text(first + partial[:-3])
    assert dashboard.snapshot()["roles"]["experiment"]["updates"] == ["working"]
    with trace.open("a") as f:
        f.write(partial[-3:])
        f.write(message("agent_message", "unpublished", "hidden"))
    for _ in range(2):
        s = dashboard.snapshot()
        assert s["roles"]["experiment"]["updates"] == ["working", "ready"]
        assert "hidden" not in str(s)
        assert s["roles"]["claude"]["status"] == "skipped"
        assert s["protocol"] == "matched"


def test_dashboard_integrity(study):
    (study / "evidence/protocol.md").write_text("changed")
    assert dashboard.snapshot()["protocol"] == "changed"
    assert any("Protocol" in x for x in dashboard.snapshot()["alerts"])
    (study / "events.jsonl").write_text('{"role":"experiment","status":"failed","at":45}\n')
    assert dashboard.snapshot()["roles"]["experiment"]["status"] == "failed"


def test_gallery_is_readonly_and_range_safe(study):
    root = study / "evidence"
    file = root / "demo.mp4"
    file.write_bytes(b"12345678")
    (study / "secret").write_text("private")
    (root / "bad.jpg").symlink_to(study / "secret")
    (root / "report.jpg").hardlink_to(study / "secret")
    (root / "dir").symlink_to(study)
    with dashboard.LocalHTTP(("127.0.0.1", 0), dashboard.Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def request(url, method="GET", **headers):
            conn = HTTPConnection(*server.server_address, timeout=5)
            conn.request(method, url, headers=headers)
            response = conn.getresponse()
            result = response.status, response.read()
            conn.close()
            return result

        try:
            status, body = request("/api")
            assert status == 200
            (media,) = json.loads(body)["media"]
            url = "/media/" + study.name + "/" + media["id"]
            assert request(url, Range="bytes=2-4") == (206, b"345")
            assert request(url, Range="bytes=18-")[0] == 416
            assert request("/api", Host="unknown.test")[0] == 403
            assert request("/api", "POST")[0] == 501
            assert request("/api/../secret")[0] == 404
            assert request("/media/" + study.name + "/../secret")[0] == 404
            file.unlink()
            file.symlink_to(study / "secret")
            assert request(url)[0] == 404
        finally:
            server.shutdown()
            thread.join(timeout=2)


def test_core_usage_counts_threads_once():
    before = {0: (101, 50), 64: (210, 73)}
    after = {0: (201, 150), 64: (310, 73)}
    assert dashboard.utilization(before, after, [0, 64]) == 50
    assert dashboard.utilization(before, after, [64]) == 100
    assert dashboard.utilization(before, after, [0]) == 0
    assert dashboard.utilization(before, before, [0]) is None
    assert dashboard.utilization({0: (0, 0)}, {0: (25600, 25599)}, [0]) == 0.0039
