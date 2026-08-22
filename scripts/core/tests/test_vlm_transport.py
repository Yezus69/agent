"""GOLDEN — the VLM transport preserves llama.cpp slot-cache semantics."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "core"))

from vlm import ChatSession  # noqa: E402


def test_llamacpp_slot_payload_and_monotone_history() -> None:
    requests: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            size = int(self.headers["Content-Length"])
            payload = json.loads(self.rfile.read(size))
            requests.append({"path": self.path, "payload": payload})
            body = json.dumps({
                "choices": [{"message": {"content": "ok"}}],
                "timings": {"prompt_n": len(payload["messages"])},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *_args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        session = ChatSession(
            f"http://127.0.0.1:{server.server_port}", slot_id=3,
            preamble="play", timeout=2.0)
        assert session.send(None, "first") == "ok"
        assert session.send(None, "second") == "ok"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    assert len(requests) == 2
    first = requests[0]
    second = requests[1]
    assert first["path"] == second["path"] == "/v1/chat/completions"
    for request in requests:
        payload = request["payload"]
        assert payload["id_slot"] == 3
        assert payload["cache_prompt"] is True
        assert payload["chat_template_kwargs"] == {
            "enable_thinking": False,
        }
        assert "model" not in payload
    assert len(first["payload"]["messages"]) == 3
    assert len(second["payload"]["messages"]) == 5
    assert second["payload"]["messages"][:3] == \
        first["payload"]["messages"]
    print("PASS llama.cpp receives a pinned slot and monotone cacheable prefix")


if __name__ == "__main__":
    test_llamacpp_slot_payload_and_monotone_history()
    print("ALL PASS VLM transport")
