import base64
import io
import json

import numpy as np
from PIL import Image

from couch.brain.vge import archive


def test_views_in_order_and_only_unambiguous_choices_count(monkeypatch):
    frames = np.broadcast_to(np.array([0, 80, 160], np.uint8)[:, None, None, None], (3, 32, 32, 3))
    encoded = archive._encode_cropped_jpg(frames)
    strip = np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded))))
    assert strip[0, 128::256, 0].tolist() == [0, 80, 160]

    def send(request, timeout):
        payload = json.loads(request.data)
        text = payload["messages"][0]["content"][0]["text"]
        assert text.startswith("My manual")
        assert "castle" not in text.lower()
        msg = {"choices": [{"message": {"content": next(replies)}}]}
        return io.BytesIO(json.dumps(msg).encode())

    monkeypatch.setattr(archive.urllib.request, "urlopen", send)
    replies = iter(['{"winner":"A"}', '```json\n{"winner":"B"}\n```', '{"winner":"TIE"}', "unsure A"])
    for want in [1, -1, 0, None]:
        assert archive._query_vlm_pair("http://localhost", "local", encoded, encoded, "My manual") == want


def test_only_consistent_votes_on_current_frames_change_search_priority(monkeypatch):
    from types import SimpleNamespace

    from couch.brain.uni.memory import VisualFrontierMemory

    store = VisualFrontierMemory("cpu")
    a = SimpleNamespace(b64_crop="left", vlm_matches=0, vlm_elo=0.0)
    b = SimpleNamespace(b64_crop="right", vlm_matches=0, vlm_elo=0.0)
    store.entries.update({1: a, 2: b})
    pair = (1, "left", 2, "right")
    votes = iter([None, 1, 1, 1, -1, -1, 1])
    monkeypatch.setattr(archive, "_query_vlm_pair", lambda *args: next(votes))

    archive.compare_frontiers(store, pair)
    assert store._vlm_errors == store._vlm_calls == 1 and a.vlm_matches == 0
    archive.compare_frontiers(store, pair)
    assert a.vlm_matches == 1 and a.vlm_elo == b.vlm_elo == 0
    archive.compare_frontiers(store, pair)
    assert a.vlm_elo > 0 > b.vlm_elo and store._vlm_agreed == 1
    a.b64_crop = "replacement"
    archive.compare_frontiers(store, pair)
    assert a.vlm_matches == 2 and store._vlm_agreed == 1
