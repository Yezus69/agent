import base64
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from couch.configs import load
from couch.teacher import prompts, schema
from couch.teacher.client import WIDTH, Client, decode, encode, image_part, resize, som, som_box

CFG = load("sm64")
T = CFG["teacher"]["image_tokens"]
server = pytest.mark.skipif(not Client().health(), reason="llama-server down")
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no cuda")


@pytest.fixture(scope="module")
def J():
    root = "runs/m1_1/replay"
    off = np.memmap(f"{root}/offsets.bin", "i8", "r")

    def jpeg(i):
        with open(f"{root}/jpeg.bin", "rb") as f:
            f.seek(off[i])
            return f.read(int(off[i + 1] - off[i]))

    return jpeg


@pytest.fixture(scope="module")
def client():
    return Client()


def part_image(part):
    return decode(base64.b64decode(part["image_url"]["url"].split(",", 1)[1]))


def live_ctx(J):
    return {
        "narrative": "",
        "brief": CFG["brief"],
        "controls": "",
        "hud": "lives (counter, top-left), stars (counter, top-right)",
        "done": [],
        "active": "",
        "stats": "t=300 s; map 12 nodes; births 1.0/min; ctrl 0.3",
        "thumbs": [(i, J(1500 + 300 * i)) for i in range(5)],
        "clip": [J(2950 + 10 * i) for i in range(6)],
        "current": J(3000),
    }


def strategy_ctx(J):
    return {
        "narrative": "",
        "brief": CFG["brief"],
        "ledger_summary": "",
        "thumbs": [(i, J(1500 + 300 * i)) for i in range(8)],
    }


def test_image_part_widths(J):
    j = J(3000)
    for b, w in WIDTH.items():
        im = part_image(image_part(j, b))
        assert im.shape[1] == w and abs(im.shape[0] - w * 3 / 4) <= 1
    assert image_part(j, 70)["image_url"]["url"] == "data:image/jpeg;base64," + base64.b64encode(j).decode()


@pytest.mark.parametrize("shape", [(240, 320), (176, 320), (320, 176), (64, 64)])
def test_qwen_image_budgets(shape):
    jpeg = encode(np.zeros((*shape, 3), np.uint8))
    for budget in WIDTH:
        im = part_image(image_part(jpeg, budget, "qwen"))
        h, w = im.shape[:2]
        tokens = max(1, int(h / 32 + 0.5)) * max(1, int(w / 32 + 0.5))
        assert 0 < tokens <= budget
        assert abs(h / w - shape[0] / shape[1]) <= 1 / w
        if shape == (240, 320):
            assert w == {70: 288, 140: 416, 280: 608, 560: 864}[budget]


@pytest.mark.parametrize(
    "name, family", [("Gemma-4-Q4_0.gguf", "gemma"), ("Qwen3.8-27B.gguf", "qwen"), ("other", None)]
)
def test_teacher_model_encoding(name, family):
    client, requests = Client(), []
    client.conn = SimpleNamespace(
        request=lambda *args: requests.append(args),
        getresponse=lambda: SimpleNamespace(read=lambda: json.dumps(dict(data=[dict(id=name)])).encode()),
    )
    if family is None:
        with pytest.raises(ValueError, match="Unknown teacher image encoding"):
            client.model()
    else:
        assert client.model() == dict(name=name, image_model=family)
        assert client.image_model == family
    assert requests == [("GET", "/v1/models")]


@server
def test_image_tokens_within_budget(J, client):
    def toks(parts):
        return client.chat(
            [{"role": "system", "content": prompts.SYSTEM}, {"role": "user", "content": parts}], "HUD_CHANGE"
        )

    base = toks([prompts.text("Read the value.")]).prompt_tokens
    for b in WIDTH:
        n = toks([prompts.text("Read the value."), image_part(J(3000), b)]).prompt_tokens - base
        assert 0 < n <= b, (b, n)
    crop = encode(decode(J(3000))[10:50, 20:70])
    assert toks([prompts.text("Read the value."), image_part(crop, T["thumb"])]).prompt_tokens - base <= T["thumb"]


def test_som_roundtrip(J):
    cols, rows = schema.COLS, schema.ROWS
    boxes = [som_box(f"{chr(65 + c)}{r + 1}") for c in range(cols) for r in range(rows)]
    assert boxes[0] == [0, 0, 200, 125] and boxes[-1] == [800, 875, 1000, 1000]
    assert sum((y2 - y1) * (x2 - x1) for y1, x1, y2, x2 in boxes) == 1000 * 1000 and len(set(map(tuple, boxes))) == 40
    with pytest.raises(AssertionError):
        som_box("I1")
    s = som(J(3000))
    im = part_image(image_part(s, T["current"]))
    plain = resize(decode(J(3000)), WIDTH[T["current"]])
    assert im.shape == plain.shape and im.shape[1] == WIDTH[T["current"]]
    diff = np.abs(im.astype(int) - plain.astype(int)).mean(-1)
    y1, x1, y2, x2 = som_box("D3")
    h, w = im.shape[:2]
    cell = diff[y1 * h // 1000 : y2 * h // 1000, x1 * w // 1000 : x2 * w // 1000]
    assert (
        cell[:, 0].mean() > 20
        and cell[0, :].mean() > 20
        and cell[cell.shape[0] // 2 :, cell.shape[1] // 2 :].mean() < 5
    )


def test_messages_shapes(J):
    m = prompts.messages("LIVE", live_ctx(J))
    assert m[0] == {"role": "system", "content": prompts.SYSTEM} and m[1]["role"] == "user"
    parts = m[1]["content"]
    assert sum(p["type"] == "image_url" for p in parts) == 12 and parts[-1]["type"] == "text"
    assert (
        parts[0]["text"].startswith("Narrative:") and [p["text"] for p in parts if p["type"] == "text"][7] == "node 0"
    )
    assert [p["text"] for p in parts if p["type"] == "text"][12] == "t-5 s"
    sizes = [part_image(p).shape[1] for p in parts if p["type"] == "image_url"]
    assert sizes == [WIDTH[T["thumb"]]] * 5 + [WIDTH[T["clip"]]] * 6 + [WIDTH[T["current"]]]
    stuck = prompts.messages("LIVE", live_ctx(J) | {"stuck": True, "failure_clips": [[J(10)] * 6]})[1]["content"]
    assert sum(p["type"] == "image_url" for p in stuck) == 18
    som_parts = prompts.messages("POINT", {"current": J(3000), "som": True})[1]["content"]
    assert (
        som_parts == prompts.messages("POINT_SOM", {"current": J(3000)})[1]["content"]
        and "A to H" in som_parts[1]["text"]
    )
    ctl = prompts.messages("CONTROLS", {"controls": [("A", [J(1)] * 4), ("forward", [J(2)] * 4)]})[1]["content"]
    assert ctl[-1]["text"].endswith("Control names: A, forward.") and sum(p["type"] == "image_url" for p in ctl) == 8


def test_qwen_prompt_image_budgets(J):
    ctx = live_ctx(J) | dict(image_model="qwen", som=True)
    parts = prompts.messages("LIVE", ctx)[1]["content"]
    assert [part_image(p).shape[1] for p in parts if p["type"] == "image_url"] == [288] * 5 + [416] * 6 + [608]
    hud = prompts.messages("HUD_SCHEMA", ctx)[1]["content"]
    assert [part_image(p).shape[1] for p in hud if p["type"] == "image_url"] == [864]
    point = prompts.messages("POINT_SOM", ctx)[1]["content"]
    assert part_image(point[0]).shape[1] == 608


def test_valid_rejects_wrong_enum():
    assert set(schema.SCHEMA) == set(schema.MAX_TOKENS)
    assert schema.valid("VERIFY", {"achieved": "yes", "evidence": "x"})
    assert not schema.valid("VERIFY", {"achieved": "maybe", "evidence": "x"})
    clip = {"end_state": 1, "within": "same", "camera_only": False, "damage": "none", "caption": "c"}
    assert schema.valid("RETRO", {"A": clip, "B": clip, "preferred": "equal"})
    assert not schema.valid("RETRO", {"A": clip, "B": clip, "preferred": "C"})
    assert not schema.valid("RETRO", {"A": clip | {"within": "nearer"}, "B": clip, "preferred": "A"})
    live = {"situation": "s", "progress": "none", "contract": {"action": "keep"}, "narrative_delta": {}}
    live.update(targets=[], macro=None, damage="none", hud_changed=False)
    assert schema.valid("LIVE", live) and not schema.valid("LIVE", live | {"progress": "done"})
    assert not schema.valid("LIVE", live | {"contract": {"action": "new", "type": "walk"}})
    assert schema.valid("POINT_SOM", {"label": "x", "cell": "H5"}) and not schema.valid(
        "POINT_SOM", {"label": "x", "cell": "Z9"}
    )


def test_control_role_vocabulary():
    names = ["jump", "pause", "look"]
    grammar = schema.enum_schema("CONTROLS", ["jump"], names)
    reply = dict(
        controls=[dict(control="jump", effect="jumps")], confirm="jump", pause="pause", back=None, camera=["look"]
    )
    assert schema.valid("CONTROLS", reply, grammar)
    for key in ("confirm", "pause", "back", "camera"):
        assert not schema.valid("CONTROLS", reply | {key: ["invented"] if key == "camera" else "invented"}, grammar)
    assert not schema.valid("CONTROLS", reply | dict(controls=[dict(control="pause", effect="pauses")]), grammar)
    assert schema.valid("CONTROLS", reply | dict(confirm=None, pause=None, camera=[]), grammar)


def test_live_schema_rejects_incomplete_contract():
    live = dict(
        situation="on a path",
        progress="none",
        damage="none",
        contract=dict(action="keep"),
        targets=[],
        macro=None,
        hud_changed=False,
        narrative_delta={},
    )
    assert schema.valid("LIVE", live)
    assert not schema.valid("LIVE", live | {"contract": dict(action="new")})
    assert not schema.valid("LIVE", live | {"contract": dict(action="keep", text="enter the doorway")})
    new = dict(
        action="new",
        text="enter the doorway",
        type="navigate",
        timeout_s=60,
        success=dict(type="place_transition", completion_evidence="the character is inside the doorway"),
    )
    assert schema.valid("LIVE", live | {"contract": new})
    for key in ("action", "text", "type", "success", "timeout_s"):
        assert not schema.valid("LIVE", live | {"contract": {k: v for k, v in new.items() if k != key}})
    for key in ("damage", "targets", "macro", "hud_changed"):
        assert not schema.valid("LIVE", {k: v for k, v in live.items() if k != key})
    for text in ("short", "x" * 121):
        assert not schema.valid("LIVE", live | {"contract": new | {"text": text}})
    assert not schema.valid("LIVE", live | {"contract": new | {"success": {"type": "place_transition"}}})
    assert not schema.valid("HUD_CHANGE", {"changed": True, "value": 1})
    node = new | dict(
        success=dict(type="node_reached", completion_evidence="The remembered place is reached"), target_node=4
    )
    assert not schema.valid("LIVE", live | dict(contract=node))
    for value in (0, 4):
        assert schema.valid("LIVE", live | dict(contract=node | dict(success=node["success"] | dict(node=value))))
    for value in (None, -1, 1.5, True, "4"):
        assert not schema.valid("LIVE", live | dict(contract=node | dict(success=node["success"] | dict(node=value))))
    counter = new | dict(
        type="collect", success=dict(type="counter", completion_evidence="The counter increases", elem="score", k=1)
    )
    assert schema.valid("LIVE", live | dict(contract=counter))
    for key, values in (("elem", (None, "", 4)), ("k", (None, 0, -1, 1.5, True, "1"))):
        assert not schema.valid(
            "LIVE",
            live | dict(contract=counter | dict(success={k: v for k, v in counter["success"].items() if k != key})),
        )
        for value in values:
            assert not schema.valid(
                "LIVE", live | dict(contract=counter | dict(success=counter["success"] | {key: value}))
            )
    for kind in ("place_transition", "state_change", "menu_cleared", "teacher_verify"):
        assert schema.valid("LIVE", live | dict(contract=new | dict(success=new["success"] | dict(type=kind))))
    for value in (-1, 1.5, True):
        assert not schema.valid("LIVE", live | dict(contract=new | dict(target_node=value)))
    assert "success.node set to the remembered node id" in prompts.P["live"]
    assert "target_node does not replace success.node" in prompts.P["live"]
    assert "success.k is the positive integer increase" in prompts.P["live"]


@server
def test_live_query_parses(J, client):
    rep = client.chat(prompts.messages("LIVE", live_ctx(J)), "LIVE")
    assert rep.ok and rep.finish == "stop" and not rep.aborted, rep.text
    assert rep.obj["contract"]["action"] in ("keep", "new") and rep.prompt_tokens > 1500 and rep.completion_tokens > 20
    assert 0 < rep.seconds < 30


@server
def test_abort_from_thread(J, client):
    when = []

    def go():
        when.append(time.perf_counter())
        client.abort()

    threading.Timer(0.3, go).start()
    rep = client.chat(prompts.messages("STRATEGY", strategy_ctx(J)), "STRATEGY")
    assert rep.aborted and not rep.ok and time.perf_counter() - when[0] < 1.0
    rep = client.chat(
        prompts.messages("HUD_CHANGE", {"crop": J(3000), "name": "lives", "type": "counter"}), "HUD_CHANGE"
    )
    assert rep.ok and not rep.aborted


@server
def test_every_kind_once(J, client):
    crop = encode(decode(J(3000))[10:50, 20:70])
    ctx = {
        "HUD_SCHEMA": {"current": J(3000)},
        "STRATEGY_ROOT": {"brief": CFG["brief"], "current": J(3000), "hud": "lives (counter), stars (counter)"},
        "POINT": {"current": J(3000)},
        "POINT_SOM": {"current": J(3000)},
        "HUD_CHANGE": {"crop": crop, "name": "lives", "type": "counter"},
        "VERIFY": {
            "goal": "enter the castle",
            "evidence": "the character is inside",
            "before": J(2000),
            "after": J(4000),
        },
        "RETRO": {
            "goal": "enter the castle",
            "A": [J(2000 + 10 * i) for i in range(8)],
            "B": [J(4000 + 10 * i) for i in range(8)],
        },
        "CONTROLS": {"controls": [(n, [J(t + 2 * i) for i in range(4)]) for n, t in (("A", 100), ("C_LEFT", 200))]},
        "STRATEGY": strategy_ctx(J),
    }
    for kind, c in ctx.items():
        rep = client.chat(prompts.messages(kind, c), kind)
        assert rep.ok and rep.finish == "stop", (kind, rep.finish, rep.text[:200])
        assert rep.seconds < 40 and rep.completion_tokens < schema.MAX_TOKENS[kind]
    assert schema.valid("HUD_CHANGE", {"changed": False}) and schema.valid(
        "STRATEGY_ROOT", {"root_elems": [], "root_verify_text": None}
    )


@cuda
def test_embedder(tmp_path):
    from couch.teacher.embed import RECOVER_TEXT, Embedder, recover_embedding

    embedder = Embedder()
    v = embedder(
        [
            "enter the castle through the front door",
            "go inside the castle via the main door",
            "the stock market fell sharply today",
            "collect three coins",
        ]
    )
    assert v.shape == (4, 256) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-4)
    c = v @ v.T
    assert c[0, 1] > 0.7 and c[0, 2] < 0.5 and c[0, 3] < 0.5 and c[2, 3] < 0.5
    recover = recover_embedding(tmp_path, embedder)
    assert np.array_equal(recover, embedder([RECOVER_TEXT])[0])
    assert np.array_equal(recover_embedding(tmp_path), recover) and not (tmp_path / "recover_e_g.tmp").exists()
