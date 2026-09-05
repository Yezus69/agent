"""The cortex offline: jobs parse, images are drawn, labels cache, picks are scored."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agent.cortex import Cortex, MockLLM  # noqa: E402
from agent.llm import extract_tool_call  # noqa: E402

HEADS = ("stick", "A", "B", "Z", "C")


def _frames(n: int, seed: int = 0, hw=(90, 160)) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 255, (*hw, 3), dtype=np.uint8) for _ in range(n)]


def _cands(n: int = 4, seed: int = 1) -> list[dict]:
    ctx = ["a flat grass field", "a door at the top of some stairs", "water below a wall", "a wooden bridge"]
    return [{"node": 10 + i, "thumb": _frames(1, seed + i, (45, 80))[0], "hops": i, "visits": 2 * i,
             "danger": 0.1 * i, "context": ctx[i % len(ctx)]} for i in range(n)]


def _cortex(tmp_path, llm=None, **kw) -> Cortex:
    kw.setdefault("min_interval_s", 0.0)
    kw.setdefault("heads", HEADS)
    return Cortex(llm or MockLLM(), tmp_path, log=lambda *_: None, **kw)


# ----------------------------------------------------------------------------- label_event
def test_label_event_caches_and_draws_filmstrip(tmp_path):
    llm = MockLLM()
    cx = _cortex(tmp_path, llm)
    hud = np.zeros((12, 40, 3), np.uint8)
    lab = cx.label_event("hud/3", _frames(3), _frames(3, 5), hud, "hud component 3 changed")
    assert lab["kind"] == "progress" and lab["valence"] == 0.5 and lab["objective"] is False
    assert lab["name"] and lab["evidence"]
    assert llm.calls_by_job["label_event"] == 1 and llm.calls[0]["n_images"] == 2
    strip = tmp_path / "sheets" / "event_hud_3.png"
    assert strip.exists()
    from PIL import Image
    im = Image.open(strip)
    assert im.width > 3 * 160 * 3 and im.height > 2 * 90 * 3    # two rows of three x3 frames plus gutters
    # cache: same key -> no second model call, even under a long rate limit
    cx.min_interval_s = 1e9
    again = cx.label_event("hud/3", _frames(3), _frames(3), None, "x")
    assert again == lab and llm.calls_by_job["label_event"] == 1
    assert json.loads((tmp_path / "labels.json").read_text())["hud/3"]["kind"] == "progress"
    # a fresh cortex on the same directory inherits the label
    cx2 = _cortex(tmp_path, MockLLM())
    assert cx2.label_event("hud/3", [], [], None, "")["name"] == lab["name"]


def test_label_event_retries_once_then_gives_up(tmp_path):
    good = MockLLM()._default("label_event", "")
    llm = MockLLM({"label_event": ["I cannot tell what happened here.", good]})
    cx = _cortex(tmp_path, llm)
    lab = cx.label_event("cut/1", _frames(2), _frames(2), None, "cut")
    assert lab is not None and llm.calls_by_job["label_event"] == 2
    llm2 = MockLLM({"label_event": "no json at all"})
    cx2 = _cortex(tmp_path / "b", llm2)
    assert cx2.label_event("cut/2", _frames(2), _frames(2), None, "cut") is None
    assert llm2.calls_by_job["label_event"] == 2 and cx2.failures == 1


def test_label_validation_snaps_valence_and_withholds_unevidenced(tmp_path):
    cx = _cortex(tmp_path)
    lab = cx._validate_label({"name": "lives down", "kind": "Death", "valence": -0.8, "objective": "no", "evidence": "one heart fewer"})
    assert lab["kind"] == "death" and lab["valence"] == -1.0 and lab["objective"] is False
    lab = cx._validate_label({"name": "thing", "kind": "weird", "valence": 1, "evidence": ""})
    assert lab["kind"] == "neutral" and lab["valence"] == 0.0
    assert cx._validate_label({"name": ""}) is None


# ----------------------------------------------------------------------------- rank_frontiers
def test_rank_frontiers_valid_ids_and_contact_sheet(tmp_path):
    llm = MockLLM()
    cx = _cortex(tmp_path, llm)
    out = cx.rank_frontiers(_cands(), "find the way onward")
    assert out["picks"] == [11] and out["hypothesis"]          # the 'door' candidate
    sheet = Path(out["sheet"])
    assert sheet.exists() and sheet.parent == tmp_path / "sheets"
    from PIL import Image
    im = Image.open(sheet)
    assert im.width >= 4 * 80 * 3 and im.height >= 45 * 3
    assert "#11" in llm.calls[-1]["prompt"] and llm.calls[-1]["n_images"] == 1
    assert cx.active_picks() == [11] and cx.pick_bonus(11) == 1.0 and cx.pick_bonus(10) == 0.0


def test_rank_frontiers_drops_invalid_ids(tmp_path):
    reply = MockLLM._fenced("rank_frontiers", {"picks": [999, "#12", 12, 10, 11, 13], "hypothesis": "h"})
    cx = _cortex(tmp_path, MockLLM({"rank_frontiers": reply}))
    out = cx.rank_frontiers(_cands(), "")
    assert out["picks"] == [12, 10, 11]                          # invalid dropped, dedup, at most 3, order kept
    only_bad = MockLLM._fenced("rank_frontiers", {"picks": [999], "hypothesis": "h"})
    cx2 = _cortex(tmp_path / "b", MockLLM({"rank_frontiers": only_bad}))
    assert cx2.rank_frontiers(_cands(), "") is None


# ----------------------------------------------------------------------------- propose_experiment
def test_propose_experiment_parses_and_filters_heads(tmp_path):
    cx = _cortex(tmp_path)
    out = cx.propose_experiment(42, _frames(1, 3, (45, 80))[0], "dialog event nearby", "large object ahead")
    assert out["node"] == 42 and out["button_bias"] == {"C": 0.5} and out["steps"] == 40 and out["why"]
    reply = MockLLM._fenced("propose_experiment", {"node": 7, "button_bias": {"B": 1.7, "X": 0.5, "A": "0.2"}, "steps": 500, "why": "w"})
    cx2 = _cortex(tmp_path / "b", MockLLM({"propose_experiment": reply}))
    out = cx2.propose_experiment(42, _frames(1, 3, (45, 80))[0], "", "")
    assert out["node"] == 42 and out["button_bias"] == {"B": 1.0, "A": 0.2} and out["steps"] == 60
    none = MockLLM._fenced("propose_experiment", {"node": 7, "button_bias": {"X": 0.5}, "steps": 10, "why": "w"})
    cx3 = _cortex(tmp_path / "c", MockLLM({"propose_experiment": none}))
    assert cx3.propose_experiment(1, _frames(1, 3, (45, 80))[0], "", "") is None


# ----------------------------------------------------------------------------- notebook
def test_notebook_round_trips(tmp_path):
    cx = _cortex(tmp_path)
    assert set(cx.notebook_sections()) == {"Game", "Controls", "Map", "Objectives", "Lessons"}
    text = cx.notebook_update("deaths: 3 at node 5\nevents: hud x4")
    assert text is not None and "## Lessons" in text and "deaths: 3 at node 5" in text
    assert cx.notebook() == text and (tmp_path / "notebook.md").read_text(encoding="utf-8") == text
    assert Cortex(MockLLM(), tmp_path, log=None).notebook() == text
    # a partial reply keeps the other sections
    partial = MockLLM._fenced("notebook_update", {"Map": "two areas joined by a door"})
    cx2 = Cortex(MockLLM({"notebook_update": partial}), tmp_path, log=None, min_interval_s=0.0)
    text2 = cx2.notebook_update("map: 2 areas")
    secs = cx2.notebook_sections()
    assert secs["Map"].strip() == "two areas joined by a door" and "deaths: 3 at node 5" in secs["Lessons"]
    assert "Notebook so far" in cx2._notebook_context() and text2 != text


# ----------------------------------------------------------------------------- rate limit + queue
def test_rate_limit_returns_none_and_run_pending_drains(tmp_path):
    now = [1000.0]
    llm = MockLLM()
    cx = _cortex(tmp_path, llm, min_interval_s=20.0, clock=lambda: now[0])
    assert cx.rank_frontiers(_cands(), "") is not None
    assert cx.rank_frontiers(_cands(), "") is None and cx.rate_limited == 1
    assert llm.calls_by_job["rank_frontiers"] == 1 and 0 < cx.seconds_until_ready() <= 20
    now[0] += 21
    assert cx.rank_frontiers(_cands(), "") is not None
    # the queue: one model job per call at this interval; cached labels are free
    cx.label_event("k", _frames(1), _frames(1), None, "")      # rate limited: None, not cached
    now[0] += 21
    got: list = []
    pending = [("label_event", {"key": "k", "before": _frames(1), "after": _frames(1), "hud_crop": None, "context": ""}, got.append),
               ("label_event", {"key": "k", "before": [], "after": [], "hud_crop": None, "context": ""}, got.append),
               ("propose_experiment", (5, _frames(1, 0, (45, 80))[0], "", ""), got.append)]
    assert cx.run_pending(pending) == 2 and len(pending) == 1 and got[0] == got[1] and got[0]["kind"] == "progress"
    now[0] += 21
    assert cx.run_pending(pending) == 1 and not pending and got[2]["node"] == 5


def test_llm_errors_do_not_raise(tmp_path):
    class Down:
        def chat(self, *a, **k):
            raise ConnectionError("server down")
    cx = _cortex(tmp_path, Down())
    assert cx.rank_frontiers(_cands(), "") is None and cx.failures == 1
    assert (tmp_path / "transcript.jsonl").exists()


# ----------------------------------------------------------------------------- scoring
def test_scoring_halves_weight_and_recovers(tmp_path):
    cx = _cortex(tmp_path)
    for i in range(10):
        cx.rank_frontiers(_cands(1, seed=i), "")             # picks node 10 each time
        for _ in range(3):
            cx.report_pick(10, 0)
    assert cx.pick_bonus(10) == 0.0 and cx.pick_yield() == 0.0
    assert cx.update_weight(0.5) == 0.5
    assert cx.update_weight(0.5) == 0.5                        # same window is not judged twice
    for i in range(5):
        cx.rank_frontiers(_cands(1, seed=i), "")
        cx.report_pick(10, 0)
    assert cx.update_weight(0.5) == 0.25
    for _ in range(4):
        for i in range(5):
            cx.rank_frontiers(_cands(1, seed=i), "")
            cx.report_pick(10, 0)
        cx.update_weight(0.5)
    assert cx.weight == 0.125                                  # floor
    for i in range(10):
        cx.rank_frontiers(_cands(1, seed=i), "")
        cx.report_pick(10, 4)                                  # out-performing: 4 new nodes per visit
    assert cx.update_weight(0.5) == 0.1875 and cx.pick_bonus(10) == 0.1875
    # persistence: a fresh cortex on the same directory carries weight and picks
    cx2 = Cortex(MockLLM(), tmp_path, log=None)
    assert cx2.weight == 0.1875 and len(cx2.picks) == len(cx.picks)
    d = json.loads((tmp_path / "picks.json").read_text())
    assert d["weight"] == 0.1875 and d["picks"][-1]["new_nodes"] == 4


# ----------------------------------------------------------------------------- the parser
def test_extract_tool_call_prose_plus_fenced_json():
    text = ("The top row shows the character by a wall; in the bottom row the digit changed from 0 to 1.\n"
            "So this is progress.\n```json\n{\"tool\": \"label_event\", \"args\": {\"name\": \"coin up\", "
            "\"kind\": \"progress\", \"valence\": 0.5, \"objective\": false, \"evidence\": \"digit 0 -> 1\"}}\n```\n"
            "Let me know if you want more detail.")
    call = extract_tool_call(text)
    assert call["tool"] == "label_event" and call["args"]["valence"] == 0.5 and call["args"]["objective"] is False
