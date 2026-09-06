"""The notebook influences decisions and must never see the owner's measurements."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.life import Life, LifeConfig  # noqa: E402
from agent.replay import FLAG_CUT  # noqa: E402


def test_cortex_notebook_never_reads_owner_status():
    life = Life.__new__(Life)
    life._stop = False
    life.step = 10
    life.cfg = LifeConfig(cortex_notebook_every_s=0)
    life.pending_labels = []
    life._last_frontier_rank = life._last_notebook = 0
    life.atlas = SimpleNamespace(n=0, summary=lambda: {"nodes": 0})
    life.arbiter = SimpleNamespace(summary=lambda: {"babble": 10})
    life.experiments = None
    life.stats = {"cuts": 1}
    life.labels = {}
    received = []

    def forbidden(*args, **kwargs):
        raise AssertionError("owner-only information reached the agent")

    def notebook(summary):
        received.append(json.loads(summary))
        life._stop = True

    life.scoreboard = SimpleNamespace(summary=forbidden)
    life.status = forbidden
    life.log = forbidden
    life.cortex = SimpleNamespace(notebook_update=notebook)
    life._cortex_loop()
    assert received == [{"step": 10, "atlas": {"nodes": 0}, "behavior": {"babble": 10},
                         "events_from_pixels": {"cuts": 1}, "event_labels": {}, "controller_trials": {}}]


def test_returning_through_a_door_to_a_familiar_room_is_not_death():
    life = Life.__new__(Life)
    life.cfg = LifeConfig()
    life.step = 100
    life.stats = {"cuts": 0, "deaths": 0}
    life.recent_frames = [[]]
    life.cut_watch, life.cut_from, life.cut_black = [0], [-1], [False]
    life.last_reset_step = [-1000]
    life.atlas = SimpleNamespace(n=3, visits=[100, 100, 100], near_start=lambda node: False)
    life.labels = {}
    events = []
    life._record_event = lambda *args, **kwargs: events.append(args)
    life._handle_events(0, FLAG_CUT, {}, 2, 1, None)
    life._handle_events(0, FLAG_CUT, {}, 2, 0, None)
    assert life.stats["deaths"] == 0
    assert life.cut_watch == [0]
    assert events[0][1] == "cut:1>2"
    assert events[1][1] == "cut:0>2"
