import json

import numpy as np
import pytest

from couch.teacher import grounding, prompts
from couch.teacher.client import encode
from couch.tests.test_teacher_menu import ContinueLive, loop_and_job


def memory():
    loop, job, js = loop_and_job(accepted=True, absent=False)
    loop.hz, loop.menu_history = 10, []
    loop.tc["grounding"]["remember_dialogue"] = True
    job["grounding"][0]["reply"] = dict(obj=dict(text="Collect 3 keys to open this door."))
    return loop, job, js


def test_confirmed_panel_text_survives_dismissal_as_bounded_historical_memory():
    loop, job, js = memory()
    texts = [f"Collect {i} keys to open this door." for i in range(6)]
    for i, text in enumerate(texts + [texts[2]]):
        job["tag"]["t"] = 10 + i
        job["grounding"][0]["reply"]["obj"]["text"] = text
        with pytest.raises(ContinueLive):
            loop.live(js, job, 20)
    assert [r["text"] for r in loop.menu_history] == [texts[3], texts[4], texts[5], texts[2]]
    assert loop.menu_history[-1]["t_s"] == 1.6
    assert not loop.narrative.mock_calls and not loop.schemas.mock_calls


@pytest.mark.parametrize("fault", ["disabled", "unconfirmed", "wrong_source", "pre_reset"])
def test_unconfirmed_stale_or_unbound_text_never_enters_memory(fault):
    loop, job, js = memory()
    if fault == "disabled":
        loop.tc["grounding"]["remember_dialogue"] = False
        with pytest.raises(ContinueLive):
            loop.live(js, job, 20)
    else:
        if fault == "unconfirmed":
            job["grounding"][0]["accepted"] = False
        elif fault == "wrong_source":
            job["grounding"][0]["source_sha256"] = "0" * 64
        else:
            from couch.memory.replay import LEDGER_KIND

            row = np.asarray([(LEDGER_KIND.index("reset"), 11)], dtype=[("kind", "u1"), ("t", "i8")])
            loop.source.rows = lambda _: row
        loop.live(js, job, 20)
    assert not loop.menu_history


def test_current_only_motor_prompt_carries_dated_panel_text_without_reopening_menu(monkeypatch):
    monkeypatch.setattr(prompts, "labelled", lambda ctx, label, frames, budget: [prompts.text(label)])
    history = [dict(t_s=12.3, text="Collect 3 keys to open this door.")]
    ctx = dict(
        brief="Explore",
        controls="known",
        hud="none",
        done=[],
        active="none",
        current_only=True,
        motor=True,
        current=b"frame",
        dialogue_history=history,
    )
    parts = prompts.live(ctx)
    body = " ".join(p.get("text", "") for p in parts)
    assert json.dumps(history) in body
    assert "not evidence that a panel is currently open" in body
    assert body.index(json.dumps(history)) < body.index("current frame")


def test_full_panel_transcription_is_opt_in_and_keeps_existing_schema_budget():
    current = encode(np.zeros((24, 32, 3), np.uint8))
    old = grounding.menu_messages(current)[0]["content"][-1]["text"]
    new = grounding.menu_messages(current, full_text=True)[0]["content"][-1]["text"]
    assert "one short line" in old
    assert "240 characters" in new and "numerical requirements" in new
    assert "Do not complete unreadable words" in new
