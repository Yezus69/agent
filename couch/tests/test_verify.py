import json
import time
from concurrent.futures import Future

import cv2
import numpy as np

from couch.agent.verify import LOWER, PROMPT32, STAR, Verifier


class Fake:
    def __init__(self, ins, answer):
        self.ins, self.answer, self.weekly, self.calls, self.closed = ins, answer, 40.0, [], False

    def ask(self, text, frames=(), schema=None, **k):
        self.calls.append({"text": text, "frames": frames, "schema": schema} | k)
        self.weekly += 0.0016
        f = Future()
        f.set_result(self.answer(text, schema))
        return f

    def meter(self):
        return self.weekly

    def close(self):
        self.closed = True


def jpg(v):
    return cv2.imencode(".jpg", np.full((240, 320, 3), v, np.uint8))[1].tobytes()


def arrival(text, schema):
    yes = "bridge" in text
    return {"observations": ["x"] * schema["properties"]["observations"]["minItems"], "destination": "bridge", "concrete": "open area" not in text, "already_true": "already" in text, "event_interval": [5, 6] if yes else [0, 0],
            "evidence_frames": [6], "continuity": "continuous", "lowered": "yes" if "sinks" in text else "no", "verdict": "success" if yes else "failure", "reason": "r"}


def wait(v, k, timeout=5.0):
    out, t0 = [], time.time()
    while len(out) < k and time.time() - t0 < timeout:
        out += v.results()
        time.sleep(0.01)
    return out


def make(tmp_path, answer, **kw):
    made = []
    v = Verifier(tmp_path, 2, client=lambda ins: made.append(Fake(ins, answer)) or made[-1], **kw)
    return v, {f.ins: f for f in made}


def test_arrival_clip_text_verdict_log_and_sheet(tmp_path):
    v, c = make(tmp_path, arrival)
    judge = c[PROMPT32]
    for t in range(41):
        v.feed(t, [jpg(t), jpg(255 - t)])
    cid = v.claim(0, 40, "arrival", "the wooden bridge", "standing on the plank")
    v.claim(1, 40, "program", "the open area by the lake", "")
    for t in range(41, 70):
        v.feed(t, [jpg(t), jpg(255 - t)])
    assert v.results() == [] and not judge.calls
    v.feed(70, [jpg(70), jpg(185)])
    r = sorted(wait(v, 2))
    assert [x[0] for x in r] == [cid, cid + 1] and [x[3] for x in r] == ["achieved", "abstain"]
    call = next(x for x in judge.calls if "wooden bridge" in x["text"])
    assert len(call["frames"]) == 13 and call["scale"] == 2 and call["effort"] == "low" and list(call["schema"]["properties"])[0] == "observations"
    assert call["text"].startswith('Task: get to or do this: "the wooden bridge". The player\'s own stated expectation for this attempt was: "standing on the plank". There are 13 images. Image 1 is BEFORE')
    times = json.loads(call["text"].split("reference: ")[1].split("]")[0] + "]")
    assert times[0] == -3.0 and times[1] == 0.0 and times[-1] == 3.0 and len(times) == 13
    assert abs(float(call["frames"][0].mean()) - 10) < 3 and abs(float(call["frames"][1].mean()) - 40) < 3
    info = r[0][4]
    assert info["fid"] is None and info["interval"] == [r[0][4]["interval"][0], r[0][4]["interval"][1]] and info["interval"][1] > 40
    assert (tmp_path / "claims" / f"{cid:06d}.jpg").exists() and cv2.imread(info["sheet"]).shape == (3 * 240 + 24, 5 * 320, 3)
    rows = [json.loads(x) for x in open(tmp_path / "verify.jsonl")]
    assert {x["cid"] for x in rows} == {cid, cid + 1} and all(x["answer"]["observations"] for x in rows)
    k = v.cost(refresh=True)
    assert k["calls"] == 2 and k["achieved"] == 1 and k["abstain"] == 1 and k["meter0"] == 40.0 and abs(k["used"] - 0.0032) < 1e-9
    v.close()
    assert all(f.closed for f in c.values())


def test_pound_needs_a_window_firing_and_a_lowered_object(tmp_path):
    v, c = make(tmp_path, arrival)
    for t in range(41):
        v.feed(t, [jpg(t), jpg(t)])
    a = v.claim(0, 40, "pound", "ground-pound the post", "the post sinks")
    b = v.claim(1, 40, "pound", "ground-pound the post", "the post sinks", fid=7)
    d = v.claim(0, 40, "pound", "ground-pound the post", "it gets lower", fid=8)
    for t in range(41, 71):
        v.feed(t, [jpg(t), jpg(t)])
    r = {x[0]: x for x in wait(v, 3)}
    assert r[a][3] == "abstain" and r[a][4]["evidence"] == "no firing inside a window"
    assert r[b][3] == "achieved" and r[b][4]["fid"] == 7 and r[b][4]["lowered"] == "yes"
    assert r[d][3] == "failed" and r[d][4]["lowered"] == "no"
    calls = c[PROMPT32].calls
    assert len(calls) == 2 and all(LOWER in x["text"] and "lowered" in x["schema"]["required"] for x in calls)
    v.close()


def test_star_needs_a_fade_without_a_death_and_the_collection(tmp_path):
    def star(text, schema):
        died = "fell" in text
        return {"observations": ["x"] * 13, "item": "star", "collected": "no" if died else "yes", "died": "yes" if died else "no", "counter": "0 -> 1", "evidence_frames": [8],
                "continuity": "continuous", "verdict": "failure" if died else "success", "reason": "r"}

    v, c = make(tmp_path, star)
    for t in range(200):
        dark = 120 <= t <= 130
        v.feed(t, [jpg(0 if dark else 120), jpg(120)])
        if t == 125:
            a = v.claim(0, 125, "star", "the star above the gate", "")
            b = v.claim(1, 125, "star", "the star above the gate", "")
            d = v.claim(0, 125, "star", "the star, then fell", "")
    r = {x[0]: x for x in wait(v, 3)}
    assert r[a][3] == "achieved" and r[a][4]["fade"] is True
    assert r[b][3] == "abstain" and r[b][4]["fade"] is False
    assert r[d][3] == "failed" and r[d][4]["died"] == "yes"
    calls = c[STAR].calls
    assert len(calls) == 3 and not c[PROMPT32].calls and calls[0]["text"].startswith('Claim: the player collected this: "the star above the gate".')
    times = json.loads(calls[0]["text"].split("reference: ")[1].split("]")[0] + "]")
    assert times[0] == -3.0 and times[1] == 0.0 and times[-1] == 12.0 and "near time 6.0 s" in calls[0]["text"]
    v.close()


def test_hourly_cap_and_missing_before_frame_abstain_without_a_call(tmp_path):
    v, c = make(tmp_path, arrival, cap_per_hour=1)
    v.feed(0, [jpg(0), jpg(0)])
    first = v.claim(0, 0, "arrival", "the wooden bridge", "")
    for t in range(1, 41):
        v.feed(t, [jpg(t), jpg(t)])
    a = v.claim(0, 40, "arrival", "the wooden bridge", "")
    b = v.claim(1, 40, "arrival", "the wooden bridge", "")
    for t in range(41, 71):
        v.feed(t, [jpg(t), jpg(t)])
    r = {x[0]: x for x in wait(v, 3)}
    assert r[first][3] == "abstain" and r[first][4]["evidence"] == "no before frame"
    assert r[a][3] == "achieved" and r[b][3] == "abstain" and r[b][4]["evidence"] == "hourly cap"
    k = v.cost()
    assert k["calls"] == 1 and k["capped"] == 1 and len(c[PROMPT32].calls) == 1
    v.close()
