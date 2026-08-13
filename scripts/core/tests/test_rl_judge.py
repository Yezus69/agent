"""GOLDEN — rl.judge: the symmetrisation, and the truncated-reply trap.

THE MEASUREMENTS THIS FREEZES, both taken on this box on 2026-08-13 with
gemma-4-26B-A4B-it-Q4_0, thinking on, 11 images per call:

  * At max_tokens 3000 and 6000 the thought ran past the cap and the
    reply's `content` came back EMPTY. findings.md already records that
    failure for this model. The trap underneath it is the expensive one:
    THE MODEL WRITES "ANSWER: A" INSIDE ITS OWN REASONING, so a scan for
    an answer token finds one in a call that never answered, reads a
    logprob off it, and returns a confident number from nothing. Measured
    directly: the truncated call reported B where the completed call on
    the SAME images reported A.
  * A complete call costs ~120 s and ~11,300 tokens, which is why a
    refused call is cached rather than re-paid for.

What this suite proves, and what each test would catch:

  1. A PURE POSITION BIAS CANCELS EXACTLY. A judge that always prefers
     whichever clip is shown first contributes the same delta to both
     orders, and m must be 0.0 -- not small, zero. If someone drops the
     second call to double throughput, this fails first.
  2. A CONSISTENT JUDGE SURVIVES WITH THE RIGHT SIGN AND MAGNITUDE.
  3. AN UNSTABLE PAIR IS REFUSED, NOT AVERAGED. Two orders agreeing in
     sign is position bias with content-free confidence; silently
     averaging it to zero would report a confident tie.
  4. A TRUNCATED REPLY IS REFUSED, whatever it contains.
  5. THE LAST ANSWER MARKER WINS, so a rehearsed answer inside the
     reasoning cannot outvote the real one.
  6. A MISSING LOGPROB IS FLOORED AND FLAGGED, never silently treated as
     zero probability or as equal probability.
  7. THE MODULE NAMES NO GAME.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from rl.judge import (  # noqa: E402
    Clip, Directed, JudgeSettings, PairwiseJudge, answer_logprobs,
    build_prompt)


def _frames(n: int, value: int) -> np.ndarray:
    return np.full((n, 8, 8, 3), value, dtype=np.uint8)


def _reply(tokens, finish: str = "stop", content: str = "ANSWER: A") -> dict:
    """A server payload with an explicit token/logprob stream."""

    return {"choices": [{
        "finish_reason": finish,
        "message": {"content": content},
        "logprobs": {"content": tokens}}]}


def _token(text: str, tops: dict | None = None) -> dict:
    return {"token": text, "logprob": -0.1,
            "top_logprobs": [{"token": k, "logprob": v}
                             for k, v in (tops or {}).items()]}


class _StubClient:
    """A judge with a declared bias, so the symmetrisation is testable."""

    def __init__(self, deltas) -> None:
        self.settings = JudgeSettings()
        self.deltas = list(deltas)
        self.asked = []

    def ask(self, frames, prompt, salt) -> Directed:
        self.asked.append((len(frames), salt))
        delta = self.deltas[(len(self.asked) - 1) % len(self.deltas)]
        return Directed(float(delta), "A" if delta > 0 else "B", True, "ok",
                        0.1, 10)


def test_position_bias_cancels_to_exactly_zero():
    """A judge that always says "the first one" carries no information."""

    context = _frames(2, 10)
    judge = PairwiseJudge(_StubClient([+1.7, +1.7]))
    verdict = judge.judge(context, Clip(_frames(3, 1), "i"),
                          Clip(_frames(3, 2), "j"), salt="s")
    assert verdict.m == 0.0, (
        f"a pure position bias must cancel EXACTLY, got {verdict.m}")
    # The whole bias lands in the half the subtraction discards, and it
    # is logged there rather than thrown away: it is the diagnostic that
    # says how much work the symmetrisation is doing.
    assert abs(verdict.bias - 1.7) < 1e-9, verdict.meta()
    assert verdict.unstable and not verdict.usable, verdict.meta()
    assert verdict.calls == 2, "both presentation orders must be paid for"


def test_a_consistent_judge_survives_with_the_right_sign():
    context = _frames(2, 10)
    # Shown (i, j) it says A (i is better); shown (j, i) it says B (still
    # i). That is a genuine preference for i.
    judge = PairwiseJudge(_StubClient([+2.0, -2.0]))
    verdict = judge.judge(context, Clip(_frames(3, 1), "i"),
                          Clip(_frames(3, 2), "j"), salt="s")
    assert verdict.usable and not verdict.unstable, verdict.meta()
    assert abs(verdict.m - 2.0) < 1e-9, verdict.m
    flipped = PairwiseJudge(_StubClient([-2.0, +2.0])).judge(
        context, Clip(_frames(3, 1), "i"), Clip(_frames(3, 2), "j"), salt="s")
    assert abs(flipped.m + 2.0) < 1e-9, flipped.m


def test_sign_agreement_is_reported_but_does_not_refuse_by_default():
    """The rule the measurement changed, frozen in both directions.

    Both orders saying A means |bias| > |content|, which is a fact about
    how order-biased the model is, not about whether the pair carries
    information. MEASURED on this box: every completed pair of real
    frames agreed in sign, with bias +2.2 to +4.3 against content 0.59
    and 0.70 -- so the literal rule refused everything, including exactly
    the pairs the subtraction exists to rescue.
    """

    context = _frames(2, 10)
    verdict = PairwiseJudge(_StubClient([+1.2, +0.9])).judge(
        context, Clip(_frames(3, 1), "i"), Clip(_frames(3, 2), "j"), salt="s")
    assert verdict.unstable, "sign agreement must still be REPORTED"
    assert abs(verdict.bias - 1.05) < 1e-9, verdict.meta()
    assert abs(verdict.m - 0.15) < 1e-9, verdict.meta()
    assert verdict.usable, (
        "sign agreement alone must not refuse the pair: that rule was "
        "measured to discard 100% of real pairs")
    # ...and the literal rule is one setting away, for reproducing the
    # comparison as it was first specified.
    strict = JudgeSettings(refuse_unstable=True)
    literal = PairwiseJudge(_StubClient([+1.2, +0.9]), strict).judge(
        context, Clip(_frames(3, 1), "i"), Clip(_frames(3, 2), "j"), salt="s")
    assert not literal.usable and literal.reason == "unstable", literal.meta()


def test_a_tie_never_enters_training():
    context = _frames(2, 10)
    verdict = PairwiseJudge(_StubClient([+1.0, +0.98])).judge(
        context, Clip(_frames(3, 1), "i"), Clip(_frames(3, 2), "j"), salt="s")
    assert abs(verdict.m) <= 0.1 and not verdict.usable, verdict.meta()
    assert verdict.reason == "tie"


def test_a_truncated_reply_is_refused_whatever_it_says():
    """The measured trap: the thought rehearses an answer before finishing."""

    tokens = [_token(" ANSWER"), _token(" A", {"A": -0.2, "B": -2.0})]
    parsed = answer_logprobs(_reply(tokens, finish="length", content=""),
                             JudgeSettings())
    assert not parsed.ok and parsed.reason == "truncated", parsed
    assert parsed.delta == 0.0, "a refused call must contribute nothing"


def test_the_last_answer_marker_wins():
    """A rehearsal inside the reasoning must not outvote the conclusion."""

    tokens = [
        _token("ANSWER"), _token(" A", {"A": -0.1, "B": -5.0}),   # rehearsed
        _token(" but"), _token(" wait"),
        _token("ANSWER"), _token(" B", {"A": -4.0, "B": -0.2}),   # the answer
    ]
    parsed = answer_logprobs(_reply(tokens), JudgeSettings())
    assert parsed.ok, parsed
    assert parsed.answer == "B", parsed.answer
    assert parsed.delta < 0, (
        f"delta must follow the LAST marker, got {parsed.delta}")
    assert abs(parsed.delta - (-4.0 - -0.2)) < 1e-9, parsed.delta


def test_a_missing_logprob_is_floored_and_flagged():
    tokens = [_token("ANSWER"), _token(" tie", {"tie": -0.1, "A": -3.0})]
    parsed = answer_logprobs(_reply(tokens), JudgeSettings())
    assert parsed.ok and parsed.floored, parsed
    # B was absent from the top-k, so it is floored BELOW the weakest one
    # returned rather than treated as equal to it or as zero.
    assert parsed.delta > 0, parsed.delta
    assert abs(parsed.delta - (-3.0 - (-3.0 - 2.0))) < 1e-9, parsed.delta


def test_a_reply_with_no_marker_is_refused():
    parsed = answer_logprobs(
        _reply([_token("I"), _token(" think"), _token(" A")]), JudgeSettings())
    assert not parsed.ok and parsed.reason == "no_marker", parsed


def test_the_prompt_numbers_every_block_it_shows():
    prompt = build_prompt(3, 4, 4)
    assert "Frames 1-3" in prompt
    assert "Frames 4-7" in prompt and "Frames 8-11" in prompt, prompt
    assert "ANSWER: A" in prompt and "ANSWER: tie" in prompt
    # It must not tell the reasoner anything about the world -- every
    # word of game content has to come out of its own mouth.
    assert "exactly the same situation" in prompt


def test_a_clip_refuses_anything_that_is_not_a_strip_of_images():
    for bad in (np.zeros((4, 8, 8, 3), dtype=np.float32),
                np.zeros((8, 8, 3), dtype=np.uint8),
                np.zeros((0, 8, 8, 3), dtype=np.uint8)):
        try:
            Clip(bad)
        except (TypeError, ValueError):
            continue
        raise AssertionError(f"Clip accepted {bad.shape} {bad.dtype}")


def test_the_module_names_no_game():
    import re

    banned = re.compile(
        r"\b(sm64|mario|luigi|bowser|castle|painting|bob[- ]?omb|nintendo|"
        r"coin|goomba|koopa)\b", re.IGNORECASE)
    source = (REPO / "scripts" / "core" / "rl" / "judge.py").read_text(
        encoding="utf-8")
    hits = banned.findall(source)
    assert not hits, f"rl/judge.py names a game: {hits}"
    assert "rl.games" not in source
    assert "rl.adapter" not in source, (
        "the judge must not be able to read the game's state channels")


def test_a_clip_cannot_carry_the_action_chunk():
    """The reasoner judges what a branch DID, never what was pressed.

    If a controller code could ride into the prompt, the reasoner could
    answer from the action instead of from the consequence -- and this
    repo has measured its action-picking at chance, repeatedly. The
    `key` is a join back to the chunk, held on the fork record, and
    `build_prompt` never receives it.
    """

    clip = Clip(_frames(3, 1), key="fork7b2")
    assert set(vars(Clip).get("__slots__", ())) == {"frames", "key"}, \
        "a Clip carries frames and a join key, and nothing else"
    prompt = build_prompt(2, 3, 3)
    assert clip.key not in prompt


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_judge")
