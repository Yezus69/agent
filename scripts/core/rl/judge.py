"""THE JUDGE: a frozen reasoner rating CONSEQUENCES, not frames.

Read this before touching anything below it. It carries the grounding
argument the whole mechanism rests on and the two measurements that
shape every default in the file.

THE GROUNDING ARGUMENT. Take two copies of a game whose stick-left and
stick-right controller codes are swapped. The pixels are identical, the
prompt is identical, the reasoner's hidden states and embeddings are
identical -- and the correct controller action is different. Therefore NO
static quantity computed from the current frame -- no embedding, no
heatmap, no goal image, no dense per-frame score -- can ever determine a
raw controller action. Action grounding requires ACTION-CONDITIONED
INTERACTION DATA. Some local experimentation is information-theoretically
irreducible.

This module is the half of the answer that does not need the emulator.
`rl.fork` runs the small controlled experiments -- identical start state,
K different action chunks, K continuations. Here the reasoner is shown
two of those continuations and asked which resulting SITUATION is better.
It never sees a joystick code. It judges what they did.

WHY THIS EVADES THE WALLS THIS PROGRAM ALREADY HIT. findings.md kills
per-frame VLM scoring twice over: scores are POSE-DOMINATED (two frames
from one spot, camera swung round, 0.26 and 0.00) and regressing score on
position gives R^2 0.014-0.067. Both failures are about comparing frames
from DIFFERENT states. Here the two continuations are siblings of ONE
savestate: they share the pre-branch history, they share the camera state
at the fork, and any offset the reasoner assigns to a place rather than to
a consequence is common to both and CANCELS in the difference. The
quantity extracted is a difference by construction.

  m_ij = 1/2 * [ (log p(A) - log p(B)) shown (v_i, v_j)
               - (log p(A) - log p(B)) shown (v_j, v_i) ]

The symmetrisation is not politeness, and on this model it is not a
refinement either -- it is most of the extraction. A reasoner with a fixed
preference for whichever continuation is presented first contributes the
SAME delta to both orders, and the subtraction sends it to exactly zero;
that is proved as a golden test rather than asserted. Writing
delta_ab = b + s and delta_ba = b - s, `m` is s and `bias` is b, and both
are logged.

MEASURED, AND IT CHANGED A RULE. On this box on 2026-08-13, over eight
pairs of real frames, EVERY completed pair had b between +2.2 and +4.3
against |s| of 0.59 and 0.70: the model's preference for the
first-presented clip is several times larger than its preference between
the clips. Two consequences, both load-bearing. One unsymmetrised call
would be mostly presentation order, so the second call is not optional at
any budget. And the rule this module was first written with -- "the two
orders agree in sign, therefore the pair is uncertain, therefore discard
it" -- REFUSED 100% OF PAIRS, because sign agreement happens whenever
|b| > |s|, which is a fact about how biased the model is and not about
whether the pair carries information. It is exactly the regime the
subtraction exists to rescue. That rule is now off by default, reported
rather than enforced, and `JudgeSettings.refuse_unstable` restores it.

Whether the subtraction really removes THIS model's bias -- rather than
merely the additive part of it -- is an empirical question this module
does not settle. `rl.calibrate` settles it, by measuring m against
known answers on exactly these calls, and the kill condition is written
against that measurement.

THE TWO MEASUREMENTS THAT SET THE DEFAULTS (2026-08-13, this box,
gemma-4-26B-A4B-it-Q4_0 on one 4090, 11 images per call):

  * A COMPLETE thinking-mode call costs ~120 s and ~11,300 generated
    tokens. Thinking stays ON -- that is the owner's directive and
    accuracy is the point -- so the budget is real and every design
    decision downstream is sized from it rather than from hope.
  * AT max_tokens=3000 AND 6000 THE THOUGHT RUNS PAST THE CAP AND
    `content` COMES BACK EMPTY. findings.md already records that failure
    for this model. The trap it hides is worse than a wasted call: the
    model writes "ANSWER: A" INSIDE its own reasoning, so a naive scan
    for an answer token finds one, reads a logprob off it, and returns a
    confident number from a call that never actually answered. Measured
    here: a truncated call reported answer=B while a completed call on
    the same images reported A. So this module REFUSES any reply whose
    finish_reason is "length", and takes the LAST answer marker rather
    than the first.

GAME-AGNOSTIC. Nothing here names a game, an objective, or a control.
The templates say "one video game" and "the game's true objective", and
the reasoner supplies every word of content from its own priors.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from uuid import uuid4

import numpy as np

# ---------------------------------------------------------------------
# The templates. The whole of the human contribution to what the
# reasoner is told. They name no game and assert nothing about where
# anything is (findings.md: never assert the player's location).
# ---------------------------------------------------------------------

JUDGE_TEMPLATE = (
    "These images are frames from one video game, in the order shown.\n"
    "Frames 1-{c}: the SITUATION BEFORE a decision.\n"
    "Frames {a0}-{a1}: CONTINUATION A -- what happened over the next few "
    "seconds down one branch.\n"
    "Frames {b0}-{b1}: CONTINUATION B -- what happened over the same few "
    "seconds down a different branch.\n"
    "Both continuations begin from exactly the same situation; they differ "
    "only in what was done.\n"
    "Assuming a competent player continues afterward, which resulting "
    "situation gives a higher probability of completing the game's true "
    "objective?\n"
    "Reason about what each branch achieved or lost, then finish with "
    "exactly one final line and nothing after it:\n"
    "ANSWER: A\nor\nANSWER: B\nor\nANSWER: tie"
)

#: Marker the answer follows. The model writes this string inside its own
#: reasoning too, which is why the LAST occurrence is the one that counts.
ANSWER_MARKER = "ANSWER"

_ANSWER_TOKENS = ("A", "B")
_TIE_TOKENS = ("tie", "TIE", "Tie")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


DEFAULT_CACHE = _repo_root() / "runs" / "judge_cache"


# ---------------------------------------------------------------------
# What is judged
# ---------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Clip:
    """One continuation, as the reasoner sees it: an ordered strip of frames.

    `frames` is [T, H, W, 3] uint8. `key` names the branch it came from so
    a judgement can be joined back to the action chunk that produced it --
    the chunk itself is DELIBERATELY not carried here. The reasoner is
    never shown a controller code; it judges what a branch did.
    """

    frames: np.ndarray
    key: str = ""

    def __post_init__(self) -> None:
        frames = self.frames
        if not isinstance(frames, np.ndarray) or frames.dtype != np.uint8:
            raise TypeError("a clip's frames must be a uint8 array")
        if frames.ndim != 4 or frames.shape[-1] != 3:
            raise ValueError(f"clip frames must be [T,H,W,3], got {frames.shape}")
        if frames.shape[0] < 1:
            raise ValueError("a clip needs at least one frame")

    def __len__(self) -> int:
        return int(self.frames.shape[0])


@dataclass(frozen=True, slots=True)
class Directed:
    """One directed call: the reasoner shown (first, second) in that order."""

    delta: float                 # log p(A) - log p(B) at the answer token
    answer: str                  # the token it actually emitted
    ok: bool                     # did it answer at all
    reason: str                  # why not, when it did not
    seconds: float
    tokens: int
    floored: bool = False        # was a logprob absent from top_logprobs
    text: str = ""


@dataclass(frozen=True, slots=True)
class Judgement:
    """The symmetrised extraction for one pair, and its provenance."""

    m: float                     # the tensor: 1/2 (delta_ab - delta_ba)
    delta_ab: float
    delta_ba: float
    usable: bool
    reason: str
    unstable: bool
    seconds: float
    calls: int
    answers: tuple = ()
    floored: int = 0
    #: 1/2 (delta_ab + delta_ba): the HALF THE SYMMETRISATION THREW AWAY.
    #: Under delta_ab = b + s and delta_ba = b - s this is exactly the
    #: presentation-order bias b, and m is exactly the content s. Logged
    #: per pair because it is the diagnostic that says how much work the
    #: symmetrisation is doing -- see `PairwiseJudge.judge`.
    bias: float = 0.0

    def meta(self) -> dict:
        return {"m": round(float(self.m), 4),
                "delta_ab": round(float(self.delta_ab), 4),
                "delta_ba": round(float(self.delta_ba), 4),
                "bias": round(float(self.bias), 4),
                "usable": bool(self.usable), "reason": self.reason,
                "unstable": bool(self.unstable),
                "seconds": round(float(self.seconds), 2),
                "calls": int(self.calls), "answers": list(self.answers),
                "floored": int(self.floored)}


@dataclass
class JudgeSettings:
    """Every knob, with the measurement behind it.

    `max_tokens` 12000: a complete thinking call used 11,287 tokens and
    took 119.5 s on this box. At 6000 the thought was cut off and the
    reply was empty. Below ~9000 this model does not reliably finish, and
    an unfinished call is REFUSED rather than mined for a number.
    """

    thinking: bool = True            # owner directive: always on, every call
    max_tokens: int = 12_000
    top_logprobs: int = 20
    temperature: float = 1.0         # greedy degenerates on this model
    top_p: float = 0.95
    top_k: int = 64
    timeout_s: float = 900.0
    #: Missing from top_logprobs -> this far below the weakest one returned.
    logprob_floor_margin: float = 2.0
    #: Two orders agreeing in sign, both this confident, is REPORTED as
    #: position bias. See `refuse_unstable` for why it is not, by
    #: default, also a refusal.
    stability_floor: float = 0.35
    #: |m| below this is a genuine tie rather than a preference.
    tie_floor: float = 0.10
    #: THE LITERAL "SIGN-UNSTABLE UNDER THE SWAP => DISCARD" RULE, and it
    #: is OFF because it was measured to discard everything.
    #:
    #: Write delta_ab = b + s and delta_ba = b - s, with b the model's
    #: preference for whichever clip is shown FIRST and s the actual
    #: content. Then m = s exactly and the two orders agree in sign
    #: whenever |b| > |s| -- which is a statement about how biased the
    #: model is, NOT about whether the pair carries information. Measured
    #: on this box, 2026-08-13, 8 pairs of real frames: every completed
    #: pair had both deltas positive, with b of +2.2 to +4.3 against |s|
    #: of 0.59 and 0.70. The literal rule refused 100% of them, i.e. it
    #: refuses exactly the regime the symmetrisation exists to rescue.
    #:
    #: Whether the subtraction really removes this model's bias is an
    #: EMPIRICAL question and it is not settled here: it is settled by
    #: `rl.calibrate`, which measures m against known answers on the same
    #: calls, and by the kill condition written against that measurement.
    #: Setting this True reproduces the rule as originally specified.
    refuse_unstable: bool = False


# ---------------------------------------------------------------------
# The client
# ---------------------------------------------------------------------

def _png_data_uri(frame: np.ndarray) -> str:
    from PIL import Image

    pil = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB")
    if min(pil.size) < 224:
        scale = 224 / min(pil.size)
        pil = pil.resize((round(pil.width * scale), round(pil.height * scale)),
                         Image.LANCZOS)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def answer_logprobs(payload: dict, settings: JudgeSettings) -> Directed:
    """Parse one server reply into a signed preference, or refuse it.

    THE ORDER OF THE CHECKS IS THE POINT.

    1. A reply that stopped because it ran out of budget is REFUSED. Its
       `content` is empty and everything the model wrote lives in the
       reasoning channel, where it habitually rehearses "ANSWER: A" on the
       way to concluding B. Measured on this box: the truncated call and
       the completed call on the SAME images disagreed.
    2. The LAST answer marker wins, for the same reason.
    3. The number returned is a DIFFERENCE of two logprobs at one token
       position, so the reply's overall confidence divides out.
    """

    choice = (payload.get("choices") or [{}])[0]
    finish = str(choice.get("finish_reason") or "")
    message = choice.get("message") or {}
    text = str(message.get("content") or "")
    rows = ((choice.get("logprobs") or {}).get("content") or [])
    tokens = len(rows)
    if finish == "length":
        return Directed(0.0, "", False, "truncated", 0.0, tokens)

    marker = -1
    for index, row in enumerate(rows):
        if ANSWER_MARKER in str(row.get("token") or "").upper():
            marker = index
    if marker < 0:
        return Directed(0.0, "", False, "no_marker", 0.0, tokens, text=text)

    for row in rows[marker + 1:]:
        token = str(row.get("token") or "")
        stripped = token.strip()
        if stripped not in _ANSWER_TOKENS and stripped not in _TIE_TOKENS:
            continue
        tops = {str(x.get("token") or "").strip(): float(x.get("logprob"))
                for x in (row.get("top_logprobs") or [])}
        if not tops:
            return Directed(0.0, stripped, False, "no_top_logprobs", 0.0,
                            tokens, text=text)
        weakest = min(tops.values())
        floor = weakest - float(settings.logprob_floor_margin)
        floored = ("A" not in tops) or ("B" not in tops)
        log_a = tops.get("A", floor)
        log_b = tops.get("B", floor)
        return Directed(float(log_a - log_b), stripped, True, "ok", 0.0,
                        tokens, floored=floored, text=text)
    return Directed(0.0, "", False, "no_answer_token", 0.0, tokens, text=text)


class JudgeClient:
    """llama-server chat completions with logprobs, cached on disk.

    A separate client from `rl.bridge.VoteClient` on purpose: that one
    returns text and throws the logprobs away, and the logprobs ARE the
    extraction here. Nothing else in the repo changes.
    """

    def __init__(self, base_url: str = "http://127.0.0.1:8090",
                 settings: JudgeSettings | None = None,
                 cache_dir: Path | None = None,
                 model_tag: str = "gemma-4-26b-a4b-gguf") -> None:
        self.base_url = base_url.rstrip("/")
        self.settings = settings or JudgeSettings()
        self.model_tag = model_tag
        self.cache_dir = Path(cache_dir or DEFAULT_CACHE)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.calls = 0
        self.cache_hits = 0
        self.seconds = 0.0
        self.failures = 0
        self.truncated = 0

    # -- caching ------------------------------------------------------
    def _key(self, frames, prompt: str, salt: str) -> Path:
        digest = hashlib.sha256()
        digest.update(self.model_tag.encode())
        digest.update(b"think" if self.settings.thinking else b"nothink")
        digest.update(str(self.settings.max_tokens).encode())
        digest.update(prompt.encode())
        digest.update(salt.encode())
        for frame in frames:
            digest.update(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        return self.cache_dir / (digest.hexdigest()[:32] + ".json")

    def _cached(self, key: Path) -> dict | None:
        try:
            return json.loads(key.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _store(self, key: Path, record: dict) -> None:
        # Windows denies os.replace while a reader holds the destination
        # (findings.md); best-effort, never fatal. The temp name carries a
        # UUID and not just the pid: the labeller runs six judge calls in
        # SIX THREADS OF ONE PROCESS, so a pid-only name is the same path
        # for all of them and they overwrite each other's half-written
        # files. The cost of that is silent -- the call still returns, the
        # cache entry is simply lost -- which on a two-minute call is the
        # most expensive kind of silence there is.
        tmp = key.with_suffix(f".{uuid4().hex[:8]}.tmp")
        try:
            tmp.write_text(json.dumps(record), encoding="utf-8")
            os.replace(tmp, key)
        except OSError:
            try:
                tmp.unlink()
            except OSError:
                pass

    # -- one directed call --------------------------------------------
    def ask(self, frames, prompt: str, salt: str) -> Directed:
        import urllib.request

        settings = self.settings
        key = self._key(frames, prompt, salt)
        cached = self._cached(key)
        if cached is not None:
            self.cache_hits += 1
            return Directed(**cached)

        content = [{"type": "image_url", "image_url": {"url": _png_data_uri(f)}}
                   for f in frames]
        content.append({"type": "text", "text": prompt})
        body = {
            "messages": [{"role": "user", "content": content}],
            "max_tokens": int(settings.max_tokens),
            "temperature": float(settings.temperature),
            "top_p": float(settings.top_p),
            "top_k": int(settings.top_k),
            "logprobs": True,
            "top_logprobs": int(settings.top_logprobs),
            "chat_template_kwargs": {"enable_thinking": bool(settings.thinking)},
        }
        request = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(
                    request, timeout=float(settings.timeout_s)) as response:
                payload = json.loads(response.read())
        except Exception as error:                          # noqa: BLE001
            self.failures += 1
            elapsed = time.perf_counter() - started
            self.seconds += elapsed
            return Directed(0.0, "", False,
                            f"transport:{type(error).__name__}", elapsed, 0)
        elapsed = time.perf_counter() - started
        self.seconds += elapsed
        self.calls += 1
        parsed = answer_logprobs(payload, settings)
        if parsed.reason == "truncated":
            self.truncated += 1
        record = Directed(parsed.delta, parsed.answer, parsed.ok, parsed.reason,
                          elapsed, parsed.tokens, parsed.floored,
                          parsed.text[-200:])
        # A refused call is cached too. It cost two minutes and it will
        # be refused again for the same reason; re-paying for it is the
        # kind of waste a budget this tight cannot absorb.
        self._store(key, asdict(record))
        return record

    def report(self) -> dict:
        return {"calls": self.calls, "cache_hits": self.cache_hits,
                "failures": self.failures, "truncated": self.truncated,
                "seconds": round(self.seconds, 1),
                "s_per_call": round(self.seconds / max(1, self.calls), 1)}


# ---------------------------------------------------------------------
# The judge
# ---------------------------------------------------------------------

def build_prompt(n_context: int, n_a: int, n_b: int) -> str:
    return JUDGE_TEMPLATE.format(
        c=n_context, a0=n_context + 1, a1=n_context + n_a,
        b0=n_context + n_a + 1, b1=n_context + n_a + n_b)


class PairwiseJudge:
    """Two directed calls, symmetrised into one signed preference.

    The client is INJECTED so the whole thing is testable without a
    server: every property this module claims -- position bias cancels,
    an unstable pair is refused, a truncated call is refused -- is a
    golden test over a stub client, not a promise.
    """

    def __init__(self, client, settings: JudgeSettings | None = None) -> None:
        self.client = client
        self.settings = settings or getattr(client, "settings", None) \
            or JudgeSettings()

    def directed(self, context: np.ndarray, first: Clip, second: Clip,
                 salt: str) -> Directed:
        frames = list(context) + list(first.frames) + list(second.frames)
        prompt = build_prompt(len(context), len(first), len(second))
        return self.client.ask(frames, prompt, salt)

    def judge(self, context: np.ndarray, clip_i: Clip, clip_j: Clip,
              salt: str = "") -> Judgement:
        """m_ij for one sibling pair, or a refusal saying which half failed."""

        settings = self.settings
        started = time.perf_counter()
        forward = self.directed(context, clip_i, clip_j, f"{salt}-ab")
        backward = self.directed(context, clip_j, clip_i, f"{salt}-ba")
        elapsed = time.perf_counter() - started
        answers = (forward.answer, backward.answer)
        floored = int(forward.floored) + int(backward.floored)
        if not forward.ok or not backward.ok:
            reason = forward.reason if not forward.ok else backward.reason
            return Judgement(0.0, forward.delta, backward.delta, False,
                             reason, False, elapsed, 2, answers, floored, 0.0)
        # THE SYMMETRISATION, and the two halves it splits a pair into.
        # A judge that prefers whichever clip is shown FIRST contributes
        # the same amount to both orders, so it lands entirely in `bias`
        # and is exactly absent from `m`. Measured on this box on
        # 2026-08-13 over eight pairs of real frames, that bias is the
        # DOMINANT term -- +2.2 to +4.3, against a content term of 0.59
        # and 0.70 -- which is why a single unsymmetrised call would be
        # mostly presentation order and why both orders are always paid
        # for even at two minutes each.
        m = 0.5 * (forward.delta - backward.delta)
        bias = 0.5 * (forward.delta + backward.delta)
        unstable = (
            math.copysign(1.0, forward.delta) == math.copysign(1.0, backward.delta)
            and min(abs(forward.delta), abs(backward.delta))
            >= float(settings.stability_floor))
        # A TIE IS NOT A TRAINING SIGNAL, and it is the only content-based
        # refusal left. `unstable` still travels in every row -- a run
        # whose pairs all agree in sign has a heavily order-biased judge
        # and that must be visible -- but it only REFUSES when the caller
        # asks for the literal rule (JudgeSettings.refuse_unstable, which
        # documents why it is off).
        tie = abs(m) <= float(settings.tie_floor)
        refused = tie or (unstable and bool(settings.refuse_unstable))
        reason = ("tie" if tie
                  else ("unstable"
                        if unstable and settings.refuse_unstable else "ok"))
        return Judgement(
            float(m), forward.delta, backward.delta, not refused, reason,
            unstable, elapsed, 2, answers, floored, float(bias))


__all__ = [
    "ANSWER_MARKER",
    "Clip",
    "Directed",
    "JUDGE_TEMPLATE",
    "JudgeClient",
    "JudgeSettings",
    "Judgement",
    "PairwiseJudge",
    "answer_logprobs",
    "build_prompt",
]
