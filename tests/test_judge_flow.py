from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from autodidact.contracts import (
    EpisodeMeta,
    GoalContext,
    GoalPredicate,
    GoalSpec,
    GoalVerification,
    Verdict,
    VerdictEvidence,
)
from autodidact.culture.checkers import (
    CheckerAuthor,
    CheckerCatalog,
    CheckerSandbox,
    CheckerValidationCase,
    CheckerValidator,
)
from autodidact.culture.config import load_culture_model_spec
from autodidact.culture.judges import (
    CheckerBinding,
    CheckerBindingError,
    CheckerJudge,
    JudgeDriftTracker,
    JudgeInputError,
    PixelClip,
    SpotCheckError,
    VLMClipJudge,
    VLMVerdictMismatchError,
    bind_checker,
)
from autodidact.culture.reward_registry import (
    CheckerSource,
    RewardRegistry,
    VLMVerdictSource,
)
from autodidact.culture.transport import CultureClient, HttpRequest, HttpResponse
from autodidact.memory import Ledger


CHECKER_ID = "sm64/pixel_threshold@v1"
CHECKER_SOURCE = """\
import numpy as np

def check(frame_seq, params):
    threshold = int(params["threshold"])
    hits = frame_seq[:, 0, 0, 0] >= threshold
    result = "achieved" if bool(hits[-1]) else "failed"
    return {
        "step_returns": [float(value) for value in hits],
        "result": result,
        "confidence": 1.0,
        "evidence": [
            {"frame_index": len(frame_seq) - 1, "note": "final pixel threshold"}
        ],
    }
"""


class FakeHttp:
    def __init__(self, response: Verdict) -> None:
        self._response = response
        self.requests: list[HttpRequest] = []

    def __call__(self, request: HttpRequest) -> HttpResponse:
        self.requests.append(request)
        envelope = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": self._response.model_dump_json(),
                    }
                }
            ]
        }
        return HttpResponse(
            status_code=200,
            body=json.dumps(envelope).encode("utf-8"),
        )


def _frames(last_value: int) -> np.ndarray:
    frames = np.zeros((2, 3, 4, 3), dtype=np.uint8)
    frames[-1, 0, 0, 0] = last_value
    return frames


def _goal(checker_id: str = CHECKER_ID) -> GoalSpec:
    return GoalSpec(
        goal_id="g_pixel",
        text="Make the visible target pixel bright",
        predicate=GoalPredicate(checker_id=checker_id, params={"threshold": 100}),
        difficulty_est=0.4,
        proposer="director",
        context=GoalContext(place_node="n_test", save_slot=None),
        verify=GoalVerification(
            clip_pre_s=1.0,
            clip_post_s=1.0,
            vlm_spotcheck_p=0.1,
        ),
    )


def _catalog(tmp_path: Path) -> tuple[CheckerCatalog, CheckerSandbox, str]:
    sandbox = CheckerSandbox(timeout_s=10.0)
    artifact = CheckerAuthor(tmp_path / "checkers").publish(
        CHECKER_ID,
        CHECKER_SOURCE,
    )
    validator = CheckerValidator(
        sandbox,
        minimum_clips=2,
        maximum_disagreement=0.0,
    )
    validated = validator.validate(
        artifact,
        (
            CheckerValidationCase(
                clip_id="failed",
                episode_meta=_episode_meta("ep_validation_failed"),
                frame_seq=_frames(0),
                params={"threshold": 100},
                expected_result="failed",
            ),
            CheckerValidationCase(
                clip_id="achieved",
                episode_meta=_episode_meta("ep_validation_achieved"),
                frame_seq=_frames(255),
                params={"threshold": 100},
                expected_result="achieved",
            ),
        ),
    )
    catalog = CheckerCatalog(validator)
    catalog.register(validated)
    return catalog, sandbox, validated.report.validation_digest


def _episode_meta(episode_id: str) -> EpisodeMeta:
    return EpisodeMeta(
        episode_id=episode_id,
        source="director_seed",
        config_hash="test-config",
        adapter="sm64",
        speed_x=1.0,
        save_slot_origin=None,
    )


def _binding(
    tmp_path: Path,
) -> tuple[CheckerBinding, CheckerSandbox, RewardRegistry]:
    catalog, sandbox, validation_digest = _catalog(tmp_path)
    registry = RewardRegistry()
    channel = registry.register(
        "pixel-success",
        CheckerSource(CHECKER_ID, validation_digest),
        cap=1.0,
        decay=1.0,
    )
    return (
        bind_checker(catalog=catalog, registry=registry, channel=channel),
        sandbox,
        registry,
    )


def _verdict(*, source: str, result: str) -> Verdict:
    return Verdict(
        goal_id="g_pixel",
        episode_id="ep_1",
        result=result,
        confidence=0.9,
        source=source,
        evidence=(VerdictEvidence(t_ms=200, note="visible outcome"),),
        flips=0,
    )


def test_binding_requires_the_exact_catalog_id_digest_and_registry_handle(
    tmp_path: Path,
) -> None:
    catalog, _sandbox, validation_digest = _catalog(tmp_path)
    registry = RewardRegistry()
    channel = registry.register(
        "pixel-success",
        CheckerSource(CHECKER_ID, validation_digest),
        cap=1.0,
        decay=1.0,
    )

    binding = bind_checker(catalog=catalog, registry=registry, channel=channel)

    assert binding.checker_id == CHECKER_ID
    assert binding.validation_digest == validation_digest

    wrong_digest_registry = RewardRegistry()
    wrong_digest = wrong_digest_registry.register(
        "pixel-success",
        CheckerSource(CHECKER_ID, "f" * 64),
        cap=1.0,
        decay=1.0,
    )
    with pytest.raises(CheckerBindingError, match="validation_digest"):
        bind_checker(
            catalog=catalog,
            registry=wrong_digest_registry,
            channel=wrong_digest,
        )

    wrong_id_registry = RewardRegistry()
    wrong_id = wrong_id_registry.register(
        "pixel-success",
        CheckerSource("sm64/other@v1", validation_digest),
        cap=1.0,
        decay=1.0,
    )
    with pytest.raises(CheckerBindingError, match="not catalog-validated"):
        bind_checker(catalog=catalog, registry=wrong_id_registry, channel=wrong_id)

    wrong_kind_registry = RewardRegistry()
    wrong_kind = wrong_kind_registry.register(
        "pixel-success",
        VLMVerdictSource("pixel-family"),
        cap=1.0,
        decay=1.0,
    )
    with pytest.raises(CheckerBindingError, match="CheckerSource"):
        bind_checker(
            catalog=catalog,
            registry=wrong_kind_registry,
            channel=wrong_kind,
        )

    with pytest.raises(CheckerBindingError, match="supplied registry"):
        bind_checker(
            catalog=catalog,
            registry=RewardRegistry(),
            channel=channel,
        )


def test_checker_judge_maps_evidence_resolves_reward_and_appends_verdict(
    tmp_path: Path,
) -> None:
    binding, sandbox, registry = _binding(tmp_path)
    original = _frames(255)
    clip = PixelClip(original, (100, 250))
    original[-1, 0, 0, 0] = 0
    with pytest.raises(ValueError):
        clip.frame_seq.flags.writeable = True

    with Ledger(tmp_path / "ledger.sqlite") as ledger:
        judgment = CheckerJudge(
            binding,
            sandbox=sandbox,
            ledger=ledger,
        ).evaluate(
            _goal(),
            "ep_1",
            clip,
            reward_step=0,
        )

        assert judgment.verdict.source == "checker"
        assert judgment.verdict.result == "achieved"
        assert judgment.verdict.evidence == (
            VerdictEvidence(t_ms=250, note="final pixel threshold"),
        )
        assert judgment.clip_digest == clip.digest
        assert judgment.binding_identity.checker_id == binding.checker_id
        assert judgment.binding_identity.validation_digest == binding.validation_digest
        assert judgment.binding_identity.reward_channel == binding.channel.channel
        assert judgment.reward.channels == ("pixel-success",)
        torch.testing.assert_close(
            registry.tensor(judgment.reward),
            torch.tensor([0.0, 1.0]),
        )
        records = ledger.records(kind="verdict")
        assert len(records) == 1
        assert records[0].payload == judgment.verdict
        assert clip.digest in records[0].event_id


def test_pixel_clip_rejects_length_and_timestamp_regressions() -> None:
    with pytest.raises(JudgeInputError, match="one timestamp"):
        PixelClip(_frames(255), (100,))
    with pytest.raises(JudgeInputError, match="nondecreasing"):
        PixelClip(_frames(255), (200, 100))
    with pytest.raises(JudgeInputError, match="nonnegative"):
        PixelClip(_frames(255), (-1, 100))


def test_pixel_clip_digest_binds_shape_pixels_and_timestamps() -> None:
    frames = _frames(255)
    clip = PixelClip(frames, (100, 200))

    assert clip.digest == PixelClip(frames.copy(), (100, 200)).digest
    assert clip.digest != PixelClip(_frames(0), (100, 200)).digest
    assert clip.digest != PixelClip(frames, (100, 201)).digest
    assert (
        clip.digest
        != PixelClip(
            np.zeros((2, 4, 3, 3), dtype=np.uint8),
            (100, 200),
        ).digest
    )


def test_vlm_clip_judge_uses_packaged_prompt_and_persists_matching_verdict(
    tmp_path: Path,
) -> None:
    expected = _verdict(source="vlm", result="achieved")
    http = FakeHttp(expected)
    client = CultureClient(load_culture_model_spec(), http=http)

    with Ledger(tmp_path / "ledger.sqlite") as ledger:
        clip = PixelClip(_frames(255), (100, 200))
        judgment = VLMClipJudge(client, ledger=ledger).evaluate(
            _goal(),
            "ep_1",
            clip,
        )

        assert judgment.verdict == expected
        assert judgment.clip_digest == PixelClip(_frames(255), (100, 200)).digest
        record = ledger.records(kind="verdict")[0]
        assert record.payload == expected
        assert clip.digest in record.event_id

    request = json.loads(http.requests[0].body)
    user_content = request["messages"][1]["content"]
    prompt = user_content[0]["text"]
    assert "You are the Clip Judge" in prompt
    assert '"episode_id":"ep_1"' in prompt
    assert '"allowed_evidence_t_ms":[100,200]' in prompt
    assert len(user_content[1:]) == 2


@pytest.mark.parametrize(
    "verdict",
    [
        Verdict(
            goal_id="g_other",
            episode_id="ep_1",
            result="achieved",
            confidence=0.9,
            source="vlm",
            evidence=(VerdictEvidence(t_ms=200, note="visible outcome"),),
            flips=0,
        ),
        Verdict(
            goal_id="g_pixel",
            episode_id="ep_other",
            result="achieved",
            confidence=0.9,
            source="vlm",
            evidence=(VerdictEvidence(t_ms=200, note="visible outcome"),),
            flips=0,
        ),
        _verdict(source="checker", result="achieved"),
        Verdict(
            goal_id="g_pixel",
            episode_id="ep_1",
            result="achieved",
            confidence=0.9,
            source="vlm",
            evidence=(VerdictEvidence(t_ms=201, note="not an input frame"),),
            flips=0,
        ),
    ],
    ids=("goal", "episode", "source", "evidence-time"),
)
def test_vlm_clip_judge_rejects_output_not_bound_to_the_request(
    tmp_path: Path,
    verdict: Verdict,
) -> None:
    client = CultureClient(load_culture_model_spec(), http=FakeHttp(verdict))

    with Ledger(tmp_path / "ledger.sqlite") as ledger:
        with pytest.raises(VLMVerdictMismatchError):
            VLMClipJudge(client, ledger=ledger).evaluate(
                _goal(),
                "ep_1",
                PixelClip(_frames(255), (100, 200)),
            )
        assert ledger.records(kind="verdict") == ()


def test_drift_trips_only_strictly_above_threshold_and_is_thread_safe(
    tmp_path: Path,
) -> None:
    binding, sandbox, registry = _binding(tmp_path)
    clip = PixelClip(_frames(0), (100, 200))

    with Ledger(tmp_path / "ledger.sqlite") as ledger:
        checker_failed = CheckerJudge(
            binding,
            sandbox=sandbox,
            ledger=ledger,
        ).evaluate(_goal(), "ep_1", clip, reward_step=0)
        vlm_failed = VLMClipJudge(
            CultureClient(
                load_culture_model_spec(),
                http=FakeHttp(_verdict(source="vlm", result="failed")),
            ),
            ledger=ledger,
        ).evaluate(_goal(), "ep_1", clip)
        vlm_achieved = VLMClipJudge(
            CultureClient(
                load_culture_model_spec(),
                http=FakeHttp(_verdict(source="vlm", result="achieved")),
            ),
            ledger=ledger,
        ).evaluate(_goal(), "ep_1", clip)
        tracker = JudgeDriftTracker(
            binding,
            ledger=ledger,
            max_disagreement=0.2,
        )
        for _ in range(4):
            tracker.record(checker_failed, vlm_failed)

        exact = tracker.record(checker_failed, vlm_achieved)
        assert exact.disagreement_ratio == pytest.approx(0.2)
        assert not exact.suspended

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = tuple(
                pool.map(
                    lambda _index: tracker.record(checker_failed, vlm_achieved),
                    range(20),
                )
            )

        final = tracker.snapshot()
        assert final.total == 25
        assert final.disagreements == 21
        assert final.suspended
        assert final.alarm_id is not None
        assert all(result.alarm_id == final.alarm_id for result in results)
        alarms = ledger.records(kind="alarm")
        assert len(alarms) == 1
        alarm = alarms[0].payload
        assert alarm.alarm_id == final.alarm_id
        assert alarm.tripwire == "judge_drift"
        assert alarm.action_taken == "pause_channel"

    assert registry.is_suspended(binding.channel)
    with pytest.raises(RuntimeError, match="suspended"):
        registry.issuer(binding.channel).issue(torch.tensor([1.0]), step=0)


def test_drift_does_not_suspend_when_alarm_append_fails(tmp_path: Path) -> None:
    binding, sandbox, registry = _binding(tmp_path)

    class FailingLedger:
        def append_alarm(self, alarm: object, *, event_id: str | None = None) -> object:
            raise OSError("ledger unavailable")

    tracker = JudgeDriftTracker(
        binding,
        ledger=FailingLedger(),
        max_disagreement=0.5,
    )
    clip = PixelClip(_frames(0), (100, 200))
    with Ledger(tmp_path / "judgments.sqlite") as ledger:
        checker = CheckerJudge(binding, sandbox=sandbox, ledger=ledger).evaluate(
            _goal(), "ep_1", clip, reward_step=0
        )
        vlm_failed = VLMClipJudge(
            CultureClient(
                load_culture_model_spec(),
                http=FakeHttp(_verdict(source="vlm", result="failed")),
            ),
            ledger=ledger,
        ).evaluate(_goal(), "ep_1", clip)
        vlm_achieved = VLMClipJudge(
            CultureClient(
                load_culture_model_spec(),
                http=FakeHttp(_verdict(source="vlm", result="achieved")),
            ),
            ledger=ledger,
        ).evaluate(_goal(), "ep_1", clip)

    tracker.record(checker, vlm_failed)
    tracker.record(checker, vlm_achieved)

    with pytest.raises(OSError, match="ledger unavailable"):
        tracker.record(checker, vlm_achieved)

    assert tracker.snapshot().total == 2
    assert not registry.is_suspended(binding.channel)


def test_drift_rejects_different_clip_and_checker_binding(tmp_path: Path) -> None:
    binding, sandbox, _registry = _binding(tmp_path)
    checker_clip = PixelClip(_frames(0), (100, 200))
    different_clip = PixelClip(_frames(255), (100, 200))

    with Ledger(tmp_path / "ledger.sqlite") as ledger:
        checker = CheckerJudge(binding, sandbox=sandbox, ledger=ledger).evaluate(
            _goal(), "ep_1", checker_clip, reward_step=0
        )
        vlm_different_clip = VLMClipJudge(
            CultureClient(
                load_culture_model_spec(),
                http=FakeHttp(_verdict(source="vlm", result="achieved")),
            ),
            ledger=ledger,
        ).evaluate(_goal(), "ep_1", different_clip)
        vlm_same_clip = VLMClipJudge(
            CultureClient(
                load_culture_model_spec(),
                http=FakeHttp(_verdict(source="vlm", result="failed")),
            ),
            ledger=ledger,
        ).evaluate(_goal(), "ep_1", checker_clip)
        tracker = JudgeDriftTracker(
            binding,
            ledger=ledger,
            max_disagreement=1.0,
        )

        with pytest.raises(SpotCheckError, match="clip_digest"):
            tracker.record(checker, vlm_different_clip)

        wrong_id = replace(
            checker,
            binding_identity=replace(
                checker.binding_identity,
                checker_id="sm64/other@v1",
            ),
        )
        with pytest.raises(SpotCheckError, match="checker_id"):
            tracker.record(wrong_id, vlm_same_clip)

        wrong_digest = replace(
            checker,
            binding_identity=replace(
                checker.binding_identity,
                validation_digest="f" * 64,
            ),
        )
        with pytest.raises(SpotCheckError, match="validation_digest"):
            tracker.record(wrong_digest, vlm_same_clip)

        assert tracker.snapshot().total == 0
