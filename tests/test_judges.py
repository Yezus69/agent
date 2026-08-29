"""WP-10 acceptance: author, validate, register, judge, and guard credit."""

from __future__ import annotations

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
)
from autodidact.culture.checkers import (
    CheckerAuthor,
    CheckerAuthorError,
    CheckerCatalog,
    CheckerDraft,
    CheckerSandbox,
    CheckerSourceError,
    CheckerValidationCase,
    CheckerValidator,
)
from autodidact.culture.judges import CheckerJudge, PixelClip, bind_checker
from autodidact.culture.reward_registry import (
    CheckerSource,
    RewardRegistry,
)
from autodidact.memory import Ledger
from ci_guards.acceptance import threshold
from ci_guards.guards import check_reward_flow
from ci_guards.model import Repository

CHECKER_ID = "sm64/visible_pixel_delta@v1"
CHECKER_SOURCE = """\
import numpy as np

def check(frame_seq, params):
    channel = int(params["channel"])
    delta = frame_seq[-1, 0, 0, channel].astype(np.int16) - frame_seq[0, 0, 0, channel].astype(np.int16)
    achieved = int(delta) >= int(params["minimum_delta"])
    returns = [0.0 for _ in frame_seq]
    if achieved:
        returns[-1] = 1.0
    return {
        "step_returns": returns,
        "result": "achieved" if achieved else "failed",
        "confidence": 1.0,
        "evidence": [{"frame_index": len(frame_seq) - 1, "note": "visible pixel delta"}],
    }
"""


class _DraftClient:
    def __init__(self, draft: CheckerDraft) -> None:
        self.draft = draft
        self.prompts: list[str] = []

    def complete_model(
        self,
        images: object,
        prompt: str,
        response_model: object,
        *,
        max_tokens: int | None = None,
    ) -> CheckerDraft:
        del images, max_tokens
        assert response_model is CheckerDraft
        self.prompts.append(prompt)
        return self.draft


def _frames(achieved: bool) -> np.ndarray:
    frames = np.zeros((2, 3, 4, 3), dtype=np.uint8)
    if achieved:
        frames[-1, 0, 0, 0] = 255
    return frames


def _meta(index: int) -> EpisodeMeta:
    return EpisodeMeta(
        episode_id=f"wp10_validation_{index:04d}",
        source="director_seed",
        config_hash="wp10-test-config",
        adapter="sm64",
        speed_x=1.0,
        save_slot_origin=None,
    )


def _goal() -> GoalSpec:
    return GoalSpec(
        goal_id="g_visible_delta",
        text="Make the visible target change",
        predicate=GoalPredicate(
            checker_id=CHECKER_ID,
            params={"channel": 0, "minimum_delta": 128},
        ),
        difficulty_est=0.5,
        proposer="director",
        context=GoalContext(place_node="n_fixture", save_slot=None),
        verify=GoalVerification(
            clip_pre_s=1.0,
            clip_post_s=1.0,
            vlm_spotcheck_p=0.1,
        ),
    )


def test_author_validate_register_and_judge_loop(tmp_path: Path) -> None:
    client = _DraftClient(CheckerDraft(checker_id=CHECKER_ID, source=CHECKER_SOURCE))
    author = CheckerAuthor(tmp_path / "checkers", client=client)
    artifact = author.author(
        CHECKER_ID,
        images=(_frames(True)[-1],),
        checker_request="Detect the visible target changing by the requested delta.",
        labeled_examples="Alternating achieved and failed self-generated clips.",
    )
    assert client.prompts
    assert "PredicateReturn JSON Schema" in client.prompts[0]
    assert "numpy: " in client.prompts[0]
    assert "cv2: " in client.prompts[0]
    assert "cv2: randShuffle" not in client.prompts[0]
    assert artifact.source_digest

    minimum_clips = threshold("judges", "checker_validation_min_clips")
    maximum_disagreement = threshold("judges", "max_spotcheck_disagreement")
    assert isinstance(minimum_clips, int)
    cases = tuple(
        CheckerValidationCase(
            clip_id=f"clip_{index:04d}",
            episode_meta=_meta(index),
            frame_seq=_frames(index % 2 == 0),
            params={"channel": 0, "minimum_delta": 128},
            expected_result="achieved" if index % 2 == 0 else "failed",
        )
        for index in range(minimum_clips)
    )
    sandbox = CheckerSandbox(timeout_s=10.0)
    validator = CheckerValidator(
        sandbox,
        minimum_clips=minimum_clips,
        maximum_disagreement=float(maximum_disagreement),
    )
    validated = validator.validate(artifact, cases)
    catalog = CheckerCatalog(validator)
    catalog.register(validated)

    registry = RewardRegistry()
    channel = registry.register(
        "visible-target-delta",
        CheckerSource(CHECKER_ID, validated.report.validation_digest),
        cap=1.0,
        decay=1.0,
    )
    binding = bind_checker(catalog=catalog, registry=registry, channel=channel)
    with Ledger(tmp_path / "ledger.sqlite") as ledger:
        judgment = CheckerJudge(
            binding,
            sandbox=sandbox,
            ledger=ledger,
        ).evaluate(
            _goal(),
            "episode_runtime",
            PixelClip(_frames(True), (100, 200)),
            reward_step=0,
        )
        assert judgment.verdict.result == "achieved"
        assert judgment.verdict.evidence[0].t_ms == 200
        assert judgment.reward.channels == ("visible-target-delta",)
        torch.testing.assert_close(
            registry.tensor(judgment.reward),
            torch.tensor([0.0, 1.0]),
        )
        assert ledger.records(kind="verdict")[0].payload == judgment.verdict


def test_checker_author_rejects_identity_drift_and_unsafe_source(
    tmp_path: Path,
) -> None:
    wrong_id = _DraftClient(
        CheckerDraft(checker_id="sm64/other@v1", source=CHECKER_SOURCE)
    )
    with pytest.raises(CheckerAuthorError, match="changed"):
        CheckerAuthor(tmp_path / "wrong-id", client=wrong_id).author(
            CHECKER_ID,
            images=(),
            checker_request="Write the checker.",
            labeled_examples="Self-generated examples.",
        )

    unsafe = _DraftClient(
        CheckerDraft(
            checker_id=CHECKER_ID,
            source=CHECKER_SOURCE.replace(
                'channel = int(params["channel"])',
                'channel = int(open("hidden.txt").read())',
            ),
        )
    )
    with pytest.raises(CheckerSourceError):
        CheckerAuthor(tmp_path / "unsafe", client=unsafe).author(
            CHECKER_ID,
            images=(),
            checker_request="Write the checker.",
            labeled_examples="Self-generated examples.",
        )


def _write_guard_fixture(root: Path, *, body: str) -> None:
    registry = root / "src" / "autodidact" / "culture" / "reward_registry.py"
    learner = root / "src" / "autodidact" / "worldmodel" / "learner.py"
    registry.parent.mkdir(parents=True)
    learner.parent.mkdir(parents=True)
    registry.write_text(
        """\
class RegisteredReward:
    pass

class RewardIssuer:
    def issue(self, value, step):
        return RegisteredReward()

class RewardRegistry:
    def register(self, channel, source, cap, decay):
        return None

    def resolve(self, channel, value, step):
        return RegisteredReward()

    def tensor(self, reward):
        return object()
""",
        encoding="utf-8",
    )
    learner.write_text(
        "from autodidact.culture.reward_registry import "
        "RegisteredReward, RewardIssuer, RewardRegistry\n\n"
        "def learn(registry: RewardRegistry, issuer: RewardIssuer, value: object, "
        "label: RegisteredReward) -> object:\n"
        f"    {body}\n"
        "    return reward\n",
        encoding="utf-8",
    )


def test_g4_accepts_materialization_and_rejects_learner_issuance(
    tmp_path: Path,
) -> None:
    accepted = tmp_path / "accepted"
    _write_guard_fixture(accepted, body="reward = registry.tensor(label)")
    assert check_reward_flow(Repository.load(accepted)) == []

    cases = (
        ("constructor", "reward = RegisteredReward()", "G4-LEARNER-CONSTRUCTOR"),
        (
            "registry-resolve",
            "reward = registry.resolve('verified', value, step=0)",
            "G4-LEARNER-ISSUANCE",
        ),
        (
            "issuer-issue",
            "reward = issuer.issue(value, step=0)",
            "G4-LEARNER-ISSUANCE",
        ),
    )
    for name, body, expected_code in cases:
        rejected = tmp_path / name
        _write_guard_fixture(rejected, body=body)
        codes = {
            finding.code for finding in check_reward_flow(Repository.load(rejected))
        }
        assert expected_code in codes
