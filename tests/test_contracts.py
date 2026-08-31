"""Acceptance tests for WP-00's shared data contracts."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from jsonschema.validators import validator_for
from pydantic import ValidationError

from autodidact.contracts import (
    PUBLIC_MODELS,
    Action,
    Alarm,
    Edge,
    EpisodeMeta,
    GoalSpec,
    Observation,
    PlaceNode,
    PredicateReturn,
    SkillRecord,
    Verdict,
)
from autodidact.contracts.schema_export import (
    SCHEMA_DIALECT,
    SCHEMA_DIRECTORY,
    rendered_schemas,
    schema_differences,
    schema_filename,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def goal_payload() -> dict[str, object]:
    return {
        "goal_id": "g_mountain_star",
        "text": "Collect the star on top of the mountain",
        "predicate": {
            "checker_id": "sm64/star_count_delta@v3",
            "params": {"delta": 1},
        },
        "difficulty_est": 0.45,
        "proposer": "director",
        "context": {"place_node": "n_0412", "save_slot": None},
        "verify": {
            "clip_pre_s": 3.0,
            "clip_post_s": 5.0,
            "vlm_spotcheck_p": 0.1,
        },
    }


def verdict_payload() -> dict[str, object]:
    return {
        "goal_id": "g_mountain_star",
        "episode_id": "ep_0001",
        "result": "achieved",
        "confidence": 0.98,
        "source": "checker",
        "evidence": [{"t_ms": 4200, "note": "HUD star count increased"}],
        "flips": 0,
    }


def predicate_return_payload() -> dict[str, object]:
    return {
        "step_returns": [0.0, 1.0],
        "result": "achieved",
        "confidence": 0.99,
        "evidence": [{"frame_index": 1, "note": "visible HUD delta"}],
    }


def episode_payload() -> dict[str, object]:
    return {
        "episode_id": "ep_0001",
        "source": "actor",
        "config_hash": "sha256:0123456789abcdef",
        "adapter": "sm64",
        "speed_x": 4.0,
        "save_slot_origin": None,
    }


def test_observation_has_the_exact_pixel_only_surface() -> None:
    frame = np.zeros((90, 160, 3), dtype=np.uint8)
    observation = Observation(frame_u8=frame, t_game_ms=0)

    assert set(Observation.model_fields) == {
        "frame_u8",
        "frame_hi_u8",
        "audio_i16",
        "t_game_ms",
    }
    assert observation.frame_u8 is frame
    dumped = observation.model_dump(mode="json")
    assert dumped.keys() == Observation.model_fields.keys()
    assert dumped["frame_hi_u8"] is None
    assert dumped["audio_i16"] is None

    round_trip = Observation.model_validate_json(observation.model_dump_json())
    assert round_trip.frame_u8.dtype == np.uint8
    assert round_trip.frame_u8.shape == (90, 160, 3)
    assert np.array_equal(round_trip.frame_u8, frame)

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Observation(frame_u8=frame, t_game_ms=0, mario_x=12.0)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("frame_u8", np.zeros((90, 160, 3), dtype=np.float32)),
        ("frame_u8", np.zeros((160, 90, 3), dtype=np.uint8)),
        ("frame_hi_u8", np.zeros((360, 640, 4), dtype=np.uint8)),
        ("audio_i16", np.zeros((4, 1), dtype=np.int16)),
        ("audio_i16", np.zeros((4,), dtype=np.int32)),
        ("t_game_ms", -1),
        ("t_game_ms", True),
    ],
)
def test_observation_rejects_wrong_shapes_dtypes_and_times(
    field: str, value: object
) -> None:
    payload: dict[str, object] = {
        "frame_u8": np.zeros((90, 160, 3), dtype=np.uint8),
        "t_game_ms": 1,
    }
    payload[field] = value
    with pytest.raises(ValidationError):
        Observation.model_validate(payload)


def test_json_array_conversion_is_checked_before_casting() -> None:
    payload = {
        "frame_u8": np.zeros((90, 160, 3), dtype=np.uint8).tolist(),
        "audio_i16": [],
        "t_game_ms": 1,
    }
    observation = Observation.model_validate(payload)
    assert observation.frame_u8.dtype == np.uint8
    assert observation.audio_i16 is not None
    assert observation.audio_i16.dtype == np.int16

    payload["frame_u8"][0][0][0] = 256
    with pytest.raises(ValidationError, match="must fit uint8"):
        Observation.model_validate(payload)

    payload["frame_u8"][0][0] = [True, 1, 2]
    with pytest.raises(ValidationError, match="not booleans"):
        Observation.model_validate(payload)


def test_action_is_closed_and_rejects_nonfinite_or_invalid_scalars() -> None:
    action = Action.model_validate(
        {"stick": [-1.25, 0.5], "buttons": 0xFFFF, "chunk_len": 4}
    )
    assert action.model_dump(mode="json") == {
        "stick": [-1.25, 0.5],
        "buttons": 0xFFFF,
        "chunk_len": 4,
    }
    assert Action.model_validate_json(action.model_dump_json()) == action

    invalid = [
        {"stick": (math.nan, 0.0), "buttons": 0, "chunk_len": 1},
        {"stick": (1e100, 0.0), "buttons": 0, "chunk_len": 1},
        {"stick": (0.0,), "buttons": 0, "chunk_len": 1},
        {"stick": (0.0, 0.0), "buttons": 0x10000, "chunk_len": 1},
        {"stick": (0.0, 0.0), "buttons": True, "chunk_len": 1},
        {"stick": (0.0, 0.0), "buttons": 0, "chunk_len": 0},
        {"stick": (0.0, 0.0), "buttons": 0, "chunk_len": True},
    ]
    for payload in invalid:
        with pytest.raises(ValidationError):
            Action.model_validate(payload)


def test_predicate_return_binds_finite_step_values_to_frame_evidence() -> None:
    result = PredicateReturn.model_validate(predicate_return_payload())
    assert result.step_returns == (0.0, 1.0)
    assert result.evidence[0].frame_index == 1
    assert PredicateReturn.model_validate_json(result.model_dump_json()) == result

    invalid_payloads = [
        {**predicate_return_payload(), "step_returns": []},
        {**predicate_return_payload(), "step_returns": [0.0, math.nan]},
        {
            **predicate_return_payload(),
            "evidence": [{"frame_index": 2, "note": "outside the clip"}],
        },
        {**predicate_return_payload(), "evidence": []},
        {
            **predicate_return_payload(),
            "evidence": [{"frame_index": 0, "note": "x" * 513}],
        },
        {
            **predicate_return_payload(),
            "evidence": [
                {"frame_index": 0, "note": f"evidence {index}"} for index in range(257)
            ],
        },
    ]
    for payload in invalid_payloads:
        with pytest.raises(ValidationError):
            PredicateReturn.model_validate(payload)


def test_contract_snapshots_cannot_be_reassigned_after_validation() -> None:
    assert all(model.model_config.get("frozen") is True for model in PUBLIC_MODELS)

    action = Action(stick=(0.0, 0.0), buttons=0, chunk_len=1)
    with pytest.raises(ValidationError, match="Instance is frozen"):
        action.buttons = -1

    assert action.buttons == 0


def test_goal_is_json_safe_nested_and_closed() -> None:
    goal = GoalSpec.model_validate(goal_payload())
    assert GoalSpec.model_validate_json(goal.model_dump_json()) == goal

    invalid_proposer = goal_payload()
    invalid_proposer["proposer"] = "human"
    with pytest.raises(ValidationError):
        GoalSpec.model_validate(invalid_proposer)

    invalid_probability = goal_payload()
    invalid_probability["difficulty_est"] = 1.01
    with pytest.raises(ValidationError):
        GoalSpec.model_validate(invalid_probability)

    invalid_params = goal_payload()
    predicate = invalid_params["predicate"]
    assert isinstance(predicate, dict)
    predicate["params"] = {"unsafe": object()}
    with pytest.raises(ValidationError):
        GoalSpec.model_validate(invalid_params)

    nonfinite_params = goal_payload()
    predicate = nonfinite_params["predicate"]
    assert isinstance(predicate, dict)
    predicate["params"] = {"not_json": math.nan}
    with pytest.raises(ValidationError):
        GoalSpec.model_validate(nonfinite_params)

    nested_extra = goal_payload()
    verify = nested_extra["verify"]
    assert isinstance(verify, dict)
    verify["reward_bonus"] = 100
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        GoalSpec.model_validate(nested_extra)


def test_verdict_enums_credit_evidence_and_boundaries_are_enforced() -> None:
    verdict = Verdict.model_validate(verdict_payload())
    assert Verdict.model_validate_json(verdict.model_dump_json()) == verdict

    missing_evidence = verdict_payload()
    missing_evidence["evidence"] = []
    with pytest.raises(ValidationError):
        Verdict.model_validate(missing_evidence)

    for field, value in (
        ("result", "maybe"),
        ("source", "policy"),
        ("confidence", -0.01),
        ("confidence", math.inf),
        ("flips", -1),
    ):
        invalid = verdict_payload()
        invalid[field] = value
        with pytest.raises(ValidationError):
            Verdict.model_validate(invalid)


def test_memory_records_require_exact_vectors_and_consistent_counts() -> None:
    skill = SkillRecord(
        skill_id="skill_1",
        name="reach the bridge",
        goal_embedding=np.zeros(256, dtype=np.float32),
        context_sig="place:n_1",
        n=3,
        n_success=2,
        dur_ms_p50=1200,
    )
    skill_round_trip = SkillRecord.model_validate_json(skill.model_dump_json())
    assert skill_round_trip.model_dump(exclude={"goal_embedding"}) == skill.model_dump(
        exclude={"goal_embedding"}
    )
    assert np.array_equal(skill_round_trip.goal_embedding, skill.goal_embedding)

    place = PlaceNode(
        node_id="n_1",
        embedding=np.zeros(384, dtype=np.float32),
        thumb_ref="replay://ep_1/4200",
        name="castle foyer",
        visits=4,
    )
    place_round_trip = PlaceNode.model_validate_json(place.model_dump_json())
    assert place_round_trip.model_dump(exclude={"embedding"}) == place.model_dump(
        exclude={"embedding"}
    )
    assert np.array_equal(place_round_trip.embedding, place.embedding)

    edge = Edge(src="n_1", dst="n_2", n=4, n_success=3, dur_ms_p50=800)
    assert Edge.model_validate_json(edge.model_dump_json()) == edge

    with pytest.raises(ValidationError):
        SkillRecord(
            skill_id="skill_1",
            name="bad counts",
            goal_embedding=np.zeros(256, dtype=np.float32),
            context_sig="place:n_1",
            n=1,
            n_success=2,
            dur_ms_p50=1,
        )
    with pytest.raises(ValidationError, match="array shape"):
        PlaceNode(
            node_id="n_1",
            embedding=np.zeros(383, dtype=np.float32),
            thumb_ref="thumb",
            name="place",
            visits=0,
        )
    with pytest.raises(ValidationError, match="array dtype"):
        SkillRecord(
            skill_id="skill_1",
            name="wrong dtype",
            goal_embedding=np.zeros(256, dtype=np.float64),
            context_sig="place:n_1",
            n=0,
            n_success=0,
            dur_ms_p50=0,
        )
    complex_embedding = [1.0] * 256
    complex_embedding[0] = 1.0 + 2.0j
    with pytest.raises(ValidationError, match="not booleans or objects"):
        SkillRecord(
            skill_id="skill_1",
            name="complex embedding",
            goal_embedding=complex_embedding,
            context_sig="place:n_1",
            n=0,
            n_success=0,
            dur_ms_p50=0,
        )


@pytest.mark.parametrize("source", ["actor", "director_seed", "hint_biased", "eval"])
def test_episode_provenance_accepts_only_internal_sources(source: str) -> None:
    payload = episode_payload()
    payload["source"] = source
    episode = EpisodeMeta.model_validate(payload)
    assert EpisodeMeta.model_validate_json(episode.model_dump_json()) == episode


def test_episode_provenance_rejects_missing_external_and_extra_data() -> None:
    for source in ("human", "youtube", "dataset", ""):
        payload = episode_payload()
        payload["source"] = source
        with pytest.raises(ValidationError):
            EpisodeMeta.model_validate(payload)

    missing = episode_payload()
    del missing["source"]
    with pytest.raises(ValidationError):
        EpisodeMeta.model_validate(missing)

    extra = episode_payload()
    extra["rom_state"] = {"x": 12}
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        EpisodeMeta.model_validate(extra)

    padded_identity = episode_payload()
    padded_identity["episode_id"] = " ep_0001 "
    with pytest.raises(ValidationError):
        EpisodeMeta.model_validate(padded_identity)


def test_alarm_action_is_closed() -> None:
    alarm = Alarm(
        alarm_id="alarm_1",
        tripwire="judge_drift",
        severity="critical",
        detail="checker disagreement exceeded configured maximum",
        action_taken="pause_channel",
    )
    assert Alarm.model_validate_json(alarm.model_dump_json()) == alarm

    with pytest.raises(ValidationError):
        Alarm(
            alarm_id="alarm_2",
            tripwire="stuck",
            severity="warning",
            detail="frontier did not expand",
            action_taken="start_seed_session",
        )


def test_public_schemas_are_committed_and_closed() -> None:
    assert not schema_differences()
    rendered = rendered_schemas()
    assert len(rendered) == len(PUBLIC_MODELS)
    actual = {path.name for path in SCHEMA_DIRECTORY.glob("*.schema.json")}
    assert actual == set(rendered)

    for content in rendered.values():
        schema = json.loads(content)
        assert schema["$schema"] == SCHEMA_DIALECT
        assert schema["additionalProperties"] is False
        validator = validator_for(schema)
        validator.check_schema(schema)
        for definition in schema.get("$defs", {}).values():
            if "properties" in definition:
                assert definition["additionalProperties"] is False

    observation_schema = json.loads(rendered["observation.schema.json"])
    frame_schema = observation_schema["properties"]["frame_u8"]
    assert frame_schema["x-numpy-dtype"] == "uint8"
    assert frame_schema["x-numpy-shape"] == [90, 160, 3]
    assert frame_schema["minItems"] == frame_schema["maxItems"] == 90

    episode_schema = json.loads(rendered["episode-meta.schema.json"])
    assert episode_schema["properties"]["source"]["enum"] == [
        "actor",
        "director_seed",
        "hint_biased",
        "eval",
    ]
    verdict_schema = json.loads(rendered["verdict.schema.json"])
    assert verdict_schema["properties"]["evidence"]["minItems"] == 1
    for filename in ("skill-record.schema.json", "edge.schema.json"):
        schema = json.loads(rendered[filename])
        assert schema["x-runtime-invariants"] == ["n_success <= n"]


def test_serialized_models_validate_against_their_json_schemas() -> None:
    models = [
        Observation(
            frame_u8=np.zeros((90, 160, 3), dtype=np.uint8),
            t_game_ms=0,
        ),
        Action(stick=(0, 1), buttons=0, chunk_len=4),
        GoalSpec.model_validate(goal_payload()),
        PredicateReturn.model_validate(predicate_return_payload()),
        Verdict.model_validate(verdict_payload()),
        SkillRecord(
            skill_id="skill_1",
            name="skill",
            goal_embedding=np.zeros(256, dtype=np.float32),
            context_sig="place:n_1",
            n=1,
            n_success=1,
            dur_ms_p50=1,
        ),
        PlaceNode(
            node_id="n_1",
            embedding=np.zeros(384, dtype=np.float32),
            thumb_ref="thumb",
            name="place",
            visits=1,
        ),
        Edge(src="n_1", dst="n_2", n=1, n_success=1, dur_ms_p50=1),
        EpisodeMeta.model_validate(episode_payload()),
        Alarm(
            alarm_id="alarm_1",
            tripwire="latency",
            severity="warning",
            detail="latency exceeded the configured maximum",
            action_taken="notify",
        ),
    ]
    schemas = rendered_schemas()
    for model in models:
        filename = schema_filename(type(model))
        schema = json.loads(schemas[filename])
        validator_for(schema)(schema).validate(model.model_dump(mode="json"))


def test_contract_package_does_not_import_application_modules() -> None:
    package = REPO_ROOT / "src" / "autodidact" / "contracts"
    allowed_roots = {
        "__future__",
        "argparse",
        "collections",
        "functools",
        "json",
        "pathlib",
        "typing",
        "numpy",
        "pydantic",
    }
    for path in package.rglob("*.py"):
        relative_parts = path.relative_to(package).parts
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level > len(relative_parts):
                    pytest.fail(f"contract import escapes package in {path}: {node}")
                imported = [node.module or ""] if node.level == 0 else []
            else:
                continue
            for module in imported:
                assert module.partition(".")[0] in allowed_roots, (
                    f"{path.name} imports application or undeclared dependency {module!r}"
                )


def test_acceptance_config_is_numeric_and_component_scoped() -> None:
    config = yaml.safe_load(
        (REPO_ROOT / "configs" / "acceptance.yaml").read_text(encoding="utf-8")
    )
    expected_keys = {
        "device_sm64": {
            "instances",
            "soak_seconds",
            "max_crashes",
            "min_speed_x",
            "save_restore_max_frame_lag",
        },
        "substrate": {
            "act_batch_size",
            "act_latency_p99_max_ms",
            "stamping_min_frames_per_second",
        },
        "worldmodel": {
            "min_gradient_steps_per_second",
            "reward_head_min_auc",
        },
        "actor": {"act_latency_p99_max_ms"},
        "culture": {
            "min_decode_tokens_per_second",
            "image_prefill_max_seconds",
            "hud_reading_min_accuracy",
            "hud_reading_fixture_frames",
            "hud_fixture_max_wall_seconds",
            "menu_pilot_max_sim_seconds",
            "goal_spec_min_valid_rate",
            "goal_spec_proposals",
        },
        "judges": {
            "checker_validation_min_clips",
            "max_spotcheck_disagreement",
        },
        "selfplay": {"seed_session_max_sim_seconds"},
        "memory": {
            "min_loop_closure_recall",
            "max_false_course_merges",
        },
        "eval": {"smoke_seconds", "soak_seconds", "soak_max_crashes"},
        "tripwires": {
            "judge_drift_max_disagreement",
            "audit_drift_max_disagreement",
            "reward_spike_max_median_multiple",
            "stuck_max_seconds_without_frontier",
            "discovery_stall_max_seconds",
            "latency_p99_max_ms",
            "latency_persistence_samples",
            "collapse_actor_entropy_floor",
            "collapse_min_learner_updates",
            "audit_drift_pause_seconds",
        },
        "milestones": {
            "m0_5_soak_seconds",
            "m0_5_min_collection_steps",
            "m0_5_min_gradient_steps",
            "m0_5_max_replay_progress_gap_seconds",
            "m0_5_max_learner_progress_gap_seconds",
            "m0_5_max_device_crashes",
            "m0_5_max_non_agent_anchors",
            "e2_hud_min_agreement",
            "e2_world_state_min_agreement",
            "m1_eval_runs",
            "m1_min_successes",
            "m1_target_stars",
            "m1_max_play_seconds",
            "m2_target_stars",
            "m2_max_play_seconds",
            "m3_target_stars",
            "m3_max_unresolved_critical_alarms",
            "e4_min_sample_efficiency_multiple",
            "e5_min_verdict_agreement",
        },
    }
    assert config["schema_version"] == 1
    assert set(config) == {"schema_version", *expected_keys}
    for section, keys in expected_keys.items():
        assert set(config[section]) == keys
        assert config[section]
        assert all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value >= 0
            for value in config[section].values()
        )
    integer_fields = {
        ("device_sm64", "instances"),
        ("device_sm64", "soak_seconds"),
        ("device_sm64", "max_crashes"),
        ("device_sm64", "save_restore_max_frame_lag"),
        ("substrate", "act_batch_size"),
        ("substrate", "stamping_min_frames_per_second"),
        ("culture", "hud_reading_fixture_frames"),
        ("culture", "hud_fixture_max_wall_seconds"),
        ("culture", "menu_pilot_max_sim_seconds"),
        ("culture", "goal_spec_proposals"),
        ("judges", "checker_validation_min_clips"),
        ("selfplay", "seed_session_max_sim_seconds"),
        ("memory", "max_false_course_merges"),
        ("eval", "smoke_seconds"),
        ("eval", "soak_seconds"),
        ("eval", "soak_max_crashes"),
        ("tripwires", "stuck_max_seconds_without_frontier"),
        ("tripwires", "discovery_stall_max_seconds"),
        ("tripwires", "latency_persistence_samples"),
        ("milestones", "m0_5_soak_seconds"),
        ("milestones", "m0_5_min_collection_steps"),
        ("milestones", "m0_5_min_gradient_steps"),
        ("milestones", "m0_5_max_replay_progress_gap_seconds"),
        ("milestones", "m0_5_max_learner_progress_gap_seconds"),
        ("milestones", "m0_5_max_device_crashes"),
        ("milestones", "m0_5_max_non_agent_anchors"),
        ("milestones", "m1_eval_runs"),
        ("milestones", "m1_min_successes"),
        ("milestones", "m1_target_stars"),
        ("milestones", "m1_max_play_seconds"),
        ("milestones", "m2_target_stars"),
        ("milestones", "m2_max_play_seconds"),
        ("milestones", "m3_target_stars"),
        ("milestones", "m3_max_unresolved_critical_alarms"),
    }
    probability_fields = {
        ("worldmodel", "reward_head_min_auc"),
        ("culture", "hud_reading_min_accuracy"),
        ("culture", "goal_spec_min_valid_rate"),
        ("judges", "max_spotcheck_disagreement"),
        ("memory", "min_loop_closure_recall"),
        ("tripwires", "judge_drift_max_disagreement"),
        ("tripwires", "audit_drift_max_disagreement"),
        ("milestones", "e2_hud_min_agreement"),
        ("milestones", "e2_world_state_min_agreement"),
        ("milestones", "e5_min_verdict_agreement"),
    }
    zero_allowed_fields = {
        ("device_sm64", "max_crashes"),
        ("device_sm64", "save_restore_max_frame_lag"),
        ("memory", "max_false_course_merges"),
        ("eval", "soak_max_crashes"),
        ("milestones", "m0_5_max_device_crashes"),
        ("milestones", "m0_5_max_non_agent_anchors"),
        ("milestones", "m3_max_unresolved_critical_alarms"),
    }
    for section, keys in expected_keys.items():
        for key in keys:
            value = config[section][key]
            if (section, key) in integer_fields:
                assert isinstance(value, int) and not isinstance(value, bool)
            if (section, key) in probability_fields:
                assert 0.0 <= value <= 1.0
            if (section, key) not in zero_allowed_fields:
                assert value > 0

    assert config["tripwires"]["reward_spike_max_median_multiple"] > 1.0
    assert (
        config["judges"]["max_spotcheck_disagreement"]
        == config["tripwires"]["judge_drift_max_disagreement"]
    )
    assert (
        config["actor"]["act_latency_p99_max_ms"]
        == config["tripwires"]["latency_p99_max_ms"]
    )
    assert (
        config["milestones"]["m1_min_successes"] <= config["milestones"]["m1_eval_runs"]
    )
    for progress_gap in (
        "m0_5_max_replay_progress_gap_seconds",
        "m0_5_max_learner_progress_gap_seconds",
    ):
        assert (
            config["milestones"][progress_gap]
            < config["milestones"]["m0_5_soak_seconds"]
        )
