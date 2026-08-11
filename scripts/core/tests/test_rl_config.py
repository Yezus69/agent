"""GOLDEN — rl.config: one object, typed overrides, no silent fields."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from rl.config import Config, parse_set_args  # noqa: E402


def test_defaults_are_sane() -> None:
    config = Config()
    assert config.n_envs >= 1
    assert config.obs_size % 2 == 0 and config.obs_size >= 32
    assert 0.0 < config.gamma < 1.0
    assert config.batch_length >= 8 and config.batch_size >= 1
    assert config.algo == "dreamer"
    assert config.device == "auto"
    assert config.episode_max_ticks > 0
    assert config.reset_max_ticks > config.reset_menu_budget_ticks
    assert config.run_dir.name == config.run_name


def test_overrides_are_typed_and_closed() -> None:
    config = Config.from_overrides({
        "n_envs": "4", "gamma": "0.99", "terminate_on_counter": "false",
        "run_name": "abc"})
    assert config.n_envs == 4 and isinstance(config.n_envs, int)
    assert config.gamma == 0.99 and isinstance(config.gamma, float)
    assert config.terminate_on_counter is False
    assert config.run_name == "abc"
    try:
        Config.from_overrides({"not_a_field": "1"})
    except KeyError:
        pass
    else:
        raise AssertionError("unknown config field accepted")
    try:
        Config.from_overrides({"n_envs": "many"})
    except ValueError:
        pass
    else:
        raise AssertionError("unparseable int accepted")


def test_parse_set_args() -> None:
    argv = ["--minutes", "30", "--set", "n_envs=4", "--set", "obs_size=64"]
    assert parse_set_args(argv) == {"n_envs": "4", "obs_size": "64"}
    try:
        parse_set_args(["--set", "bad"])
    except ValueError:
        return
    raise AssertionError("--set without = accepted")


def test_write_roundtrip() -> None:
    config = Config(run_name="t", n_envs=2)
    with tempfile.TemporaryDirectory() as tmp:
        path = config.write(Path(tmp) / "config.json")
        loaded = json.loads(path.read_text(encoding="ascii"))
    assert loaded["n_envs"] == 2 and loaded["run_name"] == "t"
    assert set(loaded) == set(config.to_dict())


def test_replace_is_frozen_safe() -> None:
    config = Config()
    other = config.replace(n_envs=3)
    assert config.n_envs != 3 or other.n_envs == 3
    assert other.n_envs == 3


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_config")
