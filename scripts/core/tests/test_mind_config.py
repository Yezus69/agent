"""Configuration stays typed, closed, and economically bounded."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from mind.config import MindConfig, economy_report, parse_set_args  # noqa: E402


def test_defaults() -> None:
    cfg = MindConfig()
    assert cfg.n_envs >= 1 and cfg.obs_size >= 32
    assert 0 < cfg.gamma < 1 and cfg.batch_length >= 8
    assert cfg.reset_max_ticks > cfg.reset_menu_budget_ticks
    assert cfg.goal_reached_tau < cfg.goal_separation_tau
    assert economy_report(cfg)["ok"]


def test_typed_closed_overrides() -> None:
    cfg = MindConfig.from_overrides({
        "n_envs": "4",
        "gamma": "0.99",
        "terminate_on_counter": "false",
        "game": "mock",
    })
    assert cfg.n_envs == 4 and isinstance(cfg.n_envs, int)
    assert cfg.gamma == 0.99 and isinstance(cfg.gamma, float)
    assert cfg.terminate_on_counter is False and cfg.game == "mock"

    for bad in ({"not_a_field": "1"}, {"n_envs": "many"}):
        try:
            MindConfig.from_overrides(bad)
        except (KeyError, ValueError):
            pass
        else:
            raise AssertionError(f"invalid override accepted: {bad}")


def test_cli_pairs_and_replace() -> None:
    argv = ["--minutes", "30", "--set", "n_envs=4",
            "--set", "obs_size=64"]
    assert parse_set_args(argv) == {"n_envs": "4", "obs_size": "64"}
    try:
        parse_set_args(["--set", "bad"])
    except ValueError:
        pass
    else:
        raise AssertionError("malformed --set accepted")

    cfg = MindConfig()
    changed = cfg.replace(n_envs=3)
    assert cfg.n_envs == 6 and changed.n_envs == 3
    assert set(changed.to_dict()) == set(MindConfig.__dataclass_fields__)


if __name__ == "__main__":
    test_defaults()
    test_typed_closed_overrides()
    test_cli_pairs_and_replace()
    print("ALL PASS mind config")
