"""Transfer probes measure the student alone and steer practice starts."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from mind.config import MindConfig                    # noqa: E402
from mind.mockworld import MockAdapter, MockFleet     # noqa: E402
from mind.trainer import Trainer                      # noqa: E402


def quiet(_message: str) -> None:
    pass


def test_probe_legs_run_student_alone_and_feed_the_spawn_bias() -> None:
    cfg = MindConfig(
        game="mock", n_envs=2, obs_size=64, seed=11, device="cpu",
        wm_deter=64, wm_stoch=8, wm_classes=8, wm_cnn_depth=16,
        wm_units=64, wm_horizon=5,
        # No learner updates: this test watches the leg lifecycle only.
        prefill_ticks=10 ** 9,
        episode_max_ticks=40, probe_every_legs=3, probe_spawn_boost=0.4,
        checkpoint_every_ticks=10 ** 9, log_every_ticks=200)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        fleet = MockFleet(cfg.n_envs, seed=cfg.seed, obs=cfg.obs_size)
        trainer = Trainer(cfg, out, fleet, MockAdapter(), resume=False,
                          log=quiet)
        trainer.run(minutes=30.0, max_vec_steps=700)

        probes = int(trainer.s.director.counters["probe_legs"])
        legs = int(trainer.s.director.counters["legs"])
        assert probes > 0, "no probe leg ever started"
        assert probes < legs, "probes must stay the exception, not the diet"
        assert len(trainer.probe_results) == probes if probes <= 20 \
            else len(trainer.probe_results) == 20

        events = [json.loads(line) for line in
                  (out / "events.jsonl").read_text(encoding="ascii")
                  .splitlines()]
        probe_events = [e for e in events if e["kind"] == "probe"]
        # Only probes that ENDED during the run are scored.
        assert len(probe_events) >= probes - cfg.n_envs
        assert probe_events, "no probe outcome was ever scored"
        for event in probe_events:
            assert isinstance(event["crossed"], bool)
            assert 0.0 <= event["spawn_bias"] <= cfg.probe_spawn_boost
            assert 0.0 <= event["cross_rate"] <= 1.0
        bias = float(trainer.s.director.spawn_bias)
        assert 0.0 <= bias <= cfg.probe_spawn_boost
        rate = sum(trainer.probe_results) / len(trainer.probe_results)
        assert abs(bias - cfg.probe_spawn_boost * (1.0 - rate)) < 1e-9, (
            "the spawn bias must track the probe failure rate")

        # No probe leg may leave its student-alone flag behind.
        for env in range(cfg.n_envs):
            assert trainer.probing[env] == trainer.agent._probe[env]
        print(f"PASS probes ran student-alone and fed the bias "
              f"({probes} probes / {legs} legs, cross_rate={rate:.2f}, "
              f"spawn_bias={bias:.2f})")


if __name__ == "__main__":
    test_probe_legs_run_student_alone_and_feed_the_spawn_bias()
    print("ALL PASS mind probe")
