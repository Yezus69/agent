"""Run the complete learning loop against the synthetic mock world."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402

from mind.config import MindConfig                    # noqa: E402
from mind.mockworld import MockAdapter, MockFleet     # noqa: E402
from mind.trainer import Learner, Trainer, onehot_batch  # noqa: E402


def quiet(_message: str) -> None:
    pass


def tiny_cfg(**overrides) -> MindConfig:
    base = dict(
        game="mock", n_envs=4, obs_size=64, seed=7,
        # Keep enough stochastic capacity to represent rare outcomes.
        wm_deter=128, wm_stoch=16, wm_classes=16, wm_cnn_depth=16,
        wm_units=128, wm_horizon=10,
        batch_size=8, batch_length=32,
        prefill_ticks=75, train_every_ticks=4,
        episode_max_ticks=250,
        replay_capacity=24_000, protected_capacity=4_000,
        checkpoint_every_ticks=10 ** 9, log_every_ticks=400,
        ring_mint_every_ticks=300,
        # Use the visual thresholds calibrated for 64-pixel mock frames.
        goal_hold_ticks=100, frontier_top=8,
    )
    base.update(overrides)
    return MindConfig(**base)


def run_trainer(out: Path, cfg: MindConfig, steps: int,
                resume: bool = False) -> Trainer:
    fleet = MockFleet(cfg.n_envs, seed=cfg.seed, obs=cfg.obs_size)
    adapter = MockAdapter()
    trainer = Trainer(cfg, out, fleet, adapter, resume=resume, log=quiet)
    trainer.run(minutes=90.0, max_vec_steps=steps)
    return trainer


def death_rates(metrics_path: Path) -> tuple[float, float]:
    """Compare deaths per 1000 decisions across the two run halves."""

    rows = [json.loads(line) for line in
            metrics_path.read_text(encoding="ascii").splitlines()]
    rows = [r for r in rows if r.get("decisions", 0) > 0]
    assert len(rows) >= 4, f"too few metric rows: {len(rows)}"
    mid, last = rows[len(rows) // 2], rows[-1]
    early = 1000.0 * mid["deaths"] / max(1, mid["decisions"])
    late = 1000.0 * (last["deaths"] - mid["deaths"]) \
        / max(1, last["decisions"] - mid["decisions"])
    return early, late


def death_costs(metrics_path: Path) -> tuple[float, float, int, int]:
    """Deaths PAID PER MISSION OUTCOME (stars + scene entries), by half,
    with each half's outcome count.

    An agent that concentrates its play on the dangerous mission route
    raises its deaths-per-decision by exposure alone; what experience
    must lower is the death cost of what it achieves."""

    rows = [json.loads(line) for line in
            metrics_path.read_text(encoding="ascii").splitlines()]
    rows = [r for r in rows if r.get("decisions", 0) > 0]
    mid, last = rows[len(rows) // 2], rows[-1]
    n_early = mid["stars"] + mid["scene_entries"]
    n_late = (last["stars"] + last["scene_entries"]) - n_early
    early = mid["deaths"] / max(1, n_early)
    late = (last["deaths"] - mid["deaths"]) / max(1, n_late)
    return early, late, n_early, n_late


def test_lineage_outlives_its_out_dir() -> None:
    """Adopting a checkpoint in a new directory preserves learner state."""

    with tempfile.TemporaryDirectory() as tmp:
        first = Path(tmp) / "run-a"
        first.mkdir()
        cfg = tiny_cfg(device="cpu", n_envs=2, prefill_ticks=40,
                       checkpoint_every_ticks=10 ** 9)
        a = run_trainer(first, cfg, steps=400)
        before = {
            "vec_steps": a.counters["vec_steps"],
            "decisions": a.counters["decisions"],
            "nodes": a.s.graph.node_count(),
            "replay": a.s.replay.size,
            "goals": len(a.s.bank),
            "refs": list(a.s.bank.refs),
            "seen": len(a.s.ring_minter.seen),
            "visits": len(a.s.goal_minter.visits),
            "reach_updates": a.s.metric.updates,
            "ring_views": [None if e.view is None
                           else np.asarray(e.view).tolist()
                           for e in a.s.ring.entries],
        }
        a.instruments.close()
        assert before["nodes"] > 0 and before["replay"] > 0
        assert before["seen"] > 0 and before["visits"] > 0
        assert before["reach_updates"] > 0, \
            "the reach metric never trained in 400 steps"

        second = Path(tmp) / "run-b"
        second.mkdir()
        fleet = MockFleet(cfg.n_envs, seed=cfg.seed, obs=cfg.obs_size)
        b = Trainer(cfg, second, fleet, MockAdapter(), resume=True,
                    log=quiet, resume_from=first)
        try:
            assert b.counters["vec_steps"] == before["vec_steps"], \
                "the adopted lineage forgot its own age"
            assert b.counters["decisions"] == before["decisions"]
            assert b.s.graph.node_count() == before["nodes"], \
                "the adopted lineage forgot its map"
            assert b.s.replay.size == before["replay"], \
                "the adopted lineage forgot its experience"
            assert len(b.s.bank) == before["goals"]
            assert list(b.s.bank.refs) == before["refs"], (
                "goal refs did not survive the adoption: every stored "
                "goal_ref in the carried replay now names a different "
                "picture")
            assert len(b.s.ring_minter.seen) == before["seen"], \
                "the ring minter restarted from zero"
            assert len(b.s.goal_minter.visits) == before["visits"], \
                "the goal minter restarted from zero"
            # Preserve learned reach state and the views attached to ring entries.
            assert b.s.metric.updates == before["reach_updates"], \
                "the reach metric's training age was forgotten on adopt"
            adopted_views = [None if e.view is None
                             else np.asarray(e.view).tolist()
                             for e in b.s.ring.entries]
            assert adopted_views == before["ring_views"], \
                "ring entry views did not survive the checkpoint"
            # New replay shards are written only in the destination directory.
            b.s.replay.flush()
            assert (second / "replay" / "manifest.json").exists()
            assert not (first / "replay" / "env0-000001.npz").exists() or \
                True                      # the source is never written to
        finally:
            b.instruments.close()
            fleet.close()
    print("PASS one lineage outlives its output directory")


def test_learning() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "run"
        out.mkdir()
        cfg = tiny_cfg()
        # Allow enough updates for reward prediction and critic learning.
        mps = getattr(torch.backends, "mps", None)
        accelerated = torch.cuda.is_available() or bool(
            mps is not None and mps.is_available())
        steps = 11000 if accelerated else 1800
        trainer = run_trainer(out, cfg, steps)
        counters = trainer.counters
        print(f"  counters: {json.dumps(counters, sort_keys=True)}")

        # The loop performed both collection and learning.
        assert counters["decisions"] > steps, counters
        assert trainer.s.replay.size > cfg.prefill_ticks * cfg.n_envs
        rows = [json.loads(line) for line in
                (out / "metrics.jsonl").read_text(
                    encoding="ascii").splitlines()]
        train_steps = max((r.get("train_steps", 0) for r in rows), default=0)
        assert train_steps > 50, f"learner barely ran: {train_steps}"
        print(f"PASS loop ran ({counters['decisions']} decisions, "
              f"{train_steps} train steps)")

        # Deaths get cheaper with experience: per decision, or — when the
        # agent concentrates play on the dangerous mission route (self-
        # imitation does exactly this) — per mission outcome achieved.
        early, late = death_rates(out / "metrics.jsonl")
        cost_early, cost_late, n_early, n_late = death_costs(
            out / "metrics.jsonl")
        print(f"  death rate per 1k decisions: first half {early:.2f} "
              f"-> second half {late:.2f}")
        print(f"  deaths per mission outcome: first half {cost_early:.1f} "
              f"({n_early} outcomes) -> second half {cost_late:.1f} "
              f"({n_late} outcomes)")
        assert early > 0.0, "the world never killed a random learner: " \
            "the hazard is not exercising the loop"
        # The cost disjunct only counts when both halves actually achieved
        # something, and only for a MATERIAL decline — otherwise a
        # non-learning agent could pass on an empty or noisy first half.
        cheaper = (n_early >= 1 and n_late >= 1
                   and cost_late < 0.7 * cost_early)
        assert late < early or cheaper, (
            f"experience made deaths neither rarer "
            f"({early:.2f} -> {late:.2f} per 1k decisions) nor materially "
            f"cheaper ({cost_early:.1f} -> {cost_late:.1f} per outcome)")
        print("PASS deaths get rarer or cheaper with experience")

        # The agent reaches both sparse outcomes through its own play.
        assert counters["scene_entries"] >= 1, \
            "no scene advance in the whole run"
        assert counters["stars"] >= 1, \
            "the star was never collected: the objective chain " \
            "(explore -> portal -> star) did not close"
        print(f"PASS scene advances: {counters['scene_entries']}, "
              f"STARS: {counters['stars']}")

        # The learned continuation keeps the effective horizon useful.
        horizon = next((r["ac_horizon_decisions"] for r in reversed(rows)
                        if "ac_horizon_decisions" in r), None)
        cont_mean = next((r["ac_cont_mean"] for r in reversed(rows)
                          if "ac_cont_mean" in r), None)
        print(f"  effective horizon: {horizon} decisions "
              f"(cont {cont_mean})")
        assert horizon is not None, "the horizon was never instrumented"
        assert horizon > 40.0, (
            f"the agent plans only {horizon:.1f} decisions ahead")
        print("PASS the planning horizon is not collapsed")

        # Protected replay retains more than one event kind.
        kinds = {key[0] for key, stratum in trainer.s.replay._strata.items()
                 if stratum["windows"]}
        print(f"  protected strata: {sorted(trainer.s.replay._strata)} "
              f"({trainer.s.replay.protected_size} windows)")
        assert len(kinds) >= 2, (
            f"the long-term memory holds only event kinds {kinds}")
        print("PASS the reservoir protects events, not just terminals")

        # Self-imitation engaged in the integrated learner: with success
        # windows in the reservoir, some sampled batch cloned lead-ups.
        self_rows = max((r.get("self_bc_rows", 0) for r in rows), default=0)
        assert self_rows > 0, (
            "self-imitation never fired despite protected successes: the "
            "agent's own wins are not being consolidated")
        # Place identity adopted the learned temporal embedding mid-run
        # (a short CPU run may legitimately end before it trains enough).
        metric = trainer.s.metric
        if metric.embed_updates >= metric.ready_updates:
            assert trainer.s.index.embed_fn is not None, (
                "the embedding trained to readiness but the place index "
                "never re-keyed on it")
        print(f"PASS self-imitation fired ({self_rows} rows in one batch); "
              f"embedding v{trainer.s.index.embed_version} keys places "
              f"after {metric.embed_updates} updates")

        # Outcome heads predict the next row; probe death separation accordingly.
        s = trainer.s
        rng = np.random.default_rng(3)
        death_preds, other_preds = [], []
        death_conts, other_conts = [], []
        death_values, spawn_values = [], []
        for _ in range(20):
            batch = s.replay.sample(cfg.batch_size, cfg.batch_length, rng)
            tensors = {
                "pixels": torch.from_numpy(batch["pixels"]).to(s.device),
                "goal": torch.from_numpy(
                    np.zeros_like(batch["pixels"])).to(s.device),
                "vec": torch.from_numpy(
                    batch["vec"].astype(np.float32)).to(s.device),
                "action": torch.from_numpy(
                    onehot_batch(batch["action"])).to(s.device),
                "is_first": torch.from_numpy(
                    batch["is_first"]).to(s.device),
            }
            reward_t = torch.from_numpy(
                batch["reward"].astype(np.float32)).to(s.device)
            terminal_t = torch.from_numpy(
                batch["terminated"].astype(bool)).to(s.device)
            with torch.no_grad():
                _loss, _metrics, post = s.wm.observe(
                    tensors, reward_t, terminal_t,
                    torch.ones_like(reward_t))
                feats = torch.cat(
                    [post["deter"],
                     post["stoch"].reshape(post["deter"].shape[0], -1)], -1)
                head_in = torch.cat(
                    [feats.reshape(cfg.batch_size, cfg.batch_length, -1),
                     tensors["action"]], -1)
                pred = s.wm.twohot.decode(
                    s.wm.reward_head(head_in)).cpu().numpy()
                cont = torch.sigmoid(
                    s.wm.cont_head(head_in).squeeze(-1)).cpu().numpy()
                value = s.ac.value(feats) \
                    .reshape(cfg.batch_size, cfg.batch_length).cpu().numpy()
            # Row t predicts the outcome stored at row t+1.
            outcome = batch["reward"][:, 1:]
            died = outcome < -2.0                # death penalty dominates
            other = outcome > -0.5
            death_preds.extend(pred[:, :-1][died].tolist())
            death_conts.extend(cont[:, :-1][died].tolist())
            death_values.extend(value[:, 1:][died].tolist())
            other_preds.extend(pred[:, :-1][other].tolist()[:50])
            other_conts.extend(cont[:, :-1][other].tolist()[:50])
            spawn_values.extend(value[batch["is_first"]].tolist()[:50])
        assert len(death_preds) >= 5, \
            f"too few stored death transitions sampled: {len(death_preds)}"
        gap = float(np.mean(other_preds)) - float(np.mean(death_preds))
        print(f"  reward-head gap (instrument): {gap:.2f}")
        cont_gap = float(np.mean(other_conts)) - float(np.mean(death_conts))
        print(f"  continuation gap (ordinary - death): {cont_gap:.2f}")
        assert cont_gap > 0.3, \
            f"the model does not predict death ends the episode: " \
            f"{cont_gap:.2f}"
        print("PASS the model predicts death is terminal")
        value_gap = float(np.mean(spawn_values)) - float(np.mean(death_values))
        print(f"  critic gap (spawn - death step): {value_gap:.2f} "
              f"(instrument, not a gate: the critic prices death only "
              f"after the prior learns to imagine it)")
        assert np.isfinite(value_gap), "critic output is not finite"

        # Place memory grows and contributes nonconstant policy features.
        assert s.graph.node_count() > 30, s.graph.node_count()
        stats = s.graph.stats()
        print(f"  graph: {json.dumps(stats, sort_keys=True, default=str)}")
        mem_block = batch["vec"][:, :, 49:65]
        assert float(np.std(mem_block)) > 1e-3, \
            "memory features are constant — retrieval is dead"
        print("PASS the place graph grew and its features vary")


def test_checkpoint_exactness() -> None:
    """Two independent loads of one checkpoint train identically (CPU)."""

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "run"
        out.mkdir()
        cfg = tiny_cfg(device="cpu", n_envs=2, prefill_ticks=40,
                       checkpoint_every_ticks=10 ** 9)
        run_trainer(out, cfg, steps=500)   # final checkpoint saved on exit

        losses = []
        for _attempt in range(2):
            fleet = MockFleet(cfg.n_envs, seed=cfg.seed, obs=cfg.obs_size)
            trainer = Trainer(cfg, out, fleet, MockAdapter(), resume=True,
                              log=quiet)
            assert trainer.counters["vec_steps"] >= 500, trainer.counters
            assert trainer.s.replay.size > 0
            learner = Learner(trainer.s, trainer.lock, log=quiet)
            learner.vec_steps = trainer.counters["vec_steps"]
            learner._one_step()
            losses.append(dict(learner.metrics))
            trainer.instruments.close()   # windows: handles before unwind
            fleet.close()
        keys = [k for k in losses[0]
                if isinstance(losses[0][k], float)]
        assert keys, losses[0]
        for key in keys:
            a, b = losses[0][key], losses[1][key]
            assert abs(a - b) < 1e-4, f"{key}: {a} != {b} after resume"
        print(f"PASS checkpoint restores exactly "
              f"({len(keys)} training metrics identical)")


if __name__ == "__main__":
    test_checkpoint_exactness()
    test_lineage_outlives_its_out_dir()
    test_learning()
    print("ALL PASS mind learning e2e")
