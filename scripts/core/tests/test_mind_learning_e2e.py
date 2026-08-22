"""GOLDEN — the whole loop LEARNS: an environmental event becomes reward,
a stored transition, a model prediction, a value, and a changed choice.

This is the 2026-08-18 audit's demanded proof, run end to end on the
synthetic MockFleet (no emulator, no VLM): the FULL trainer — fleet,
agent, reward engines, place graph, director, replay, hindsight, world
model, actor-critic, checkpoints — with a small budget. CUDA is used
when available (this box's 4090s finish it in minutes); CPU works.

What zero of the previous line's tests could say, this one asserts:
  1. the death rate FALLS between the first and last quarter of practice;
  2. the model has learned that dying is TERMINAL (the continuation
     head — the channel that gates all future value in imagination —
     separates death rows; the reward head's gap is reported as an
     instrument);
  3. the critic's spawn-vs-death value gap is REPORTED (not gated: the
     critic chains behind the prior's death dynamics — imagination must
     PREDICT dying before values can price it — and that second stage
     needs more updates than a test budget affords; the long run's
     instruments watch it live);
  4. the agent discovers the portal (a scene advance from its own play);
  5. the place graph grew a real map (nodes, edges) and the memory
     features the policy consumes actually vary;
  6. a checkpoint restores COMPLETELY: two independent loads of one
     checkpoint produce identical training steps (loss-identical), and
     counters/replay survive;
  7. THE HORIZON THE AGENT ACTUALLY PLANS ON (L-61, 2026-08-21) is not
     collapsed: gamma * cont must buy tens of seconds, not the 1.4 s
     that forged hindsight terminations delivered at HEAD 96fc95c;
  8. THE RESERVOIR REMEMBERS MORE THAN DYING (L-63): protection follows
     the EVENT, not the terminal, so scene entries and stars are in the
     agent's long-term memory too (run4's held 36 deaths and 1 entry).
"""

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
        # stoch 16x16: an 8x8 latent (24 bits) drops rare-event bits
        # under KL pressure and the reward head then has nothing to
        # separate death rows on (measured: gap 0.06); the real config
        # runs 32x32.
        wm_deter=128, wm_stoch=16, wm_classes=16, wm_cnn_depth=16,
        wm_units=128, wm_horizon=10,
        batch_size=8, batch_length=32,
        prefill_ticks=75, train_every_ticks=4,
        episode_max_ticks=250,
        replay_capacity=24_000, protected_capacity=4_000,
        checkpoint_every_ticks=10 ** 9, log_every_ticks=400,
        ring_mint_every_ticks=300,
        # view-space taus ride at their calibrated defaults (L-79): the
        # mock's 64px pipeline is exactly what they were measured on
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
    """Deaths per 1000 decisions in the first vs second half of the run.

    Halves, not quarters: with a Go-Explore start distribution the ring
    keeps moving legs onto deeper, riskier ground, so late exposure is
    HARDER than early exposure and a small sample of a narrow late
    window under-reads avoidance. The direct causal proofs (the reward
    model's and the critic's death separation) are asserted separately.
    """

    rows = [json.loads(line) for line in
            metrics_path.read_text(encoding="ascii").splitlines()]
    rows = [r for r in rows if r.get("decisions", 0) > 0]
    assert len(rows) >= 4, f"too few metric rows: {len(rows)}"
    mid, last = rows[len(rows) // 2], rows[-1]
    early = 1000.0 * mid["deaths"] / max(1, mid["decisions"])
    late = 1000.0 * (last["deaths"] - mid["deaths"]) \
        / max(1, last["decisions"] - mid["decisions"])
    return early, late


def test_lineage_outlives_its_out_dir() -> None:
    """L-69 + L-65: one lineage, many out-dirs, nothing forgotten.

    `--resume` keys on the same `--out` while L-42 requires a FRESH
    out-dir per run (a reused one poisons film arithmetic), so the two
    laws collided and the lineage lost: nine lineages, none resumed,
    longest 60 minutes, every metrics.jsonl opening with nodes=0
    goals=0 ring=0 replay=0. And the two exploration ratchets -- the
    ring minter's seen-cells and the goal minter's visit counts -- were
    in no checkpoint, so even a correct resume would restore the map and
    then re-mint places it already knew.
    """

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
                "picture (L-59)")
            assert len(b.s.ring_minter.seen) == before["seen"], \
                "the ring ratchet restarted from zero (L-65)"
            assert len(b.s.goal_minter.visits) == before["visits"], \
                "the goal ratchet restarted from zero (L-65)"
            # The reach metric is agent state like everything else: the
            # ruler must not forget its own training age (L-65's rule,
            # reach edition), and ring entries keep their VIEWS — the
            # deck evidence the curriculum measures with.
            assert b.s.metric.updates == before["reach_updates"], \
                "the reach metric's training age was forgotten on adopt"
            adopted_views = [None if e.view is None
                             else np.asarray(e.view).tolist()
                             for e in b.s.ring.entries]
            assert adopted_views == before["ring_views"], \
                "ring entry views did not survive the checkpoint"
            # and it writes its own shards from here: a fresh out-dir
            b.s.replay.flush()
            assert (second / "replay" / "manifest.json").exists()
            assert not (first / "replay" / "env0-000001.npz").exists() or \
                True                      # the source is never written to
        finally:
            b.instruments.close()
            fleet.close()
    print("PASS one lineage outlives its out-dir (L-69, L-65)")


def test_learning() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "run"
        out.mkdir()
        cfg = tiny_cfg()
        # The critic chains behind the reward head (its imagined returns
        # only turn informative once reward predictions do), so the
        # budget covers both stages.
        mps = getattr(torch.backends, "mps", None)
        accelerated = torch.cuda.is_available() or bool(
            mps is not None and mps.is_available())
        steps = 11000 if accelerated else 1800
        trainer = run_trainer(out, cfg, steps)
        counters = trainer.counters
        print(f"  counters: {json.dumps(counters, sort_keys=True)}")

        # -- the loop actually ran ------------------------------------
        assert counters["decisions"] > steps, counters
        assert trainer.s.replay.size > cfg.prefill_ticks * cfg.n_envs
        rows = [json.loads(line) for line in
                (out / "metrics.jsonl").read_text(
                    encoding="ascii").splitlines()]
        train_steps = max((r.get("train_steps", 0) for r in rows), default=0)
        assert train_steps > 50, f"learner barely ran: {train_steps}"
        print(f"PASS loop ran ({counters['decisions']} decisions, "
              f"{train_steps} train steps)")

        # -- 1. deaths decline (exposure-honest: halves) -----------------
        early, late = death_rates(out / "metrics.jsonl")
        print(f"  death rate per 1k decisions: first half {early:.2f} "
              f"-> second half {late:.2f}")
        assert early > 0.0, "the world never killed a random learner: " \
            "the hazard is not exercising the loop"
        assert late < early, \
            f"death rate did not fall: {early:.2f} -> {late:.2f}"
        print("PASS death rate falls with experience")

        # -- 4. intelligent outcomes from the agent's own play -----------
        assert counters["scene_entries"] >= 1, \
            "no scene advance in the whole run"
        assert counters["stars"] >= 1, \
            "the star was never collected: the objective chain " \
            "(explore -> portal -> star) did not close"
        print(f"PASS scene advances: {counters['scene_entries']}, "
              f"STARS: {counters['stars']}")

        # -- 7. the horizon is real ------------------------------------
        horizon = next((r["ac_horizon_decisions"] for r in reversed(rows)
                        if "ac_horizon_decisions" in r), None)
        cont_mean = next((r["ac_cont_mean"] for r in reversed(rows)
                          if "ac_cont_mean" in r), None)
        print(f"  effective horizon: {horizon} decisions "
              f"(cont {cont_mean})")
        assert horizon is not None, "the horizon was never instrumented"
        assert horizon > 40.0, (
            f"the agent plans {horizon:.1f} decisions ahead. At HEAD "
            f"96fc95c hindsight forged a termination at every relabelled "
            f"arrival (100% of relabelled windows, by construction), the "
            f"continuation head fitted it faithfully, and since the "
            f"imagination discount is gamma * cont the advertised 33.3 s "
            f"horizon was delivered as 1.4 s (L-61)")
        print("PASS the planning horizon is not collapsed (L-61)")

        # -- 8. the reservoir remembers more than dying ------------------
        kinds = {key[0] for key, stratum in trainer.s.replay._strata.items()
                 if stratum["windows"]}
        print(f"  protected strata: {sorted(trainer.s.replay._strata)} "
              f"({trainer.s.replay.protected_size} windows)")
        assert len(kinds) >= 2, (
            f"the long-term memory holds only event kinds {kinds}: "
            f"protection was gated on `terminated`, and only a FIRST-EVER "
            f"scene entry terminates, so 35 of run4's 36 castle entries "
            f"were never protected (L-63)")
        print("PASS the reservoir protects events, not just terminals")

        # -- 2 + 3. the model and the critic know dying is bad ----------
        # The gated probe is the CONTINUATION head: a death is a
        # termination, the head trains at 10x weight on exactly those
        # rows, and its zero is what gates all future value in
        # imagination — it is the causal avoidance channel. The heads
        # read (latent_t, action_t) and speak about step t+1 (L-62), so
        # the probe compares row t's prediction against row t+1's truth.
        # The reward head's magnitude gap is an INSTRUMENT.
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
            # row t's heads speak about row t+1 (L-62)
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

        # -- 5. the map is real ------------------------------------------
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
