"""Run the complete continual-learning loop.

The trainer steps the shared MindAgent, stores experience, learns the world
model and imagination policy, manages goals and savestate legs, and checkpoints
all persistent state. Optional teacher and VLM workers provide bounded
scaffolding around the same action and replay paths.
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[3]
for _entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import numpy as np                                              # noqa: E402
from torch_device import pick_device as pick_torch_device       # noqa: E402
import torch                                                    # noqa: E402

from mind.agent_loop import MindAgent                           # noqa: E402
from mind.replay import EVENT_COUNTER, EVENT_SCENE              # noqa: E402
from mind.checkpoint import (latest_checkpoint, load_checkpoint,  # noqa: E402
                             save_checkpoint)
from mind.mission import Mission                                # noqa: E402
from mind.config import (MindConfig, economy_report,            # noqa: E402
                         parse_set_args)
from mind.obs import (ACTION_DIM, POLICY_HEAD_SIZES, VEC_GOAL,  # noqa: E402
                      VEC_REWARD, goal_meta, goal_meta_hindsight)
from rl.adapter import load_adapter                             # noqa: E402
from rl.goals import (Goal, GoalBank, GoalPotential,  # noqa: E402
                      HindsightRelabeler)
from rl.reach import ReachMetric                                # noqa: E402
from rl.reward import NoveltyCounts, SceneCounts                # noqa: E402
from rl.rings import GoalMinter, RingMinter, SavestateRing      # noqa: E402
from rl.view import VIEW_DIM, PlaceIndex, view_vec              # noqa: E402
from sm64rl.env.actions import FactoredAction                   # noqa: E402

NEUTRAL = FactoredAction(stick_index=0, a=False, b=False, z=False,
                         start=False, c_index=0)
_HEAD_OFFSETS = np.cumsum([0] + list(POLICY_HEAD_SIZES))[:-1]


def _native_state_compatible(saved: dict | None,
                             current: dict | None) -> bool:
    """Whether raw SAVEB payloads are safe to restore on this fleet."""

    if saved == current:
        return True
    # Legacy checkpoints without native identity are safe only on Windows,
    # where that payload format originated.
    return saved is None and bool(
        current and str(current.get("platform", "")).startswith("win"))


#: Rows of lead-up the self-clone covers (~4 s at 10 Hz). At 24 the
#: clone rehearsed only the final shove through a door while the walk
#: that got there stayed unimprinted — and the exam is the walk. The
#: protected window holds ~48 lead rows; 40 clones most of the approach
#: while still excluding the unrelated wandering at the window's edge.
SELF_BC_SPAN = 40

#: Self-imitation clones every EXECUTED head, Z included — on the
#: agent's own rows Z is a live choice (crouch, ground pound), and a
#: Z-dependent success rehearsed without Z is not rehearsed. C stays
#: out because the mask pins it. This is the ONLY imitation channel:
#: cloning is gated by outcome, never by who held the stick — the
#: teacher's mistakes imprint nothing, its successes imprint forever.
SELF_BC_HEADS = (0, 1, 2, 3)


def self_imitation_mask(protected: np.ndarray, event_kind: np.ndarray,
                        event_row: np.ndarray, is_first: np.ndarray,
                        source: np.ndarray,
                        span: int = SELF_BC_SPAN) -> np.ndarray:
    """[B, T] rows worth cloning: the last `span` rows of lead-up inside
    a protected SUCCESS window (counter or scene entry), strictly before
    the event row, in the event's own leg segment, excluding unwritten
    crash gaps. Death windows teach the world model, never the clone."""

    batch, length = is_first.shape
    out = np.zeros((batch, length), dtype=bool)
    seg = np.cumsum(is_first.astype(np.int64), axis=1)
    steps = np.arange(length)
    for b in range(batch):
        row = int(event_row[b])
        if not protected[b] or not 1 <= row < length:
            continue
        if int(event_kind[b]) not in (EVENT_COUNTER, EVENT_SCENE):
            continue
        out[b] = ((steps < row) & (steps >= row - int(span))
                  & (seg[b] == seg[b, row]) & (source[b] != 0))
    return out


def self_imitation_weights(clone: np.ndarray, base: np.ndarray,
                           event_row: np.ndarray,
                           scene_bonus: float) -> np.ndarray:
    """Flat [B*T] clone weights: a window's rows weigh what its event
    actually PAID, normalized by the first-crossing bonus, clipped to
    [0, 1]. The reward economy already prices usefulness — the 80th
    re-crossing of a mastered door pays sqrt-decayed pennies and fades
    from the clone, while frontier crossings and counters keep cloning
    at full strength."""

    batch, length = clone.shape
    ev = np.clip(event_row, 0, length - 1).astype(np.int64)
    gain = base[np.arange(batch), ev] / max(1e-6, float(scene_bonus))
    win = np.clip(gain, 0.0, 1.0).astype(np.float32)
    return (clone.astype(np.float32) * win[:, None]).reshape(-1)


def onehot_batch(indices: np.ndarray) -> np.ndarray:
    """[..., 5] head indices -> [..., 36] f32 one-hots, vectorized."""

    flat = indices.reshape(-1, len(POLICY_HEAD_SIZES)).astype(np.int64)
    out = np.zeros((flat.shape[0], ACTION_DIM), dtype=np.float32)
    for head, offset in enumerate(_HEAD_OFFSETS):
        out[np.arange(flat.shape[0]), offset + flat[:, head]] = 1.0
    return out.reshape(indices.shape[:-1] + (ACTION_DIM,))


def pick_device(name: str = "auto") -> torch.device:
    """Choose the existing CUDA route, Apple MPS, or CPU in that order."""

    return pick_torch_device(
        name,
        prefer_cuda_name="4090",
        prefer_free_cuda=True,
    )


def build_stack(cfg: MindConfig, device, out: Path, eval_mode: bool,
                log=print) -> SimpleNamespace:
    """Every organ, wired once. Shared by the trainer and the evaluator."""

    from mind.director import Director
    from mind.placegraph import PlaceGraph
    from mind.policy import ActorCritic
    from mind.replay import SequenceReplay
    from mind.worldmodel import WorldModel

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    adapter = load_adapter(cfg.game) if cfg.game != "mock" else None
    wm = WorldModel(cfg).to(device)
    ac = ActorCritic(cfg, wm.feat_dim).to(device)
    opt_wm = torch.optim.Adam(wm.parameters(), lr=cfg.wm_lr, eps=cfg.wm_eps)
    opt_actor = torch.optim.Adam(ac.actor.parameters(), lr=cfg.ac_lr,
                                 eps=cfg.ac_eps)
    opt_critic = torch.optim.Adam(ac.critic.parameters(), lr=cfg.ac_lr,
                                  eps=cfg.ac_eps)
    # Share one visual place index across the graph, novelty, and minters.
    index = PlaceIndex(cfg.place_tau)
    graph = PlaceGraph(index, teleport_delta=cfg.view_teleport_delta,
                       speed_scale=cfg.view_speed_scale)
    bank = GoalBank(cfg.obs_size, cfg.goal_bank_capacity)
    ring = SavestateRing("mind", cfg.ring_capacity, protect_given=True)
    novelty = NoveltyCounts()
    scenes = SceneCounts()
    goal_minter = GoalMinter(bank,
                             min_separation_tau=cfg.goal_separation_tau)
    ring_minter = RingMinter(every_ticks=cfg.ring_mint_every_ticks,
                             novel_only=cfg.ring_mint_novel_only)
    director = Director(cfg=cfg, bank=bank, ring=ring,
                        goal_minter=goal_minter, ring_minter=ring_minter,
                        graph=graph, scenes=scenes, rng=rng,
                        eval_mode=eval_mode)
    # A stored window can supervise gaps up to batch_length - 1. Keeping that
    # as the saturation boundary ensures its final bin receives targets.
    metric = ReachMetric(device, horizon=max(4, cfg.batch_length - 1),
                         lr=cfg.reach_lr,
                         ready_updates=cfg.reach_ready_updates,
                         seed=cfg.seed,
                         embed_tau=(cfg.place_embed_tau
                                    if getattr(cfg, "place_embed", True)
                                    else None))
    potential = GoalPotential(metric=metric,
                              reach_scale=cfg.goal_reach_scale)
    replay = SequenceReplay(cfg.n_envs, cfg.replay_capacity, cfg.obs_size,
                            vec_dim=65,
                            protected_capacity=cfg.protected_capacity,
                            out_dir=(None if eval_mode else out),
                            seed=cfg.seed,
                            protected_window=cfg.batch_length,
                            protected_fraction=cfg.protected_fraction,
                            protected_warmup=cfg.protected_warmup)
    relabeler = HindsightRelabeler(
        cfg.n_envs, replay.capacity_per_env, channels=VIEW_DIM,
        potential=potential, bank=bank, goal_bonus=cfg.reward_goal_bonus,
        goal_tau=cfg.goal_reached_tau,
        progress_weight=cfg.reward_goal_weight,
        step_cost=cfg.reward_step_cost, clip=cfg.reward_clip,
        fraction=cfg.hindsight_fraction,
        min_separation_tau=cfg.goal_separation_tau, seed=cfg.seed)
    return SimpleNamespace(
        cfg=cfg, device=device, rng=rng, adapter=adapter, wm=wm, ac=ac,
        opt_wm=opt_wm, opt_actor=opt_actor, opt_critic=opt_critic,
        graph=graph, index=index, bank=bank, ring=ring, novelty=novelty,
        scenes=scenes, goal_minter=goal_minter, ring_minter=ring_minter,
        director=director, metric=metric, potential=potential,
        replay=replay, relabeler=relabeler)


class Instruments:
    """Thread-safe metric and event streams for a training run."""

    def __init__(self, out: Path) -> None:
        self._lock = threading.Lock()
        self._metrics = (out / "metrics.jsonl").open("a", encoding="ascii")
        self._events = (out / "events.jsonl").open("a", encoding="ascii")

    def metrics(self, row: dict) -> None:
        with self._lock:
            self._metrics.write(json.dumps(row, sort_keys=True) + "\n")
            self._metrics.flush()

    def event(self, kind: str, **fields) -> None:
        with self._lock:
            self._events.write(json.dumps(
                {"t": round(time.time(), 2), "kind": kind, **fields},
                sort_keys=True) + "\n")
            self._events.flush()

    def close(self) -> None:
        with self._lock:
            self._metrics.close()
            self._events.close()


class Learner(threading.Thread):
    """World model + actor-critic updates, paced to the actor's clock."""

    def __init__(self, stack, lock: threading.Lock, log=print) -> None:
        super().__init__(daemon=True)
        self.s = stack
        self.lock = lock            # guards replay/relabeler arrays
        self.log = log
        self.stop_flag = False
        self.pause_flag = False
        self.idle = threading.Event()
        self.idle.set()
        self.vec_steps = 0          # actor publishes; learner paces to it
        self.steps_done = 0
        self.nan_skips = 0          # rejected non-finite updates
        self.metrics: dict = {}
        self.np_rng = np.random.default_rng(stack.cfg.seed * 977 + 5)

    def target_steps(self) -> int:
        return self.vec_steps // max(1, self.s.cfg.train_every_ticks)

    def run(self) -> None:
        cfg = self.s.cfg
        prefill = cfg.prefill_ticks * cfg.n_envs
        while not self.stop_flag:
            # Clear idle before checking pause so checkpointing always waits
            # for any update that crossed this boundary.
            self.idle.clear()
            ready = (not self.pause_flag
                     and self.s.replay.size >= prefill
                     and self.steps_done < self.target_steps())
            if not ready:
                self.idle.set()
                time.sleep(0.01)
                continue
            try:
                self._one_step()
                self.steps_done += 1
            except Exception as error:
                self.log(f"learner ERROR: {error!r}")
                self.metrics["learner_error"] = repr(error)
                time.sleep(1.0)
        self.idle.set()          # a stopped learner must not stall shutdown

    def _one_step(self) -> None:
        s, cfg = self.s, self.s.cfg
        with self.lock:
            batch = s.replay.sample(cfg.batch_size, cfg.batch_length,
                                    self.np_rng)
            rewards = batch["reward"].astype(np.float32).copy()
            terminals = batch["terminated"].astype(bool).copy()
            vec = batch["vec"].astype(np.float32).copy()
            protected = np.asarray(batch.get(
                "protected", np.zeros(cfg.batch_size, dtype=bool)))
            live = ~protected
            goal_images = np.zeros_like(batch["pixels"])
            # A hindsight goal starts at the window's first step, so its age
            # follows the same progression as a goal used during collection.
            hind = np.stack([goal_meta_hindsight(t)
                             for t in range(cfg.batch_length)])
            no_goal = goal_meta(False, 0)
            if live.any():
                res = s.relabeler.relabel(
                    batch["envs"][live], batch["rows"][live],
                    batch["is_first"][live])
                rewards[live] = res["reward"]
                terminals[live] = res["terminal"]
                for j, b in enumerate(np.flatnonzero(live)):
                    row = int(res["goal_row"][j])
                    ref = int(res["goal_bank"][j])
                    if row >= 0:
                        goal_images[b] = batch["pixels"][b, row][None]
                        vec[b, :, VEC_GOAL] = hind
                    elif s.bank.get(ref) is not None:
                        goal_images[b] = s.bank.image(ref)[None]
                    else:
                        # No valid goal exists for this window.
                        vec[b, :, VEC_GOAL] = no_goal
            for b in np.flatnonzero(protected):
                ref = int(batch["goal_ref"][b, 0])
                if s.bank.get(ref) is not None:
                    goal_images[b] = s.bank.image(ref)[None]
                else:
                    # A retired reference has no goal image or metadata,
                    # and stored goal-term rewards without their goal are
                    # noise: train the window on its goal-free stream.
                    vec[b, :, VEC_GOAL] = no_goal
                    rewards[b] = batch["base"][b]
                    r = rewards[b]
                    vec[b, :, VEC_REWARD] = np.sign(r) * np.log1p(np.abs(r))
            # Keep vector reward inputs aligned with relabelled targets.
            live_idx = np.flatnonzero(live)
            if live_idx.size:
                r = rewards[live_idx]
                vec[live_idx, :, VEC_REWARD] = \
                    np.sign(r) * np.log1p(np.abs(r))
            # Train reach on the sampled live windows. Protected rows use -1
            # sentinel indices, so mask them before they reach the metric.
            reach_views = s.relabeler.view[
                batch["envs"][:, None], batch["rows"]].copy()
            reach_scenes = s.relabeler.scene[
                batch["envs"][:, None], batch["rows"]].copy()
            reach_valid = (s.relabeler.valid[
                batch["envs"][:, None], batch["rows"]]
                & live[:, None]).copy()

        is_first = batch["is_first"].copy()
        is_first[:, 0] = True
        device = s.device
        tensors = {
            "pixels": torch.from_numpy(batch["pixels"]).to(device),
            "goal": torch.from_numpy(goal_images).to(device),
            "vec": torch.from_numpy(vec).to(device),
            "action": torch.from_numpy(onehot_batch(batch["action"]))
                      .to(device),
            "is_first": torch.from_numpy(is_first).to(device),
        }
        reward_t = torch.from_numpy(rewards).to(device)
        terminal_t = torch.from_numpy(terminals).to(device)
        # Source zero marks unwritten crash-recovery gaps.
        weight = torch.from_numpy(
            (batch["source"] != 0).astype(np.float32)).to(device)
        # Unprotected rows estimate the environment's terminal prior for
        # continuation calibration.
        unbiased = torch.from_numpy(
            np.repeat((~protected).astype(np.float32)[:, None],
                      cfg.batch_length, axis=1)).to(device)

        loss, wm_metrics, post = s.wm.observe(tensors, reward_t, terminal_t,
                                              weight, unbiased=unbiased)
        # Reject non-finite losses and gradients before they can corrupt model
        # weights, and expose every skipped update in metrics.
        if not torch.isfinite(loss):
            self.nan_skips += 1
            self.metrics["learner_nan_skips"] = self.nan_skips
            self.log(f"learner: NON-FINITE LOSS skipped "
                     f"(#{self.nan_skips})")
            return
        s.opt_wm.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            s.wm.parameters(), cfg.wm_clip)
        if not torch.isfinite(grad_norm):
            self.nan_skips += 1
            self.metrics["learner_nan_skips"] = self.nan_skips
            self.log(f"learner: NON-FINITE GRADIENT skipped "
                     f"(#{self.nan_skips})")
            s.opt_wm.zero_grad(set_to_none=True)
            return
        s.opt_wm.step()
        if not torch.isfinite(post["deter"]).all():
            # Do not pass a non-finite posterior to the actor-critic.
            self.nan_skips += 1
            self.metrics["learner_nan_skips"] = self.nan_skips
            self.log(f"learner: NON-FINITE POSTERIOR, actor step "
                     f"skipped (#{self.nan_skips})")
            return

        # Self-imitation: permanently clone the approaches that earned the
        # agent's own semantic successes, teacher-driven or student-alone
        # alike. Success is the ONLY filter — there is deliberately no
        # unconditional clone of teacher steering, because imitation of
        # unfiltered rollouts imprints their mistakes; the teacher's data
        # still teaches through the world model and hindsight goals.
        # Detached posterior features keep this update confined to the actor.
        feats = torch.cat(
            [post["deter"],
             post["stoch"].reshape(post["deter"].shape[0], -1)], -1).detach()
        all_actions = torch.from_numpy(
            batch["action"].reshape(-1, 5).astype(np.int64)).to(device)
        bc_terms = []
        self_w = float(getattr(cfg, "self_bc_weight", 0.0))
        if self_w > 0.0:
            clone = self_imitation_mask(
                protected, batch["event_kind"], batch["event_row"],
                batch["is_first"], batch["source"])
            row_w = self_imitation_weights(
                clone, batch["base"], batch["event_row"],
                getattr(cfg, "reward_scene_bonus", 15.0))
            keep = row_w > 0.05
            if keep.any():
                kmask = torch.from_numpy(keep).to(device)
                bc_terms.append({"name": "self_bc", "feats": feats[kmask],
                                 "actions": all_actions[kmask],
                                 "row_weight": torch.from_numpy(
                                     row_w[keep]).to(device),
                                 "heads": SELF_BC_HEADS, "weight": self_w})

        ac_metrics = s.ac.train_step(s.wm, post, s.opt_actor, s.opt_critic,
                                     cfg, bc=bc_terms or None)

        # Train the reach metric on the same windows and report it separately.
        reach_metrics = {}
        if getattr(cfg, "reach_online", True):
            reach_metrics = s.metric.train_batch(
                reach_views, reach_scenes, is_first,
                reach_valid & (batch["source"] != 0), self.np_rng)

        merged = {f"wm_{k}": round(float(v), 5) for k, v in wm_metrics.items()}
        merged.update({f"ac_{k}": round(float(v), 5)
                       for k, v in ac_metrics.items()})
        merged.update({k: round(float(v), 5)
                       for k, v in reach_metrics.items()})
        # Actor updates measure unprompted agreement with cloned successes.
        for key in ("self_bc_loss", "self_bc_rows", "self_bc_weight_now",
                    "self_bc_agreement"):
            if f"ac_{key}" in merged:
                merged[key] = merged.pop(f"ac_{key}")
        merged["train_steps"] = self.steps_done + 1
        self.metrics = merged


class Trainer:
    def __init__(self, cfg: MindConfig, out: Path, fleet, adapter,
                 resume: bool, log=print, resume_from: Path | None = None
                 ) -> None:
        self.cfg = cfg
        self.out = out
        self.fleet = fleet
        self.log = log
        self.resume_from = Path(resume_from) if resume_from else None
        self.device = pick_device(cfg.device)
        self.s = build_stack(cfg, self.device, out, eval_mode=False, log=log)
        if adapter is not None:
            self.s.adapter = adapter
        self.instruments = Instruments(out)
        self.lock = threading.Lock()
        self.counters = {"vec_steps": 0, "decisions": 0, "legs": 0,
                         "stars": 0, "deaths": 0, "scene_entries": 0,
                         "mints": 0, "resets": 0,
                         "arrivals_verified": 0, "arrivals_rejected": 0}
        self._first_checkpoint_saved = resume   # resumed runs have one
        self.boot_anchors: dict[int, bytes] = {}
        self._mission_ckpt: Path | None = None
        self._probes_ckpt: dict | None = None
        if resume:
            self._resume()
        self.agent = MindAgent(cfg, self.s.wm, self.s.ac, self.s.graph,
                               self.s.director, self.s.adapter, self.device,
                               self.s.novelty, self.s.scenes,
                               self.s.potential, managed=True)
        self.annotator = self._build_annotator()
        self.teacher = self._build_teacher()
        self.teacher_envs = (min(int(cfg.teacher_envs), int(cfg.n_envs))
                             if self.teacher is not None else 0)
        # Arrival claims are judged against the claim-time frame before
        # they may ground anything; verdicts return via this queue so
        # every mutation stays on the control thread.
        self.judge = self._build_judge()
        self._judged: queue.Queue = queue.Queue()
        # name -> tick of its last arrival-anchor savestate (rate limit).
        self._arrival_minted: dict[str, int] = {}
        # Mission bindings persist across checkpoints and replans.
        self.mission = Mission()
        if self._mission_ckpt is not None:
            self.mission.load(self._mission_ckpt)
        if self.teacher is not None and (out / "plan.txt").exists():
            steps = self.mission.load_plan(
                (out / "plan.txt").read_text(encoding="utf-8"))
            log(f"mission: plan parsed into {steps} steps"
                + ("" if steps else
                   " — ZERO: aims, milestones, and the ladder are dark"))
        # Let the director use mission relevance and critic value.
        self.s.director.mission = self.mission
        self.s.director.value_fn = self.agent.goal_values
        # per-env leg state
        n = cfg.n_envs
        self.phase = ["RESET"] * n
        self.scripts = [self.s.adapter.new_reset_script(cfg)
                        for _ in range(n)]
        for i, script in enumerate(self.scripts):
            script.seed = cfg.seed * 131 + i
            script.reset()
        self.pending = [NEUTRAL] * n
        self.leg_t = [0] * n
        self.leg_seq = [0] * n
        self._was_stalled = [False] * n
        self._was_holding = [False] * n
        self._spawn_leg = [True] * n
        # Transfer probes: student-alone legs from the fresh-boot anchor.
        # The smoothed outcome window and leg cadence are agent state:
        # they resume, so a restart neither forgets a failing trunk nor
        # slams the spawn bias off a single post-resume probe.
        self.probing = [False] * n
        self.leg_scene_count = [0] * n
        self.probe_results: deque = deque(maxlen=20)
        self._legs_started = 0
        if self._probes_ckpt is not None:
            self.probe_results.extend(
                float(v) for v in self._probes_ckpt.get("results", []))
            self._legs_started = int(self._probes_ckpt.get(
                "legs_started", 0))
        self.last_state = [None] * n
        self.last_vlm = [0.0] * n
        # practice film: native frames, first `film_envs` envs only
        self.film_envs = (min(int(cfg.film_envs), n) if cfg.film else 0)
        self.film_counts = [0] * n
        self.film_dirs = [out / "frames" / f"e{i:02d}"
                          for i in range(self.film_envs)]
        for directory in self.film_dirs:
            directory.mkdir(parents=True, exist_ok=True)

    # -- construction helpers --------------------------------------------
    def _build_annotator(self):
        if not self.cfg.vlm_url:
            return None
        if int(self.cfg.teacher_envs) > 0 and self.cfg.game != "mock":
            # The teacher owns the VLM because annotation calls would evict its
            # drive-session KV caches.
            return None
        from mind.vlm_role import Annotator, RealBinder, load_concepts
        concepts = load_concepts(self.cfg.vlm_concepts or str(
            Path(__file__).parent / "prompts" / "sm64.json"))
        graph, director = self.s.graph, self.s.director

        def on_labels(meta, labels):
            for label in labels:
                graph.annotate(meta["node"], label)
                if meta.get("goal_ref", -1) >= 0:
                    director.annotate_goal(meta["goal_ref"], label)
            self.instruments.event("vlm_labels", env=meta["env"],
                                   labels=labels)

        return Annotator(RealBinder(self.cfg.vlm_url), concepts,
                         self.cfg.vlm_every_s, on_labels, log=self.log)

    def _build_teacher(self):
        if not self.cfg.vlm_url or int(self.cfg.teacher_envs) <= 0 \
                or self.cfg.game == "mock":
            return None
        from mind.teacher import Teacher
        prompts = self.cfg.teacher_prompts or str(
            Path(__file__).parent / "prompts" / "sm64-agent.json")
        plan_path = self.out / "plan.txt"
        return Teacher(self.cfg,
                       min(int(self.cfg.teacher_envs), int(self.cfg.n_envs)),
                       prompts, self.out, log=self.log,
                       plan_text=(plan_path.read_text(encoding="utf-8")
                                  if plan_path.exists() else None))

    def _build_judge(self):
        """The arrival judge: a stateless second look on the same VLM.

        Only taught runs need it — without a teacher there are no
        arrival claims. Its calls ride the server's spare slots, so the
        drive sessions' KV caches stay untouched."""

        if self.teacher is None:
            return None
        from mind.vlm_role import ArrivalJudge, RealBinder

        def on_verdict(meta, verdict):
            # Worker thread: never mutate trainer state here.
            self._judged.put((meta, verdict))

        # Pin the judge to the slot after the drive sessions so its
        # one-shot calls never evict their KV caches (the server needs
        # teacher_envs + 1 slots).
        return ArrivalJudge(
            RealBinder(self.cfg.vlm_url, slot_id=self.teacher_envs),
            on_verdict, log=self.log)

    def _resume(self) -> None:
        """Restore persistent state.

        `--resume` reads this output directory. `--from` adopts another run's
        checkpoint and replay while keeping the new run's outputs separate.
        """

        target = latest_checkpoint(self.out)
        replay_dir = None
        if target is None and self.resume_from is not None:
            target = latest_checkpoint(self.resume_from)
            replay_dir = self.resume_from
            if target is not None:
                self.log(f"adopting checkpoint state from {self.resume_from}")
        if target is None:
            self.log("resume requested but no checkpoint found; fresh start")
            return
        result = load_checkpoint(
            target, wm=self.s.wm, ac=self.s.ac, opt_wm=self.s.opt_wm,
            opt_actor=self.s.opt_actor, opt_critic=self.s.opt_critic,
            graph=self.s.graph,
            bank_loader=lambda d: GoalBank.load(
                d, capacity=self.cfg.goal_bank_capacity),
            ring_loader=lambda d: SavestateRing.load(
                d, self.cfg.ring_capacity),
            director=self.s.director, replay=self.s.replay,
            novelty=self.s.novelty, scenes=self.s.scenes, rng=self.s.rng,
            device=self.device, goal_minter=self.s.goal_minter,
            ring_minter=self.s.ring_minter, metric=self.s.metric,
            replay_dir=replay_dir, log=self.log)
        current_native = getattr(self.fleet, "native_identity", None)
        native_compatible = _native_state_compatible(
            result.get("native_identity"), current_native)
        if not native_compatible:
            self.log("checkpoint: foreign native savestates discarded; "
                     "learning state preserved")
            result["ring"] = None
            result["boot_anchors"] = {}
            minter = self.s.ring_minter
            minter.seen.clear()
            minter.scenes.clear()
            minter.last_mint_tick = -10 ** 9
        if result["bank"] is not None:
            self.s.bank.adopt(result["bank"])
            self.s.goal_minter.bank = self.s.bank
            self.s.director.bank = self.s.bank
            self.s.relabeler.bank = self.s.bank
        if result["ring"] is not None:
            self.s.ring.entries = result["ring"].entries
            self.s.ring.minted = result["ring"].minted
        self.counters.update(result["counters"])
        self.boot_anchors = dict(result["boot_anchors"])
        if (target / "mission.json").exists():
            self._mission_ckpt = target / "mission.json"
        if (target / "probes.json").exists():
            self._probes_ckpt = json.loads(
                (target / "probes.json").read_text(encoding="ascii"))
        if replay_dir is not None:
            # Adopted replay keeps its cursors but writes new shards into this
            # run's directory, starting at shard zero.
            self.s.replay._shards = [0] * self.cfg.n_envs
            self.s.replay._shard_spans = {e: [] for e in
                                          range(self.cfg.n_envs)}
            self.s.replay._flushed = [
                max(0, total - min(total, self.s.replay.capacity_per_env))
                for total in self.s.replay._total]
        self._rebuild_relabeler_mirror()

    def _rebuild_relabeler_mirror(self) -> None:
        """The mirror is derived state: rebuild it from loaded replay rows.

        Views are a deterministic function of stored pixels, so checkpoints do
        not need to persist a second copy of the mirror arrays.
        """

        from rl.adapter import GameState
        count = 0
        for env, slot, row in self.s.replay.iter_rows():
            live = int(row.get("source", 1)) != 0
            state = GameState(
                valid=live,     # exclude crash gaps from hindsight goals
                position=(0.0, 0.0, 0.0),
                counters=(0,),
                scene=tuple(int(v) for v in row["scene"]),
                alive=True, frozen=False, in_world=live,
                view=(view_vec(row["pixels"]) if live else None))
            self.s.relabeler.record(env, slot, state,
                                    int(row["goal_ref"]),
                                    float(row["base"]),
                                    bool(row["terminated"]))
            count += 1
        self.log(f"relabeler mirror rebuilt from {count} rows")

    # -- leg lifecycle ------------------------------------------------------
    def _start_leg(self, env: int) -> None:
        self._legs_started += 1
        every = int(getattr(self.cfg, "probe_every_legs", 0))
        probe = (every > 0 and env in self.boot_anchors
                 and self._legs_started % every == 0)
        decision = self.s.director.begin_leg(env, probe=probe)
        payload = None
        if decision["kind"] == "ring":
            payload = decision["entry"].payload
        elif env in self.boot_anchors:
            payload = self.boot_anchors[env]
        if payload is not None:
            try:
                self.fleet.restore(env, payload)
                self.phase[env] = "SETTLE"
            except Exception as error:
                # A failed or timed-out restore is one lost leg start,
                # never a lost run: play from wherever the console is
                # (a broken transport surfaces as `restarted` next step).
                self.log(f"env {env}: restore failed, playing on: "
                         f"{error!r}")
                self.instruments.event("restore_failed", env=env)
                self.phase[env] = "BEGIN"
        else:
            # No anchor yet (first leg right after reset): play from here.
            self.phase[env] = "BEGIN"
        self.agent.reset_env(env)
        self.probing[env] = probe
        self.agent.set_probe(env, probe)
        self._spawn_leg[env] = decision["kind"] != "ring"
        self.agent.set_spawn_leg(env, self._spawn_leg[env])
        self.agent.set_frontier_leg(env, bool(decision.get("frontier")))
        self.leg_scene_count[env] = 0
        self.pending[env] = NEUTRAL
        self.leg_t[env] = 0
        self.leg_seq[env] += 1
        self.counters["legs"] += 1
        if self.teacher is not None and env < self.teacher_envs:
            if probe:
                self.teacher.begin_leg(
                    env, "PRACTICE PROBE from the start position: the "
                         "student plays alone; sit this one out.")
            else:
                kind = ("the start position" if decision["kind"] == "spawn"
                        else "a saved position (may differ from your last "
                             "attempt)")
                self.teacher.begin_leg(env, f"PRACTICE RESTART from {kind} "
                                            "-- re-orient from the image.")

    def _end_leg(self, env: int, reason: str) -> None:
        record = self.agent.records[env]
        reached = bool(record and "goal" in record.components)
        goal = self.agent.goal[env]
        self.s.director.on_leg_end(env, reason, reached,
                                   goal.source if goal is not None else "")
        if self.probing[env]:
            self._score_probe(env, reason)
        self._start_leg(env)

    def _score_probe(self, env: int, reason: str) -> None:
        """Close one transfer probe and let its outcome steer practice.

        The probe's question is the exam's question: does the student
        alone cross a scene from a fresh-boot start? Failures raise the
        director's spawn bias so practice shifts onto the trunk the
        student actually fails, instead of wherever novelty points."""

        crossed = self.leg_scene_count[env] > 0
        self.probe_results.append(1.0 if crossed else 0.0)
        rate = sum(self.probe_results) / len(self.probe_results)
        boost = float(getattr(self.cfg, "probe_spawn_boost", 0.0))
        self.s.director.spawn_bias = boost * (1.0 - rate)
        self.instruments.event(
            "probe", env=env, crossed=bool(crossed), reason=str(reason),
            ticks=self.leg_t[env], scenes=self.leg_scene_count[env],
            cross_rate=round(rate, 3),
            spawn_bias=round(self.s.director.spawn_bias, 3))

    # -- the run --------------------------------------------------------------
    def run(self, minutes: float, max_vec_steps: int | None = None) -> None:
        cfg = self.cfg
        out = self.out
        stop_file = out / "STOP"
        if stop_file.exists():
            # A sentinel from a previous run must not end this one at
            # its first loop iteration, after minutes of fleet boot.
            self.log("stale STOP file removed")
            stop_file.unlink()
        report = economy_report(cfg)
        assert report["ok"], f"economy validation failed: {report}"
        (out / "config.json").write_text(
            json.dumps(cfg.to_dict(), indent=1, sort_keys=True),
            encoding="ascii")
        learner = Learner(self.s, self.lock, log=self.log)
        # Restore the learner clock so resume does not issue catch-up updates
        # against static replay.
        learner.steps_done = int(self.counters.get(
            "train_steps",
            self.counters["vec_steps"] // max(1, cfg.train_every_ticks)))
        learner.start()
        self._fps_base = self.counters["vec_steps"]
        deadline = time.time() + minutes * 60.0
        last_log = 0
        last_ckpt = 0
        t_start = time.time()
        try:
            while time.time() < deadline:
                if max_vec_steps is not None \
                        and self.counters["vec_steps"] >= max_vec_steps:
                    break
                if stop_file.exists():
                    self.log("STOP file honored")
                    break
                steps = self.fleet.step(self.pending)
                self.counters["vec_steps"] += 1
                learner.vec_steps = self.counters["vec_steps"]
                for env, result in enumerate(steps):
                    self._process(env, result)
                while True:
                    try:
                        claim, verdict = self._judged.get_nowait()
                    except queue.Empty:
                        break
                    self._apply_arrival(claim, verdict)
                if self.counters["vec_steps"] - last_log \
                        >= cfg.log_every_ticks:
                    last_log = self.counters["vec_steps"]
                    # Periodically re-key place identity on the learned
                    # temporal embedding (control thread: the act path
                    # and the graph are only ever touched here).
                    if self.s.metric.push_embedding(self.s.index):
                        self.instruments.event(
                            "place_embed",
                            version=self.s.index.embed_version,
                            places=len(self.s.index))
                    self._log_metrics(learner, t_start)
                if self.counters["vec_steps"] - last_ckpt \
                        >= cfg.checkpoint_every_ticks:
                    last_ckpt = self.counters["vec_steps"]
                    self._checkpoint(learner)
        finally:
            learner.stop_flag = True
            if self.annotator is not None:
                self.annotator.stop()
            if self.judge is not None:
                self.judge.stop()
            if self.teacher is not None:
                self.teacher.stop()
            self._checkpoint(learner, final=True)
            self._log_metrics(learner, t_start)
            self.instruments.close()
            self.fleet.close()
            self._assemble_films()
            self.log(f"run over: {json.dumps(self.counters, sort_keys=True)}")

    # -- one env's decision ---------------------------------------------------
    def _process(self, env: int, result) -> None:
        cfg = self.cfg
        if result.restarted:
            self.log(f"env {env}: fresh console; full reset")
            self.counters["resets"] += 1
            self.phase[env] = "RESET"
            self.scripts[env].reset()
            self.agent.reset_env(env)
            self.boot_anchors.pop(env, None)
            if self.teacher is not None and env < self.teacher_envs:
                # the drive thread must not keep judging the dead
                # console's frozen frame through the whole reset script
                self.teacher.begin_leg(
                    env, "The console RESTARTED; a fresh game is "
                         "booting -- wait for the next screenshot.")
            self.pending[env] = NEUTRAL
            return
        sample = result.sample
        state = self.s.adapter.read(sample) if sample.valid else None
        if state is not None:
            self.last_state[env] = state

        if self.phase[env] == "RESET":
            script = self.scripts[env]
            if script.done and not script.failed and state is not None \
                    and state.in_world:
                try:
                    self.boot_anchors[env] = self.fleet.capture(env)
                    self.instruments.event("boot_anchor", env=env)
                except Exception as error:
                    # Anchorless is playable; probes and spawn restores
                    # for this env simply wait for the next reset.
                    self.log(f"env {env}: boot-anchor capture failed: "
                             f"{error!r}")
                self._start_leg(env)
                return
            if script.failed:
                script.reset()
            probe = state if state is not None else \
                self._invalid_state()
            self.pending[env] = script.act(probe)
            return

        if self.phase[env] == "SETTLE":
            # One neutral decision after a restore; its frame seeds nothing.
            self.phase[env] = "BEGIN"
            self.pending[env] = NEUTRAL
            return

        if self.phase[env] == "BEGIN":
            if state is None or not state.in_world \
                    or result.frame is None:
                # A leg must start from a real frame so goal separation can use
                # its initial view.
                self.pending[env] = NEUTRAL
                return
            # Pass the initial frame through for goal-separation checks.
            self.agent.begin_episode(env, state, frame=result.frame)
            self.phase[env] = "PLAY"
            self.pending[env] = NEUTRAL
            return

        # PLAY
        if result.frame is None or state is None or not state.valid:
            self.pending[env] = NEUTRAL
            return
        override = None
        # A probe env is student-alone by definition: the teacher neither
        # steers it nor learns from its frames until the next leg.
        taught = (self.teacher is not None and env < self.teacher_envs
                  and not self.probing[env])
        stalled = self.s.director.stalled(env)
        if taught and stalled and not self._was_stalled[env]:
            self.teacher.note(
                env, "STUCK: Mario has failed to reach several goals in "
                     "a row from here. Get him unstuck: if he is in "
                     "water, swim to the sloped bank and climb out; "
                     "otherwise back away and take a different route "
                     "toward the plan.")
        self._was_stalled[env] = stalled
        # The carry flag is the fight's decisive moment, and the driver
        # cannot read it from a small frame: tell it exactly when to
        # throw. Teacher scaffolding only; the policy never sees it.
        holding = bool(getattr(sample, "holds_boss", False))
        if holding and not self._was_holding[env]:
            self.instruments.event("boss_grab", env=env,
                                   scene=list(state.scene))
            if taught:
                self.teacher.note(
                    env, "Mario has GRABBED the boss and is holding him! "
                         "Press GRAB again NOW to THROW him, then back "
                         "away before he explodes.")
        self._was_holding[env] = holding
        if taught:
            # The teacher steers whenever its directive is fresh; a
            # stochastic follow rate proved worse than useless — random
            # student interjections broke exactly the sustained
            # approach maneuvers portals demand. The student-alone
            # stream lives on the untaught envs and the probe legs.
            controls = self.teacher.controls(env)
            if any(v is not None for v in controls.values()):
                override = controls
        action = self.agent.act(env, result.frame, sample,
                                override=override)
        self.pending[env] = action
        record = self.agent.records[env]
        self.counters["decisions"] += 1
        self.leg_t[env] += 1
        if env < self.film_envs and \
                self.counters["vec_steps"] % max(1, cfg.film_stride) == 0:
            self._film_frame(env, result.frame)
        if taught and self.leg_t[env] % 3 == 0:
            self.teacher.submit_frame(env, result.frame.copy())

        with self.lock:
            slot = self.s.replay.add(
                env, pixels=record.pixels, goal_ref=record.goal_ref,
                vec=record.vec, action=record.action,
                reward=record.reward, base=record.base,
                terminated=record.terminated, truncated=record.truncated,
                is_first=record.is_first,
                scene=np.asarray(record.scene, dtype=np.int32),
                # Source 2 means the teacher supplied the stick choice. A
                # countdown tail on the student's stick is not a demonstration.
                source=2 if (override is not None
                             and override.get("stick") is not None)
                else 1)
            self.s.relabeler.record(env, slot, record.state,
                                    record.goal_ref, record.base,
                                    record.terminated)
            # Protect every important event, not only terminal transitions.
            # Death takes priority over a co-occurring success: a crossing
            # that killed Mario is a lesson, and self-imitation clones only
            # non-death windows — it must never rehearse a fatal approach.
            # A crossing earns protection while it is still a DISCOVERY
            # (paid, among the scene's first few entries) — or when the
            # leg played from the exam's own start configuration: the
            # spawn-to-frontier route is the transfer target, and its
            # demonstrations must keep feeding the clone long after the
            # scene itself is old news. Oscillation stays out either
            # way (unpaid crossings never protect).
            discovery = ("scene" in record.components
                         and (record.components.get("scene_entries",
                                                    0.0) <= 3.0
                              or self._spawn_leg[env]))
            kind = ("death" if "death" in record.components
                    else "counter" if "counter" in record.components
                    else "scene" if discovery else None)
            if kind is not None:
                self.s.replay.protect(env, slot, kind=kind)

        if "counter" in record.components:
            self.counters["stars"] += 1
            self.mission.observe_star()
            self.instruments.event("STAR", env=env, scene=list(record.scene))
            if taught:
                self.teacher.note(env, "Mario COLLECTED A STAR!")
        if "death" in record.components:
            self.counters["deaths"] += 1
            self.instruments.event("death", env=env,
                                   scene=list(record.scene))
            if taught:
                self.teacher.note(env, "Mario DIED.")
                self.teacher.lesson(env, "Mario died")
        # Crossing accounting keys on components, so a crossing whose
        # reason was overwritten (e.g. by a same-step death) still counts.
        if "scene_entries" in record.components:
            self.leg_scene_count[env] += 1
            self.counters["scene_entries"] += 1
            # Certification needs a first-ever discovery LAUNCHED from a
            # place bound to the current step: crossings are hard
            # evidence, but of where they happened, not of whatever step
            # the plan happens to be on. The launch is the last seconds
            # of pre-crossing views, not the transition animation's
            # final frame.
            launch = (self.agent.recent_deck(env, record.prev_scene)
                      if record.prev_scene is not None else None)
            if launch is None:
                launch = record.prev_view
            self.mission.observe_scene_entry(
                new_scene=record.components.get("scene_new") == 1.0,
                launch_view=launch,
                radius=float(self.cfg.mission_confirm_tau))
            self.instruments.event("scene", env=env,
                                   scene=list(record.scene))
            if taught:
                self.teacher.scene_entered(env)
                self.teacher.note(env, "Mario ENTERED A NEW AREA.")

        with self.lock:
            # the minters mutate the GoalBank the learner reads under
            # this same lock (bank.add shifts arrays in place).
            # record.state carries the VIEW the minters measure with;
            # record.place_key is the decision's one place assignment.
            mint = self.s.director.on_step(
                env, record.state, self.agent._prev_state[env],
                record.pixels, record, self.counters["vec_steps"],
                place_key=record.place_key,
                deck=self.agent.recent_deck(env, record.scene))
        if mint.get("mint_savestate"):
            try:
                payload = self.fleet.capture(env)
            except Exception as error:
                self.log(f"env {env}: savestate capture failed, mint "
                         f"skipped: {error!r}")
                payload = None
            if payload is not None:
                self.s.director.filed_savestate(
                    env, payload, record.state, mint["mint_savestate"],
                    self.counters["vec_steps"],
                    deck=self.agent.recent_deck(env, record.scene))
                self.counters["mints"] += 1
                self.instruments.event("mint", env=env,
                                       provenance=mint["mint_savestate"])

        if self.annotator is not None:
            now = time.monotonic()
            if now - self.last_vlm[env] >= self.cfg.vlm_every_s:
                self.last_vlm[env] = now
                self.annotator.submit(record.pixels.copy(), {
                    "env": env, "node": record.place_key,
                    "goal_ref": record.goal_ref})

        # A teacher-claimed arrival is judged against the claim-time frame
        # before it may ground anything: the driver routinely confuses
        # "visible in the distance" with "standing at".
        if taught:
            name = self.teacher.consume_arrival(env)
            if name:
                claim = {
                    "env": env, "name": name,
                    "view": record.state.view,
                    "scene": tuple(record.state.scene),
                    "place_key": record.place_key,
                    "pixels": np.array(record.pixels, copy=True),
                    "deck": self.agent.recent_deck(env, record.scene),
                    "position": tuple(record.state.position),
                    "tick": self.counters["vec_steps"],
                    "leg_seq": self.leg_seq[env],
                }
                if self.judge is not None:
                    self.judge.submit(result.frame, claim)
                else:
                    # No judge attached (tests): claims ground directly.
                    self._apply_arrival(claim, True)

        if record.terminated or record.truncated \
                or self.leg_t[env] >= cfg.episode_max_ticks:
            reason = record.reason or "cap"
            self._end_leg(env, reason)

    def _apply_arrival(self, claim: dict, verdict: bool) -> None:
        """Ground one judged arrival claim, on the control thread.

        `claim` is the claim-time snapshot. A rejected claim grounds
        nothing and teaches the driver that the screen disagreed; a
        verified one runs the full grounding: graph annotation, a
        reasoner goal when visually separated, mission binding, and the
        one-time milestone bonus (paid only into the claiming leg).
        """

        env = int(claim["env"])
        name = claim["name"]
        if not verdict:
            self.counters["arrivals_rejected"] += 1
            if self.teacher is not None and env < self.teacher_envs:
                self.teacher.note(
                    env, f"CHECK from the screen: Mario is NOT at "
                         f"'{name}' -- it is still some distance away. "
                         "Walk all the way to it before reporting "
                         "REACHED.")
            self.instruments.event("arrival_rejected", env=env, name=name,
                                   scene=list(claim["scene"]))
            return
        self.counters["arrivals_verified"] += 1
        self.s.graph.annotate(claim["place_key"], name)
        bank_index = -1
        if self.s.goal_minter.separated(claim["view"], claim["scene"]):
            goal = Goal(
                pixels=claim["pixels"],
                scene=tuple(claim["scene"]),
                source="reasoner",
                view=claim["view"],
                deck=claim["deck"],
                position=tuple(claim["position"]),
                label=name,
                tick=int(claim["tick"]))
            with self.lock:      # synchronize with learner reads
                bank_index = self.s.bank.add(goal)
            self.s.director.annotate_goal(bank_index, name)
        # Anchor practice AT the verified place: a leg that starts one
        # step from a portal will finish the entry that a long approach
        # keeps fumbling. The console has moved since the claim, but the
        # verdict is seconds old and the driver holds its heading there.
        tick = self.counters["vec_steps"]
        record = self.agent.records[env]
        if self.phase[env] == "PLAY" and record is not None and (
                bank_index >= 0 or tick - self._arrival_minted.get(
                    name, -10 ** 9) >= int(self.cfg.ring_mint_every_ticks)):
            self._arrival_minted[name] = tick
            state = record.state       # capture-time state, view attached
            try:
                payload = self.fleet.capture(env)
            except Exception as error:
                self.log(f"env {env}: arrival savestate failed: {error!r}")
                payload = None
            if payload is not None and state is not None:
                self.s.director.filed_savestate(
                    env, payload, state, "arrival", tick,
                    deck=claim["deck"])
                self.counters["mints"] += 1
                self.instruments.event("mint", env=env,
                                       provenance="arrival", name=name)
        # Require repeated confirmations of the same name, visual
        # place, and scene before language can establish a milestone.
        grounded = self.mission.ground(
            name, claim["view"], claim["scene"], bank_index,
            confirm=int(self.cfg.mission_confirm_arrivals),
            radius=float(self.cfg.mission_confirm_tau))
        if grounded is not None and grounded["first_arrival"] \
                and self.leg_seq[env] == int(claim["leg_seq"]):
            # Award the milestone once in this leg. Its inverse-square-
            # root decay keeps the full plan below one star reward. The
            # mission records payment only when the bonus actually lands,
            # so a verdict arriving after its leg ended stays claimable.
            self.agent.engines[env].add_external_bonus(
                float(self.cfg.mission_step_bonus)
                / max(1.0, float(len(self.mission.paid))) ** 0.5)
            self.mission.mark_paid(name)
        self.instruments.event(
            "grounded", env=env, name=name,
            step=(grounded or {}).get("step"),
            confirmations=(grounded or {}).get("confirmations", 0),
            milestone=bool(grounded and grounded["first_arrival"]),
            scene=list(claim["scene"]))

    # -- the practice film ------------------------------------------------
    def _film_frame(self, env: int, frame) -> None:
        """One native frame to disk. Never fails the run (a film is a
        convenience; its absence must not stop practice)."""

        try:
            from PIL import Image
            self.film_counts[env] += 1
            Image.fromarray(np.asarray(frame, dtype=np.uint8)).save(
                self.film_dirs[env] / f"f{self.film_counts[env]:06d}.jpg",
                quality=85)
        except Exception as error:
            if self.film_counts[env] <= 1:
                self.log(f"film disabled for env {env}: {error!r}")
            self.film_envs = min(self.film_envs, env)

    def _assemble_films(self) -> None:
        """Assemble frames at their real rate: 10 / film_stride fps."""

        import shutil
        import subprocess
        if not shutil.which("ffmpeg"):
            return
        for env in range(len(self.film_dirs)):
            if self.film_counts[env] == 0:
                continue
            try:
                subprocess.run(
                    ["ffmpeg", "-y", "-framerate",
                     str(round(10.0 / max(1, self.cfg.film_stride), 3)),
                     "-i", str(self.film_dirs[env] / "f%06d.jpg"),
                     "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                     str(self.out / f"practice-e{env:02d}.mp4")],
                    check=True, capture_output=True)
                self.log(f"film: practice-e{env:02d}.mp4 "
                         f"({self.film_counts[env]} frames)")
            except Exception as error:
                self.log(f"film assembly failed for env {env}: {error!r}")

    def _invalid_state(self):
        from rl.adapter import GameState
        return GameState.invalid()

    # -- instruments / checkpoints ---------------------------------------------
    def _log_metrics(self, learner: Learner, t_start: float) -> None:
        elapsed = max(1e-6, time.time() - t_start)
        row = {
            "t": round(elapsed, 1),
            "vec_steps": self.counters["vec_steps"],
            "fps": round((self.counters["vec_steps"]
                          - getattr(self, "_fps_base", 0))
                         * self.cfg.n_envs / elapsed, 1),
            "replay": self.s.replay.size,
            "nodes": self.s.graph.node_count(),
            "scenes": self.s.scenes.scenes,
            "goals": len(self.s.bank),
            "protected": self.s.replay.protected_size,
            "hindsight": self.s.relabeler.report(),
            "reach": self.s.metric.report(),
            "places": len(self.s.index),
            "act_nan": int(getattr(self.s.ac, "act_nan_count", 0)),
            "act_faults": int(getattr(self.agent, "act_fault_count", 0)),
            "ring": len(self.s.ring),
            **{k: v for k, v in self.counters.items()},
            **learner.metrics,
        }
        if self.probe_results:
            # The online transfer signal: student-alone crossings from
            # fresh-boot starts, and the practice shift they command.
            row["probe"] = {
                "legs": int(self.s.director.counters["probe_legs"]),
                "cross_rate": round(sum(self.probe_results)
                                    / len(self.probe_results), 3),
                "spawn_bias": round(self.s.director.spawn_bias, 3)}
        if self.annotator is not None:
            row["vlm"] = self.annotator.report()
        if self.teacher is not None:
            # Feed reported steps into the mission and periodically remind the
            # teacher which step is current.
            for env in range(self.teacher_envs):
                self.mission.observe_step_report(
                    self.teacher.step_report(env))
            if self.counters["vec_steps"] % max(
                    1, self.cfg.mission_status_every_ticks) \
                    < self.cfg.log_every_ticks:
                line = self.mission.status_line()
                if line:
                    for env in range(self.teacher_envs):
                        self.teacher.note(env, line)
            row["mission"] = self.mission.report()
            row["teacher"] = self.teacher.report()
        if self.judge is not None:
            row["judge"] = self.judge.report()
        self.instruments.metrics(row)
        ent = {k[len("ac_entropy_"):]: round(v, 2)
               for k, v in learner.metrics.items()
               if k.startswith("ac_entropy_")}
        teach = ""
        if self.teacher is not None:
            report = row["teacher"]
            teach = (f" tch={report['commands']}c/{report['arrivals']}a"
                     f"/{report['parse_fails']}pf")
        # Report the effective learned planning horizon explicitly.
        horizon = learner.metrics.get("ac_horizon_decisions")
        hz = f" hz={horizon:.0f}d" if horizon else ""
        nov = learner.metrics.get("ac_novelty_mean")
        nv = f" nov={nov:.3f}" if nov is not None else ""
        # Show whether the reach metric is ready to provide shaping, and
        # whether place identity keys on the learned embedding yet.
        reach = row["reach"]
        rm = (f" reach={reach['updates']}u"
              f"{'*' if reach['ready'] else ''}"
              f"{' emb' if self.s.index.embed_fn is not None else ''}")
        self.log(
            f"[mind] t={row['t']:.0f}s vec={row['vec_steps']} "
            f"fps={row['fps']} legs={row['legs']} stars={row['stars']} "
            f"deaths={row['deaths']} scenes={row['scene_entries']} "
            f"nodes={row['nodes']} goals={row['goals']} ring={row['ring']} "
            f"replay={row['replay']} prot={self.s.replay.protected_size} "
            f"train={learner.steps_done}{hz}{nv}{rm}"
            f"{teach} ent={ent if ent else '-'}")

    def _checkpoint(self, learner: Learner, final: bool = False) -> None:
        learner.pause_flag = True
        if not learner.idle.wait(timeout=60.0):
            # Serializing models mid-optimizer-step writes torn state; a
            # loud skip is recoverable, a silent corruption is not.
            self.log("checkpoint SKIPPED: learner did not go idle in 60s")
            learner.pause_flag = False
            return
        try:
            with self.lock:
                tag = f"step-{self.counters['vec_steps']:08d}" \
                    + ("-final" if final else "")
                if not self._first_checkpoint_saved:
                    self._first_checkpoint_saved = True
                    tag = "first-" + tag
                save_checkpoint(
                    self.out, tag, cfg=self.cfg, wm=self.s.wm, ac=self.s.ac,
                    opt_wm=self.s.opt_wm, opt_actor=self.s.opt_actor,
                    opt_critic=self.s.opt_critic, graph=self.s.graph,
                    bank=self.s.bank, ring=self.s.ring,
                    director=self.s.director, replay=self.s.replay,
                    novelty=self.s.novelty, scenes=self.s.scenes,
                    rng=self.s.rng, goal_minter=self.s.goal_minter,
                    ring_minter=self.s.ring_minter, metric=self.s.metric,
                    counters={**self.counters,
                              "train_steps": learner.steps_done},
                    boot_anchors=self.boot_anchors,
                    native_identity=getattr(
                        self.fleet, "native_identity", None),
                    keep=self.cfg.checkpoint_keep, log=self.log,
                    extra_files={
                        "mission.json": self.mission.to_dict(),
                        "probes.json": {
                            "results": [float(v)
                                        for v in self.probe_results],
                            "legs_started": int(self._legs_started)}})
        finally:
            learner.pause_flag = False


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="the mind's trainer")
    parser.add_argument("--out", required=True)
    parser.add_argument("--minutes", type=float, default=30.0)
    parser.add_argument("--envs", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--from", dest="resume_from", default=None,
                        help="adopt another run's checkpoint + replay "
                             "while writing to this fresh out-dir")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--film", action="store_true")
    parser.add_argument("--show-window", action="store_true",
                        help="show native instance 0 for an observed test run")
    args, rest = parser.parse_known_args(argv)
    if args.mock and args.show_window:
        parser.error("--show-window requires the native game")
    overrides = parse_set_args(rest)
    if args.envs is not None:
        overrides["n_envs"] = args.envs
    if args.film:
        overrides["film"] = True
    if args.mock:
        overrides["game"] = "mock"
    cfg = MindConfig.from_overrides(overrides)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        with (out / "run.log").open("a", encoding="ascii",
                                    errors="replace") as fh:
            fh.write(line + "\n")

    if args.mock:
        from mind.mockworld import MockAdapter, MockFleet
        fleet = MockFleet(cfg.n_envs, seed=cfg.seed, obs=cfg.obs_size)
        adapter = MockAdapter()
    else:
        from mind.fleet import Sm64Fleet
        fleet = Sm64Fleet(out, cfg.n_envs, cfg.connect_timeout_s,
                          cfg.transport_watchdog_s,
                          show_window=args.show_window, log=log)
        adapter = load_adapter(cfg.game)
    trainer = Trainer(cfg, out, fleet, adapter,
                      resume=args.resume or bool(args.resume_from), log=log,
                      resume_from=args.resume_from)
    trainer.run(args.minutes)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
