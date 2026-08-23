"""THE WHOLE LOOP: act, remember, imagine, learn, bank, persist.

One process runs: an actor loop stepping the fleet at its natural ~10 Hz
(the agent acts through mind.agent_loop.MindAgent — the same object
evaluation runs), a learner thread training the world model and the
imagination actor-critic from sequence replay with hindsight relabelling,
a Director choosing goals and leg starts (Go-Explore savestates: the
scaffolding SEARCHES, the agent LEARNS — and everything the scaffolding
finds reaches the agent only through experience it actually lives), an
optional bounded VLM annotator, and full continual-learning checkpoints.

Leg lifecycle per env: RESET (the adapter's script; plumbing) ->
capture the boot anchor -> PLAY legs. A leg ends on the engine's
terminal (death, star, first scene entry), truncation, or the tick cap;
the next leg restores a ring savestate or the boot anchor
(cfg.spawn_start_fraction — L-54: practice what the bar measures), with
the one-decision settle discipline and a zeroed belief (a teleport has
no history). Reset-script and settle decisions NEVER enter replay: the
replay holds only the policy's own choices (L-21).

Instruments live in their own columns (L-30): a metrics.jsonl row and a
console line every log_every_ticks vec-steps, entropy per head included,
plus an events.jsonl for the moments that matter (stars, new scenes,
deaths, mints, goal switches). <out>/STOP stops the run cleanly.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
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
from mind.checkpoint import (latest_checkpoint, load_checkpoint,  # noqa: E402
                             save_checkpoint)
from mind.mission import Mission                                # noqa: E402
from mind.config import MindConfig, economy_report              # noqa: E402
from mind.obs import (ACTION_DIM, POLICY_HEAD_SIZES, VEC_GOAL,  # noqa: E402
                      VEC_REWARD, goal_meta, goal_meta_hindsight)
from rl.adapter import load_adapter                             # noqa: E402
from rl.config import parse_set_args                            # noqa: E402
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

#: THE HEADS THE TEACHER ACTUALLY CHOOSES (L-60). `Teacher.controls`
#: drives stick, A and B together whenever a directive is fresh; Z is
#: FORCED to 0 by the act path under any steering and C is mask-pinned,
#: so cloning those two heads off a "demonstration" teaches the student
#: a constant the teacher never decided. Measured at HEAD 96fc95c across
#: 77,147 teacher-steered rows: Z pressed 0.00% of the time, and the
#: resulting policy pressed B on 0.07% of states at a single argmax on
#: 100% of them, pinned within 18% of the hard unimix floor.
TEACHER_HEADS = (0, 1, 2)

#: L-78 -- DRIVEN IS NOT THE SAME AS INFORMATIVE, AND THE DIFFERENCE IS
#: MEASURABLE. L-60 masked the clone to the heads the teacher DRIVES,
#: by assumption. run8 measured the consequence: B is nominally driven
#: and the teacher presses it on ~0.01% of steered rows, so cloning it
#: is not teaching a policy, it is teaching "never press this" with a
#: weight (bc 0.3) that buries the L-77 anchor (3e-4). Over an hour B
#: sat at 0.060 nats against a floor of 0.0315 WITH the anchor, while Z
#: -- identical in every way except that it is NOT cloned -- recovered
#: to 0.294. B is the GRAB the first star's boss requires.
#: A head is therefore cloned only while the teacher's own choices on
#: it carry at least this much entropy, in nats, IN THIS BATCH.
#: Degenerate heads drop out automatically and rejoin the moment the
#: teacher starts using them, so nothing is hard-coded about which
#: button matters -- which is the whole point of L-60 done by
#: measurement instead of by assumption.
BC_MIN_TEACHER_ENTROPY = 0.05


def _native_state_compatible(saved: dict | None,
                             current: dict | None) -> bool:
    """Whether raw SAVEB payloads are safe to restore on this fleet."""

    if saved == current:
        return True
    # Every pre-identity real checkpoint in this lineage came from the
    # original Windows build. Preserve its local resume behavior, but never
    # feed those untyped bytes to a future non-Windows native build.
    return saved is None and bool(
        current and str(current.get("platform", "")).startswith("win"))


def _teacher_entropy(actions, size: int) -> float:
    """Entropy (nats) of the teacher's own choices on one head, over
    the rows in this batch. A head it never varies carries no policy
    to clone (L-78)."""

    counts = torch.bincount(actions, minlength=int(size)).float()
    probs = counts / counts.sum().clamp(min=1.0)
    return float(-(probs * (probs + 1e-12).log()).sum())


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
    # THE PIXEL STATE SPACE (L-79): one shared place index keys the map,
    # the novelty counts and the minters; the reach metric is the ruler
    # goal shaping speaks in. Coordinates key nothing.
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
    # horizon = batch_length - 1: the largest gap one stored window can
    # supply. At batch_length exactly, the ">= horizon" saturation bin
    # could never receive a target and cross-entropy would drive its
    # probability to zero — the promised saturation would instead
    # UNDER-read beyond-horizon distances (review, 2026-08-22).
    metric = ReachMetric(device, horizon=max(4, cfg.batch_length - 1),
                         lr=cfg.reach_lr,
                         ready_updates=cfg.reach_ready_updates,
                         seed=cfg.seed)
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
    """The run's eyes (L-30): their own columns, never blind, threadsafe."""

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
        self.nan_skips = 0          # the NaN fuse's own column (L-30)
        self.metrics: dict = {}
        self.np_rng = np.random.default_rng(stack.cfg.seed * 977 + 5)

    def target_steps(self) -> int:
        return self.vec_steps // max(1, self.s.cfg.train_every_ticks)

    def run(self) -> None:
        cfg = self.s.cfg
        prefill = cfg.prefill_ticks * cfg.n_envs
        while not self.stop_flag:
            # idle is cleared BEFORE the pause check: cleared-then-check
            # means a pause set after the check finds idle already
            # down and _checkpoint's wait blocks until this step ends.
            # The old order (check, then clear) left a window in which
            # the checkpoint could serialize models mid-optimizer-step
            # (review, 2026-08-22).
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
            except Exception as error:            # instrument, never die blind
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
            # L-71: a relabelled window's goal is assigned at its FIRST
            # step, so its age rises exactly the way an acted goal's
            # does (it was pinned to 0 in training and rose in the wild
            # -- one of three channels that told the model which
            # distribution it was in), and its SOURCE is not encoded.
            hind = np.stack([goal_meta_hindsight(t)
                             for t in range(cfg.batch_length)])
            no_goal = goal_meta(False, "", 0)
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
                        # No honest goal in this window (L-70): train the
                        # NO-GOAL distribution, which is exactly what a
                        # fresh boot with an empty bank looks like.
                        vec[b, :, VEC_GOAL] = no_goal
            for b in np.flatnonzero(protected):
                ref = int(batch["goal_ref"][b, 0])
                if s.bank.get(ref) is not None:
                    goal_images[b] = s.bank.image(ref)[None]
                else:
                    # A retired ref is a black frame (L-59); the vector
                    # must not keep claiming a goal the model cannot see.
                    vec[b, :, VEC_GOAL] = no_goal
            # the contract's reward channel must tell the story the
            # heads train on: relabelled windows carry relabelled
            # rewards in vec too (review finding — the observation said
            # one series while the targets said another)
            live_idx = np.flatnonzero(live)
            if live_idx.size:
                r = rewards[live_idx]
                vec[live_idx, :, VEC_REWARD] = \
                    np.sign(r) * np.log1p(np.abs(r))
            # THE REACH METRIC'S FOOD (L-79): the same sampled windows,
            # read out of the relabeler's view mirror under the same
            # lock. LIVE ROWS ONLY: protected reservoir elements carry
            # envs=-1 / rows=-1 sentinels, and numpy's negative fancy
            # indexing silently wraps them to the LAST env's LAST slot
            # — T identical copies of one arbitrary view, which would
            # teach the metric that a view is tens of decisions from
            # itself (caught by the 2026-08-22 adversarial review with
            # a reproduction; invisible to any test shorter than a
            # ring lap).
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
        # source 0 = never-written gap rows (crash recovery); masked (L-42)
        weight = torch.from_numpy(
            (batch["source"] != 0).astype(np.float32)).to(device)
        # L-72: rows the protected reservoir did NOT over-sample are the
        # only honest estimate of the WORLD's terminal rate, and the gap
        # between that and the batch's rate is what the continuation
        # head must be calibrated against before it becomes a discount.
        unbiased = torch.from_numpy(
            np.repeat((~protected).astype(np.float32)[:, None],
                      cfg.batch_length, axis=1)).to(device)

        loss, wm_metrics, post = s.wm.observe(tensors, reward_t, terminal_t,
                                              weight, unbiased=unbiased)
        # THE NaN FUSE (run9-smoke1, 2026-08-22): one MPS command-buffer
        # fault under full GPU load poisoned enc_conv.0.weight and the
        # run died at act time 200 steps later. A non-finite loss or
        # gradient SKIPS the optimizer step — one bad op costs one
        # batch, never the weights — and the skip counter is the
        # instrument (a climbing counter = real divergence, stop the
        # run; L-30: never die blind).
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
            # a poisoned posterior must not reach the actor-critic
            self.nan_skips += 1
            self.metrics["learner_nan_skips"] = self.nan_skips
            self.log(f"learner: NON-FINITE POSTERIOR, actor step "
                     f"skipped (#{self.nan_skips})")
            return

        # BC prior on teacher rows (audit item 3's allowance): a small
        # CE toward what Gemma's hands CHOSE, on posterior feats
        # (detached — only the actor moves), masked to the heads she
        # actually drove (L-60) and carried as a TERM OF THE ACTOR LOSS
        # so one clip and one Adam step govern both objectives. The
        # critic and imagination remain the objective; this is a head
        # start, not supervision.
        half_life = max(1, int(getattr(cfg, "bc_half_life", 2000)))
        bc_weight = float(getattr(cfg, "bc_weight", 0.0)) \
            * 0.5 ** (self.steps_done / half_life)
        taught = batch["source"] == 2
        bc = None
        if bc_weight > 1e-4 and taught.any():
            feats = torch.cat(
                [post["deter"],
                 post["stoch"].reshape(post["deter"].shape[0], -1)], -1)
            mask = torch.from_numpy(taught.reshape(-1)).to(device)
            actions = torch.from_numpy(
                batch["action"].reshape(-1, 5).astype(np.int64)
            ).to(device)[mask]
            heads = tuple(
                head for head in TEACHER_HEADS
                if _teacher_entropy(actions[:, head],
                                    POLICY_HEAD_SIZES[head])
                >= BC_MIN_TEACHER_ENTROPY)                    # L-78
            bc = {"feats": feats[mask].detach(), "actions": actions,
                  "heads": heads, "weight": bc_weight} if heads else None

        ac_metrics = s.ac.train_step(s.wm, post, s.opt_actor, s.opt_critic,
                                     cfg, bc=bc)
        if bc is not None:
            ac_metrics["bc_heads"] = len(bc["heads"])

        # THE REACH METRIC trains beside the world model, on the same
        # windows (rl.reach): the temporal ruler goal shaping speaks in.
        # Its own columns (L-30) — reach_loss, reach_updates — so a dead
        # metric is visible, not silent flatness in the shaping term.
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
        # The graduation signal (does the student pick the teacher's
        # stick unprompted?) is measured inside the actor update.
        for key in ("bc_loss", "bc_rows", "bc_weight_now", "bc_agreement"):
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
                         "mints": 0, "resets": 0}
        self._first_checkpoint_saved = resume   # resumed runs have one
        self.boot_anchors: dict[int, bytes] = {}
        self._mission_ckpt: Path | None = None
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
        self.follow_p = 1.0                  # teacher drives until earned
        self.follow_rng = np.random.default_rng(cfg.seed * 31 + 7)
        # THE MISSION: the reasoner's plan as grounded, persistent agent
        # state. Bindings survive resumes AND replans (token-merge).
        self.mission = Mission()
        if self._mission_ckpt is not None:
            self.mission.load(self._mission_ckpt)
        if self.teacher is not None and (out / "plan.txt").exists():
            self.mission.load_plan(
                (out / "plan.txt").read_text(encoding="utf-8"))
        # THE FUSION HOOKS: the director aims at the mission and asks
        # the critic to price candidate goals from the live belief.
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
            # The teacher owns the VLM: unpinned bind calls would evict
            # the drive sessions' slot KV caches (L-34's whole value).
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
            REPO / "scripts" / "core" / "ge" / "prompts" / "sm64-agent.json")
        return Teacher(self.cfg,
                       min(int(self.cfg.teacher_envs), int(self.cfg.n_envs)),
                       prompts, self.out, log=self.log)

    def _resume(self) -> None:
        """Restore the lineage. `--resume` reads THIS out-dir; `--from`
        adopts another run's checkpoint and replay into this fresh one.

        The second door exists because two laws collided and the lineage
        lost: L-42 says out-dirs are fresh per run (a reused one poisons
        film arithmetic), and continual learning says the agent's whole
        state must carry across. Nine lineages, none resumed, longest 60
        minutes -- "learns over time" is a claim about LIFETIME, and the
        protocol guaranteed it never happened.
        """

        target = latest_checkpoint(self.out)
        replay_dir = None
        if target is None and self.resume_from is not None:
            target = latest_checkpoint(self.resume_from)
            replay_dir = self.resume_from
            if target is not None:
                self.log(f"adopting lineage from {self.resume_from}")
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
        if replay_dir is not None:
            # An adopted lineage writes its own shards from here on: the
            # cursors keep counting, the shard files start at 0 in the
            # NEW dir, and the first flush persists everything the ring
            # currently holds.
            self.s.replay._shards = [0] * self.cfg.n_envs
            self.s.replay._flushed = [
                max(0, total - min(total, self.s.replay.capacity_per_env))
                for total in self.s.replay._total]
        self._rebuild_relabeler_mirror()

    def _rebuild_relabeler_mirror(self) -> None:
        """The mirror is derived state: rebuild it from loaded replay rows.

        The view state is a FIXED function of the stored pixels
        (rl.view.view_vec), so the mirror is reconstructable exactly
        from what the replay already persists; a checkpoint never ships
        the same arrays twice, and the replay's stored telemetry
        position is not consulted (L-79: it is record material).
        """

        from rl.adapter import GameState
        count = 0
        for env, slot, row in self.s.replay.iter_rows():
            live = int(row.get("source", 1)) != 0
            state = GameState(
                valid=live,     # crash-gap rows must not become
                                # hindsight goals at the origin (review)
                position=tuple(float(v) for v in row["position"]),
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
        decision = self.s.director.begin_leg(env)
        payload = None
        if decision["kind"] == "ring":
            payload = decision["entry"].payload
        elif env in self.boot_anchors:
            payload = self.boot_anchors[env]
        if payload is not None:
            self.fleet.restore(env, payload)
            self.phase[env] = "SETTLE"
        else:
            # No anchor yet (first leg right after reset): play from here.
            self.phase[env] = "BEGIN"
        self.agent.reset_env(env)
        self.pending[env] = NEUTRAL
        self.leg_t[env] = 0
        self.counters["legs"] += 1
        if self.teacher is not None and env < self.teacher_envs:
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
        self._start_leg(env)

    # -- the run --------------------------------------------------------------
    def run(self, minutes: float, max_vec_steps: int | None = None) -> None:
        cfg = self.cfg
        out = self.out
        stop_file = out / "STOP"
        report = economy_report(cfg)
        assert report["ok"], f"economy audit failed: {report}"
        (out / "config.json").write_text(
            json.dumps(cfg.to_dict(), indent=1, sort_keys=True),
            encoding="ascii")
        learner = Learner(self.s, self.lock, log=self.log)
        # a resumed run must not grind vec_steps/8 catch-up updates on
        # a static replay (review finding): restore the learner's clock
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
                if self.counters["vec_steps"] - last_log \
                        >= cfg.log_every_ticks:
                    last_log = self.counters["vec_steps"]
                    self._log_metrics(learner, t_start)
                if self.counters["vec_steps"] - last_ckpt \
                        >= cfg.checkpoint_every_ticks:
                    last_ckpt = self.counters["vec_steps"]
                    self._checkpoint(learner)
        finally:
            learner.stop_flag = True
            if self.annotator is not None:
                self.annotator.stop()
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
                self.boot_anchors[env] = self.fleet.capture(env)
                self.instruments.event("boot_anchor", env=env)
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
                # A frameless tick cannot start a leg: the leg-start
                # state must carry its VIEW (a viewless start would
                # disarm L-58's refusal exactly where run1 measured the
                # arrival farm). L-42: wait, masked, for a real frame.
                self.pending[env] = NEUTRAL
                return
            # The frame rides along so the leg-start state carries its
            # VIEW: L-58's refusal of a goal under the agent's feet is
            # judged on it (agent_loop.begin_episode).
            self.agent.begin_episode(env, state, frame=result.frame)
            self.phase[env] = "PLAY"
            self.pending[env] = NEUTRAL
            return

        # PLAY
        if result.frame is None or state is None or not state.valid:
            self.pending[env] = NEUTRAL          # frozen instrument (L-42)
            return
        override = None
        taught = self.teacher is not None and env < self.teacher_envs
        if taught and float(self.follow_rng.random()) < self.follow_p:
            # THE GRADUATION GATE: as the student's own policy starts
            # choosing the teacher's actions unprompted (bc_agreement,
            # measured by the learner), the wheel transfers — the
            # student drives with the teacher watching, its mistakes
            # drawing corrective directives (real DAgger). The coin is
            # rolled BEFORE controls(): controls() consumes jump/grab/
            # follow countdowns, and a rejected roll must pause a chain,
            # never burn it (adversarial review: at follow_p 0.5 the
            # press-release jump lost two of three presses).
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
                position=np.asarray(record.position, dtype=np.float32),
                scene=np.asarray(record.scene, dtype=np.int32),
                # source 2 = the teacher STEERED (stick override): only
                # those rows are demonstrations for BC/agreement — a
                # countdown tail on the student's own stick is not one
                source=2 if (override is not None
                             and override.get("stick") is not None)
                else 1)
            self.s.relabeler.record(env, slot, record.state,
                                    record.goal_ref, record.base,
                                    record.terminated)
            # L-63: PROTECTION IS ABOUT THE EVENT, NOT THE TERMINAL.
            # Only a FIRST-EVER scene entry terminates, so 35 of run4's
            # 36 castle entries — the most valuable events in this
            # program's history — were never protected, and the whole
            # long-term memory of what worked held 36 deaths against
            # exactly 1 scene entry.
            kind = ("counter" if "counter" in record.components
                    else "scene" if "scene" in record.components
                    else "death" if "death" in record.components else None)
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
                self.teacher.lesson(env, "Mario died")   # L-35 digest
        if record.reason == "scene_advance":
            self.counters["scene_entries"] += 1
            self.mission.observe_scene_entry()
            self.instruments.event("scene", env=env,
                                   scene=list(record.scene))
            if taught:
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
            payload = self.fleet.capture(env)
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

        # GROUNDING: a teacher-confirmed arrival at a NAMED place enters
        # the agent's own organs — the node is annotated and the place
        # is banked as a named REASONER goal (scarce-protected in the
        # bank; the director's ledger prices what the name delivers).
        # Gemma's semantics become the agent's map and outlive her.
        if taught:
            name = self.teacher.consume_arrival(env)
            if name:
                self.s.graph.annotate(record.place_key, name)
                bank_index = -1
                if self.s.goal_minter.separated(record.state.view,
                                                record.state.scene):
                    goal = Goal(
                        pixels=np.array(record.pixels, copy=True),
                        scene=tuple(record.state.scene),
                        source="reasoner",
                        view=record.state.view,
                        deck=self.agent.recent_deck(env, record.scene),
                        position=tuple(record.state.position),
                        label=name,
                        tick=self.counters["vec_steps"])
                    with self.lock:      # bank writes vs learner reads
                        bank_index = self.s.bank.add(goal)
                    self.s.director.annotate_goal(bank_index, name)
                # L-64: LANGUAGE MAY PROPOSE PROGRESS; IT CANNOT
                # CERTIFY IT. At HEAD 96fc95c every one of the six
                # milestone payments (+60 total, more than a star is
                # worth) fired on a single token-set match with no
                # scene, place or repetition check — all six outdoors,
                # 659 seconds before the agent first entered the
                # castle. A milestone needs the SAME name confirmed at
                # the SAME place (a VIEW match now — L-79), in the same
                # scene, `mission_confirm_arrivals` separate times.
                grounded = self.mission.ground(
                    name, record.state.view, record.state.scene,
                    bank_index,
                    confirm=int(self.cfg.mission_confirm_arrivals),
                    radius=float(self.cfg.mission_confirm_tau))
                leg_ending = (record.terminated or record.truncated
                              or self.leg_t[env] >=
                              self.cfg.episode_max_ticks)
                if grounded is not None and grounded["first_arrival"] \
                        and not leg_ending:
                    # the milestone: a named place the agent has now
                    # stood at repeatedly, paid ONCE ever and decayed
                    # 1/sqrt(k) so a whole plan's milestones cannot
                    # out-earn one star (economy_report asserts it).
                    # Paid into THIS leg (a bonus must never cross into
                    # the next leg's first step at an unrelated
                    # position; review finding).
                    self.agent.engines[env].external_bonus += (
                        float(self.cfg.mission_step_bonus)
                        / max(1.0, float(len(self.mission.paid))) ** 0.5)
                self.instruments.event(
                    "grounded", env=env, name=name,
                    step=(grounded or {}).get("step"),
                    confirmations=(grounded or {}).get("confirmations", 0),
                    milestone=bool(grounded
                                   and grounded["first_arrival"]),
                    scene=list(record.scene))

        if record.terminated or record.truncated \
                or self.leg_t[env] >= cfg.episode_max_ticks:
            reason = record.reason or "cap"
            self._end_leg(env, reason)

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
        """TRUE-SPEED assembly (L-42's sibling): frames are saved every
        film_stride decisions of a 10 Hz world, so the rate is
        10/film_stride or the film plays stride-times fast."""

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
        if self.annotator is not None:
            row["vlm"] = self.annotator.report()
        if self.teacher is not None:
            # the driver's own STEP claims feed the mission's aim, and
            # every so often the STATUS reminds it which step is live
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
            agreement = learner.metrics.get("bc_agreement")
            if agreement is not None:
                # Wheel transfer: full override below 50% agreement,
                # annealing to 0.5 as the student earns it. Floor 0.5:
                # the teacher never fully lets go inside a run — the
                # student's solo practice lives on the untaught envs.
                self.follow_p = float(np.clip(1.5 - float(agreement),
                                              0.5, 1.0))
            row["teacher"] = self.teacher.report()
            row["follow_p"] = round(self.follow_p, 3)
        self.instruments.metrics(row)
        ent = {k[len("ac_entropy_"):]: round(v, 2)
               for k, v in learner.metrics.items()
               if k.startswith("ac_entropy_")}
        teach = ""
        if self.teacher is not None:
            report = row["teacher"]
            teach = (f" tch={report['commands']}c/{report['arrivals']}a"
                     f"/{report['parse_fails']}pf")
        # THE HORIZON, IN ITS OWN COLUMN (L-30 + L-61): gamma is a
        # config constant and cont is a learned output, and nothing ever
        # multiplied them — so a 33.3 s advertised horizon delivered as
        # 1.4 s was invisible in every log this program has written.
        horizon = learner.metrics.get("ac_horizon_decisions")
        hz = f" hz={horizon:.0f}d" if horizon else ""
        nov = learner.metrics.get("ac_novelty_mean")
        nv = f" nov={nov:.3f}" if nov is not None else ""
        # THE RULER'S OWN COLUMN (L-30): shaping is only live once the
        # reach metric is ready; a run must be able to say so at a
        # glance rather than read flat shaping as flat progress.
        reach = row["reach"]
        rm = (f" reach={reach['updates']}u"
              f"{'*' if reach['ready'] else ''}")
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
                target = save_checkpoint(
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
                    extra_files={"mission.json": self.mission.to_dict()})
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
                             "into this fresh out-dir (one lineage, "
                             "many out-dirs; L-42 stays honored)")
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
