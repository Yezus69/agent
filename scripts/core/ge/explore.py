"""The archive explorer: return-then-explore on the native fleet.

The loop, per instance, forever:

    reset-script to the world (once)  ->  select an anchor from the
    archive  ->  LOADB restore  ->  one neutral settle decision  ->
    sticky-random babble for a rollout  ->  every decision, match the
    frame's pooled vector against the archive; a frame far from every
    cell mints a cell, and far from every ANCHOR mints an anchor
    (SAVEB + the action segment that produced it)  ->  on death or
    rollout end, report the yield and select again.

Selection prefers anchors whose expansions keep minting; an async VLM
biaser may multiply weights via yes/no binding on anchor frames.
Depth of the deepest anchor only ever grows: that curve is the
product. Everything the agent decides from is pixels; telemetry is
read for reset plumbing, validity/death guards, and EVAL fields.

Usage:
  .venv/Scripts/python.exe scripts/core/ge/explore.py --out runs/ge/<name> \
      [--envs 8] [--minutes 60] [--rollout 150] [--seed 7] \
      [--resume] [--bias-prompts scripts/core/ge/prompts/sm64.json]
Stop: create <out>/STOP.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "core"))

from PIL import Image

from rl.adapter import GameState, load_adapter
from rl.config import Config
from rl.ring2 import Ring2Sample
from sm64rl.env.actions import FactoredAction
from sm64rl.env.env_pool import ControllerState
from sm64rl.env.eval_process_factory import (
    EvalSavestateEnvironmentPool, EvalSavestateSm64ProcessFactory)
from sm64rl.env.process_factory import BootLineageLedger
from sm64rl.env.telemetry import parse_telem_v1

from ge.archive import Archive
from ge.babble import Babble
from ge.cells import CellParams, _pool

NEUTRAL = FactoredAction(stick_index=0, a=False, b=False, z=False,
                         start=False, c_index=0)
HEADS = {"stick": 25, "A": 2, "B": 2, "Z": 2, "Start": 2, "C": 5}
NEUTRAL_IDX = {"stick": 0, "A": 0, "B": 0, "Z": 0, "Start": 0, "C": 0}


def log(message: str) -> None:
    print(f"[ge {time.strftime('%H:%M:%S')}] {message}", flush=True)


class Tap:
    def __init__(self) -> None:
        self._pending: dict[int, object] = {}

    def __call__(self, instance_id: int, boot_lineage_id, payload: bytes) -> None:
        self._pending[instance_id] = parse_telem_v1(payload)

    def drain(self) -> dict[int, object]:
        pending, self._pending = self._pending, {}
        return pending


def action_from_indices(row: dict[str, int]) -> FactoredAction:
    return FactoredAction(stick_index=int(row["stick"]), a=bool(row["A"]),
                          b=bool(row["B"]), z=bool(row["Z"]),
                          start=bool(row["Start"]), c_index=int(row["C"]))


def frame_vec(frame: np.ndarray, params: CellParams) -> np.ndarray:
    gray = frame.astype(np.float32).mean(axis=2)
    return (_pool(gray, params.height, params.width).ravel() / 255.0)


def jpg_bytes(frame: np.ndarray, quality: int = 88) -> bytes:
    import io
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def obs_small(frame: np.ndarray, size: int = 96) -> np.ndarray:
    image = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB")
    return np.asarray(image.resize((size, size), Image.BILINEAR),
                      dtype=np.uint8)


def encode_jpg96(obs: np.ndarray, quality: int = 85) -> bytes:
    import io
    buf = io.BytesIO()
    Image.fromarray(obs).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class Instance:
    __slots__ = ("index", "phase", "script", "babble", "anchor_id", "segment",
                 "new_cells", "settle", "state", "rollouts", "generation",
                 "obs_log", "pos_log", "scene_log", "minted", "last_anchor_at",
                 "acted", "rollout_key", "fallback_done", "new_flags", "grace")

    def __init__(self, index: int, script, babble: Babble) -> None:
        self.index = index
        self.phase = "RESET"
        self.script = script
        self.babble = babble
        self.anchor_id = -1
        self.segment: list[list[int]] = []
        self.new_cells = 0
        self.settle = False
        self.state = GameState.invalid(n_counters=1, n_channels=3)
        self.rollouts = 0
        self.generation = None
        self.obs_log: list[bytes] = []      # obs96 JPEG per PLAY decision
        self.pos_log: list[tuple] = []      # EVAL only
        self.scene_log: list[tuple] = []    # EVAL only
        self.minted: list[int] = []         # anchor ids minted this rollout
        self.last_anchor_at = -10**9
        self.acted = False
        self.rollout_key = -1
        self.fallback_done = False
        self.new_flags: list[int] = []
        self.grace = 0


def main(argv: list[str]) -> int:
    def arg(name: str, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    out = Path(arg("--out"))
    n_envs = int(arg("--envs", 8))
    minutes = float(arg("--minutes", 60))
    rollout_len = int(arg("--rollout", 150))
    seed = int(arg("--seed", 7))
    tau = float(arg("--tau", 1.0))
    anchor_tau = float(arg("--anchor-tau", 2.5))
    anchor_gap = int(arg("--anchor-gap", 8))
    prompts_path = arg("--bias-prompts")
    # concentrate a fraction of leg starts on ONE scene's anchors,
    # weighted by VLM bias: the frontier's few drown among the many
    # (L-5) and inverse-frequency alone still hands a scarce scene's
    # mass to its own lowlands. The scene key is run config, like the
    # bias prompts; the machine stays game-blind.
    start_scene = arg("--start-scene")
    start_frac = float(arg("--start-frac", 0.5))
    resume = "--resume" in argv

    out.mkdir(parents=True, exist_ok=True)
    stop_file = out / "STOP"
    params = CellParams(16, 12, 8)
    dim = params.width * params.height
    if resume:
        archive = Archive.load(
            out / "archive",
            tau=(float(arg("--tau")) if "--tau" in argv else None),
            anchor_tau=(float(arg("--anchor-tau"))
                        if "--anchor-tau" in argv else None),
            capacity=(int(arg("--capacity")) if "--capacity" in argv
                      else None),
            max_anchors=(int(arg("--max-anchors")) if "--max-anchors" in argv
                         else None))
        log(f"archive resumed: {archive.snapshot()} "
            f"tau={archive.tau} anchor_tau={archive.anchor_tau}")
    else:
        archive = Archive(out / "archive", dim=dim, tau=tau,
                          anchor_tau=anchor_tau, params=params)
    metrics = open(out / "metrics.jsonl", "a", encoding="ascii")

    config = Config()
    adapter = load_adapter(config.game)
    masked = set(adapter.policy_action_mask.keys())
    rng = np.random.default_rng(seed)

    root = out / "env" / time.strftime("%Y%m%d-%H%M%S")
    root.mkdir(parents=True, exist_ok=True)
    factory = EvalSavestateSm64ProcessFactory(
        REPO, connect_timeout_seconds=float(config.connect_timeout_s))
    ledger = BootLineageLedger(root / "boot-lineages.jsonl")
    tap = Tap()
    pool = EvalSavestateEnvironmentPool.for_size(
        root / "instances", size=n_envs, process_factory=factory,
        lineage_factory=ledger.mint,
        receive_timeout_seconds=float(config.transport_watchdog_s),
        sealed_telemetry_callback=tap)

    hold_max = int(arg("--hold-max", 13))
    bias_weight = float(arg("--bias-weight", 2.0))
    recency_pool = int(arg("--recency-pool", 100))
    # full-deflection stick categories, from the controller spec's own
    # encoding (0 = neutral, then 1 + direction*3 + magnitude, 3 = max):
    # a traversal prior over the CONTROLLER, not over any game
    stick_full = [1 + d * 3 + 2 for d in range(8)]
    instances = []
    for i in range(n_envs):
        script = adapter.new_reset_script(config)
        script.seed = seed * 131 + i
        script.reset()
        babble = Babble(HEADS, NEUTRAL_IDX, masked,
                        np.random.default_rng(seed * 977 + i),
                        preferred={"stick": stick_full},
                        hold_max=hold_max)
        instances.append(Instance(i, script, babble))

    biaser = None
    if prompts_path:
        from ge.boxes import VoteClient
        from vlm import LlamaVLM
        from ge.biaser import FrontierBiaser
        prompts = json.loads(Path(prompts_path).read_text(encoding="utf-8"))
        biaser = FrontierBiaser(archive, VoteClient(LlamaVLM(thinking=False)),
                                prompts, votes=2, batch=24, period_s=10.0,
                                log=log)
        log(f"biaser armed with {len(prompts)} prompts")

    log(f"fleet up: {n_envs} instances -> {out}")
    pool.start()
    started = time.time()
    decisions = 0
    invalid = 0
    restarts = 0
    deaths = 0
    rollouts = 0
    peak_counter = 0              # progress counter (EVAL): stars in sm64
    last_report = time.time()
    last_save = time.time()

    traj_dir = out / "traj"
    traj_dir.mkdir(exist_ok=True)
    # resume numbering PAST existing files: a fresh counter silently
    # overwrites earlier sessions' discovery segments (found 2026-08-16
    # after a resumed block replaced r1..r660)
    existing = sorted(traj_dir.glob("r*.npz"))
    rollout_counter = [int(existing[-1].stem[1:]) + 1 if existing else 0]

    def end_rollout(inst: Instance, died: bool) -> None:
        nonlocal rollouts, deaths
        rollouts += 1
        if died:
            deaths += 1
        if inst.anchor_id >= 0:
            # the yield that counts is ANCHORS minted, not view cells
            archive.report_expansion(archive.anchors[inst.anchor_id],
                                     len(inst.minted))
        if inst.minted and inst.obs_log:
            # discovery footage: the segment that minted an anchor is a
            # (frame, action) demonstration for the cloner, and the raw
            # material for lineage videos. Rollouts that found nothing
            # new are not written anywhere.
            n = min(len(inst.obs_log), len(inst.segment))
            np.savez_compressed(
                traj_dir / f"r{inst.rollout_key:07d}.npz",
                jpgs=np.array([(encode_jpg96(o) if o is not None else b"")
                               for o in inst.obs_log[:n]], dtype=object),
                actions=np.array(inst.segment[:n], dtype=np.int8),
                pos=np.array(inst.pos_log[:n], dtype=np.float32),
                scene=np.array(inst.scene_log[:n], dtype=np.int16),
                parent=np.int64(inst.anchor_id),
                minted=np.array(inst.minted, dtype=np.int64),
                died=np.bool_(died))
        inst.rollouts += 1
        anchor = None
        if start_scene and rng.random() < start_frac:
            cands = [a for a in archive.anchors
                     if "-".join(map(str, a.scene_eval)) == start_scene]
            if cands:
                w = np.array([0.05 + a.bias for a in cands],
                             dtype=np.float64)
                w /= w.sum()
                anchor = cands[int(rng.choice(len(cands), p=w))]
        if anchor is None and rng.random() < 0.5 \
                and len(archive.anchors) > 1:
            # SCARCE SCENES GET THE STARTS (L-6): of 7,763 anchors three
            # were interior -- frontier and uniform draws alike starved
            # the scenes where progress lives. Half of all legs draw by
            # inverse scene frequency (scene ids are anchor EVAL fields;
            # the same rule the agent's leg starts already carry).
            counts: dict = {}
            for a in archive.anchors:
                key = tuple(a.scene_eval)
                counts[key] = counts.get(key, 0) + 1
            w = np.array([1.0 / counts[tuple(a.scene_eval)]
                          for a in archive.anchors], dtype=np.float64)
            w /= w.sum()
            anchor = archive.anchors[int(rng.choice(len(archive.anchors),
                                                    p=w))]
        if anchor is None:
            anchor = archive.select(rng, bias_weight=bias_weight,
                                    recency_pool=recency_pool)
        pool.restore_slot(inst.index, archive.payload(anchor))
        inst.anchor_id = anchor.anchor_id
        inst.segment = []
        inst.obs_log = []
        inst.pos_log = []
        inst.scene_log = []
        inst.minted = []
        inst.new_cells = 0
        inst.last_anchor_at = -10**9
        inst.settle = True
        inst.phase = "PLAY"
        inst.fallback_done = False
        inst.new_flags = []
        inst.grace = 0
        inst.babble.start_burst(30)
        rollout_counter[0] += 1
        inst.rollout_key = rollout_counter[0]

    try:
        while True:
            elapsed = time.time() - started
            if elapsed > minutes * 60:
                log("budget reached")
                break
            if stop_file.exists():
                log("stop file")
                break

            actions = []
            for inst in instances:
                if inst.phase == "RESET":
                    actions.append(inst.script.act(inst.state))
                elif inst.settle:
                    actions.append(NEUTRAL)
                else:
                    momentum = (len(inst.new_flags) >= 6
                                and sum(inst.new_flags[-6:]) >= 4)
                    row = inst.babble.next(momentum=momentum)
                    actions.append(action_from_indices(row))
                    inst.segment.append([row[h] for h in HEADS])
                    inst.acted = True

            controls = [ControllerState.from_factored_action(a.as_dict())
                        for a in actions]
            results = pool.step(controls)
            telem = tap.drain()
            decisions += n_envs

            # -- per-instance bookkeeping, then one batched match ------
            match_rows = []          # (inst, frame, vec)
            for inst, result in zip(instances, results):
                if result.restarted or (inst.generation is not None
                                        and result.generation != inst.generation
                                        and result.generation is not None):
                    restarts += 1
                    inst.phase = "RESET"
                    inst.generation = None
                    inst.script.reset()
                    inst.state = GameState.invalid(n_counters=1, n_channels=3)
                    inst.segment = []
                    inst.anchor_id = -1
                    inst.grace = 0
                    continue
                if result.generation is not None:
                    inst.generation = result.generation
                has_frame = result.loss_mask == 1.0 and result.pixels is not None
                parsed = telem.get(inst.index)
                if inst.acted:
                    # keep obs aligned 1:1 with the action list, blanks
                    # included, so the cloner can pair and filter; raw
                    # arrays here, JPEG only if the rollout ever commits
                    inst.acted = False
                    if has_frame:
                        inst.obs_log.append(obs_small(result.pixels))
                    else:
                        inst.obs_log.append(None)
                    state_now = (adapter.read(Ring2Sample.from_telem_v1(parsed))
                                 if (has_frame and parsed is not None)
                                 else None)
                    inst.pos_log.append(
                        tuple(state_now.position) if state_now and
                        state_now.valid else (float("nan"),) * 3)
                    inst.scene_log.append(
                        tuple(state_now.scene) if state_now and
                        state_now.valid else (-1, -1))
                if not has_frame or parsed is None:
                    invalid += 1
                    continue
                sample = Ring2Sample.from_telem_v1(parsed)
                inst.state = adapter.read(sample)
                if (inst.state.valid and inst.state.counters
                        and int(inst.state.counters[0]) > peak_counter):
                    peak_counter = int(inst.state.counters[0])
                    log(f"*** PROGRESS COUNTER UP: {peak_counter} "
                        f"(i{inst.index}, scene "
                        f"{list(inst.state.scene)}) ***")

                if inst.phase == "RESET":
                    if inst.script.done and not inst.script.failed:
                        if len(archive.anchors) == 0:
                            payload = pool.capture_slot(inst.index)
                            vec = frame_vec(result.pixels, params)
                            m = archive.match(vec[None, :])[0]
                            archive.add_anchor(
                                m["cell"], parent=-1, actions=[],
                                payload=payload,
                                frame_jpg=jpg_bytes(result.pixels),
                                pos_eval=inst.state.position,
                                scene_eval=inst.state.scene)
                            log(f"i{inst.index}: root anchor minted")
                            inst.anchor_id = 0
                            inst.segment = []
                            inst.new_cells = 0
                            rollout_counter[0] += 1
                            inst.rollout_key = rollout_counter[0]
                            inst.phase = "PLAY"
                        else:
                            end_rollout(inst, died=False)
                    elif inst.script.failed:
                        inst.script.reset()
                    continue

                if inst.settle:
                    inst.settle = False
                    continue

                # PLAY decision
                state = inst.state
                if not state.valid:
                    invalid += 1
                    continue
                if not state.alive:
                    end_rollout(inst, died=True)
                    continue
                if state.frozen or not state.in_world:
                    # TRANSITION GRACE: a scene entry (a door, a painting,
                    # a star-select screen) may read frozen/out-of-world
                    # for seconds while babble's presses drive through it.
                    # Ending instantly makes every such entry unanchorable;
                    # only a PERSISTENT exit (game over -> title) ends the
                    # leg. Menu frames are never matched or minted.
                    inst.grace += 1
                    if inst.grace > 80:
                        end_rollout(inst, died=False)
                    continue
                inst.grace = 0
                match_rows.append((inst, result.pixels,
                                   frame_vec(result.pixels, params)))
                if len(inst.segment) >= rollout_len:
                    pass  # handled after matching so the last frame counts

            if match_rows:
                vecs = np.stack([row[2] for row in match_rows])
                outcomes = archive.match(vecs)
                for (inst, frame, vec), m in zip(match_rows, outcomes):
                    inst.new_flags.append(1 if m["new"] else 0)
                    if len(inst.new_flags) > 20:
                        inst.new_flags.pop(0)
                    if m["new"]:
                        inst.new_cells += 1
                    # COMPRESSED-FRONTIER FALLBACK: view-space distance
                    # shrinks on a radial approach to a landmark (the
                    # view only zooms), so a corridor toward one can be
                    # entirely inside existing anchors' clearance while
                    # being genuinely new ground. A rollout on a fresh
                    # new-cell STREAK with no anchor yet earns one NOW --
                    # corridors flanked by absorbers (water, pits) end
                    # attempts in a few seconds, so waiting for a long
                    # segment anchors nothing.
                    if (m["new"] and not m["anchor"]
                            and not inst.minted and not inst.fallback_done
                            and len(inst.segment) >= 25
                            and sum(inst.new_flags) >= 8
                            and inst.anchor_id >= 0):
                        m = dict(m)
                        m["anchor"] = True
                        inst.fallback_done = True
                    # REVISITED-CORRIDOR REPAIR: a region whose cells were
                    # minted long ago but whose anchoring was refused by
                    # clearance is otherwise unanchorable forever. Deep in
                    # a rollout, standing on an OLD cell that is still far
                    # from every anchor earns one.
                    elif (not m["new"] and not inst.minted
                            and not inst.fallback_done
                            and len(inst.segment) >= 60
                            and m.get("anchor_gap", 0) >= 2.0
                            and inst.anchor_id >= 0):
                        m = dict(m)
                        m["new"] = True     # treat as anchorable
                        m["anchor"] = True
                        inst.fallback_done = True
                    if (m["new"] and m["anchor"] and inst.anchor_id >= 0
                            and len(inst.segment) - inst.last_anchor_at
                            >= anchor_gap):
                        payload = pool.capture_slot(inst.index)
                        anchor = archive.add_anchor(
                            m["cell"], parent=inst.anchor_id,
                            actions=list(inst.segment),
                            payload=payload, frame_jpg=jpg_bytes(frame),
                            pos_eval=inst.state.position,
                            scene_eval=inst.state.scene,
                            rollout=inst.rollout_key,
                            offset=len(inst.segment))
                        inst.minted.append(anchor.anchor_id)
                        inst.last_anchor_at = len(inst.segment)
                    if len(inst.segment) >= rollout_len:
                        end_rollout(inst, died=False)

            now = time.time()
            if now - last_report > 30:
                last_report = now
                snap = archive.snapshot()
                scenes: dict[str, int] = {}
                peak: dict[str, float] = {}
                for a in archive.anchors:
                    key = "-".join(str(v) for v in a.scene_eval)
                    scenes[key] = scenes.get(key, 0) + 1
                    if len(a.pos_eval) > 1:
                        peak[key] = max(peak.get(key, -1e9),
                                        float(a.pos_eval[1]))
                row = {
                    "wall_s": round(now - started, 1),
                    "decisions": decisions,
                    "dec_per_s": round(decisions / max(1e-9, now - started), 1),
                    **snap,
                    "rollouts": rollouts, "deaths": deaths,
                    "restarts": restarts, "invalid": invalid,
                    "anchors_by_scene_eval": scenes,
                    "peak_y_by_scene_eval": {k: round(v, 1)
                                             for k, v in peak.items()},
                    "peak_counter": peak_counter,
                    "biaser_scored": (biaser.scored if biaser else None),
                }
                metrics.write(json.dumps(row) + "\n")
                metrics.flush()
                log(f"t={row['wall_s']:.0f}s dec={decisions} "
                    f"({row['dec_per_s']}/s) cells={snap['cells']} "
                    f"anchors={snap['anchors']} depth={snap['max_depth']} "
                    f"scenes={scenes}")
                if biaser is not None and not biaser.is_alive():
                    biaser.start()
            if now - last_save > 300:
                last_save = now
                archive.save_meta()
    finally:
        if biaser is not None:
            biaser.stop_flag = True
        archive.save_meta()
        metrics.close()
        try:
            pool.close()
        except Exception as error:
            log(f"pool close: {error}")
    log(f"done: {decisions} decisions, {archive.snapshot()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
