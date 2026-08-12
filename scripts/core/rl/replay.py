"""Replay a LOGGED trajectory back into a live emulator.

THE PROBLEM THIS EXISTS FOR. Every goal the goal-conditioned stack has
ever been given was a place the agent had already stood -- that is what
a goal minted from experience, or bound to one of the agent's own
frames, IS. So the whole apparatus was a very good mechanism for going
back to where it had been, and the 2026-08-12 A/B measured exactly that:
46 goal arrivals, 0 scene advances. Nothing in the design supplied a
goal at a place the agent had NEVER been.

A logged control sequence does. The pre-v3 corpora record
`(stick_x, stick_y, buttons)` for every decision from POWER-ON, and the
boot-lineage ledger beside them records the UUID the native seed was
derived from. Feed the one back through a process booted with the other
and the emulator retraces the trajectory -- IF it is deterministic,
which is what `--probe` measures and nothing here assumes. Then SAVEB at
any tick is a start state, and the frame at that tick is a GOAL PICTURE,
anywhere a logged trajectory ever went.

WHAT THIS IS AND IS NOT. It is an ACCELERANT with the same disclosure
discipline as a seeded portal: it needs a corpus, so on a new game it is
EMPTY, and the cold-start path is unchanged (hindsight over a long run
is the only cold-start-legal source of a distant goal). Every record it
mints carries its corpus and its provenance, and NO CAPABILITY CLAIM MAY
CREDIT ONE. A replayed state is training data (ring 2/3), never
competence.

GAME-AGNOSTIC. This module knows: a corpus is a directory of logged
runs; the adapter declares how one logged row becomes a `GameState`
(`history_fields` / `history_state`); the substrate replays native
controller triples. It contains no game name, no route and no waypoint.

  .venv/Scripts/python.exe scripts/core/rl/replay.py probe \
      --corpus runs/phase2/campaign --runs 4 --ticks 3000
  .venv/Scripts/python.exe scripts/core/rl/replay.py mint \
      --corpus runs/phase2/campaign --out runs/v3/replay/<name>
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid4

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rl import REPO  # noqa: E402
from rl.adapter import GameAdapter, GameState, load_adapter  # noqa: E402
from rl.config import Config, parse_set_args  # noqa: E402
from rl.ring2 import Ring2Sample  # noqa: E402
from sm64rl.env.env_pool import (  # noqa: E402
    MAX_ENVIRONMENTS, ControllerState)
from sm64rl.env.eval_process_factory import (  # noqa: E402
    EvalSavestateEnvironmentPool, EvalSavestateSm64ProcessFactory)
from sm64rl.env.process_factory import (  # noqa: E402
    derive_native_environment_seed)
from sm64rl.env.telemetry import parse_telem_v1  # noqa: E402

NEUTRAL = ControllerState(0, 0, 0)


def log(message: str) -> None:
    print(f"[replay {time.strftime('%H:%M:%S')}] {message}", flush=True)


# ---------------------------------------------------------------- corpus


@dataclass(frozen=True)
class LoggedRun:
    """One logged trajectory: what was pressed, and what happened."""

    run_id: str
    corpus: str
    lineage: UUID
    controls: np.ndarray        # [T, 3] int64 native controller triples
    position: np.ndarray        # [T, C] float reference channels
    scene: np.ndarray           # [T] int reference scene id
    counter: np.ndarray         # [T] int reference progress counter

    @property
    def seed(self) -> int:
        return derive_native_environment_seed(self.lineage)

    @property
    def length(self) -> int:
        return int(self.controls.shape[0])


def _read_lineages(corpus: Path) -> dict[tuple[str, int, int], UUID]:
    """Map (pool group, instance, generation) -> the recorded lineage.

    The substrate derives the native seed from the boot lineage, and the
    ledger that minted it is written beside the run. Without it a replay
    is a different random stream and nothing below is meaningful, so a
    missing ledger is an error rather than a silently reseeded run.
    """

    found: dict[tuple[str, int, int], UUID] = {}
    for path in sorted(corpus.glob("**/boot-lineages.jsonl")):
        group = path.parent.name
        for line in path.read_text(encoding="ascii").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (group, int(row["instance_id"]), int(row["generation"]))
            found[key] = UUID(str(row["boot_lineage_id"]))
    return found


def _parse_run_id(run_id: str) -> tuple[str, int, int] | None:
    """Split a logged run id into (group, instance, generation).

    The pre-v3 corpora name a run `<group><instance>g<generation>` with
    the pool group first; this is a naming fact about those logs, not
    about any game. A run whose id does not parse is skipped with a
    count rather than guessed at.
    """

    if "g" not in run_id or "s" not in run_id:
        return None
    head, _, generation = run_id.rpartition("g")
    group, _, instance = head.rpartition("s")
    if not generation.isdigit() or not instance.isdigit() or not group:
        return None
    return (group, int(instance), int(generation))


def load_corpus(corpus: Path, adapter: GameAdapter,
                *, limit: int | None = None) -> list[LoggedRun]:
    """Load every logged run in `corpus` that carries a control record."""

    fields = getattr(adapter, "history_fields", {})
    control_key = "control"
    runs: list[LoggedRun] = []
    lineages = _read_lineages(corpus)
    if not lineages:
        raise SystemExit(
            f"{corpus} has no boot-lineages.jsonl: the native seeds that "
            "produced these logs are unrecoverable and a replay would be a "
            "different random stream")
    skipped: dict[str, int] = {}
    for path in sorted(corpus.glob("b-*.npz")):
        run_id = path.stem[2:]
        parsed = _parse_run_id(run_id)
        if parsed is None:
            skipped["unparsed_id"] = skipped.get("unparsed_id", 0) + 1
            continue
        group, instance, generation = parsed
        # The ledger's group directory is the pool root's name, which the
        # run id repeats with its own zero padding; match on the digits.
        digits = "".join(ch for ch in group if ch.isdigit())
        key = None
        for candidate in (group, f"w{int(digits):03d}" if digits else group):
            if (candidate, instance, generation) in lineages:
                key = (candidate, instance, generation)
                break
        if key is None:
            skipped["no_lineage"] = skipped.get("no_lineage", 0) + 1
            continue
        with np.load(path) as data:
            if control_key not in data:
                skipped["no_control"] = skipped.get("no_control", 0) + 1
                continue
            controls = np.asarray(data[control_key], dtype=np.int64)
            position = np.asarray(
                data[fields.get("position", "position")], dtype=np.float64)
            scene = np.asarray(
                data[fields.get("level", "level")], dtype=np.int64)
            counters = fields.get("counters", "counters")
            counter = (np.asarray(data[counters], dtype=np.int64)
                       if counters in data
                       else np.zeros(len(controls), dtype=np.int64))
        runs.append(LoggedRun(
            run_id=run_id, corpus=str(corpus), lineage=lineages[key],
            controls=controls, position=position, scene=scene,
            counter=counter))
        if limit is not None and len(runs) >= limit:
            break
    if skipped:
        log(f"skipped {skipped}")
    return runs


# ---------------------------------------------------------------- replay


class _Tap:
    """Sealed-telemetry sink, one sample per instance per decision."""

    def __init__(self) -> None:
        self._pending: dict[int, object] = {}

    def __call__(self, instance_id: int, boot_lineage_id: object,
                 payload: bytes) -> None:
        self._pending[instance_id] = parse_telem_v1(payload)

    def drain(self) -> dict[int, object]:
        pending, self._pending = self._pending, {}
        return pending


@dataclass
class ReplaySlot:
    """One run being retraced, and whether it is still trustworthy."""

    run: LoggedRun
    index: int
    restarted: bool = False
    missing: int = 0


class ReplayFleet:
    """Retrace K logged runs at once through the real native fleet.

    The lineage factory hands each slot the UUID the ORIGINAL boot used,
    so the seed the native process receives is bit-identical. A restart
    mints a fresh lineage (the substrate requires uniqueness) and marks
    that slot's run untrustworthy for the rest of the session -- a
    replay that quietly re-seeded itself is worse than one that failed.
    """

    def __init__(self, config: Config, root: Path,
                 runs: list[LoggedRun]) -> None:
        if not 1 <= len(runs) <= MAX_ENVIRONMENTS:
            raise ValueError(
                f"replay fleet size must be in [1, {MAX_ENVIRONMENTS}]")
        self.config = config
        self.root = Path(root)
        self.slots = [ReplaySlot(run=run, index=index)
                      for index, run in enumerate(runs)]
        self._tap = _Tap()
        self._pool: EvalSavestateEnvironmentPool | None = None

    def _lineage(self, instance_id: int, generation: int) -> UUID:
        if generation == 0 and instance_id < len(self.slots):
            return self.slots[instance_id].run.lineage
        if instance_id < len(self.slots):
            self.slots[instance_id].restarted = True
        return uuid4()

    def start(self) -> "ReplayFleet":
        self.root.mkdir(parents=True, exist_ok=True)
        factory = EvalSavestateSm64ProcessFactory(
            REPO, connect_timeout_seconds=float(self.config.connect_timeout_s))
        pool = EvalSavestateEnvironmentPool.for_size(
            self.root / "instances", size=len(self.slots),
            process_factory=factory,
            lineage_factory=self._lineage,
            receive_timeout_seconds=float(self.config.transport_watchdog_s),
            sealed_telemetry_callback=self._tap)
        pool.start()
        self._pool = pool
        return self

    def close(self) -> None:
        pool, self._pool = self._pool, None
        if pool is not None:
            pool.close()

    def __enter__(self) -> "ReplayFleet":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def pool(self) -> EvalSavestateEnvironmentPool:
        if self._pool is None:
            raise RuntimeError("replay fleet is not started")
        return self._pool

    def run(self, ticks: int, on_tick=None) -> None:
        """Step every slot through its own logged controls for `ticks`.

        `on_tick(slot, tick, sample, pixels, pool)` is called once per
        slot per decision with the LIVE telemetry and the native capture.
        A slot whose log is exhausted is held neutral and not reported.
        """

        pool = self.pool
        for tick in range(ticks):
            controls = []
            active: list[ReplaySlot] = []
            for slot in self.slots:
                run = slot.run
                if tick < run.length:
                    row = run.controls[tick]
                    controls.append(ControllerState(
                        int(row[0]), int(row[1]), int(row[2])))
                    active.append(slot)
                else:
                    controls.append(NEUTRAL)
            if not active:
                return
            results = pool.step(controls)
            telemetry = self._tap.drain()
            for slot in self.slots:
                if tick >= slot.run.length:
                    continue
                result = results[slot.index]
                if result.restarted:
                    slot.restarted = True
                parsed = telemetry.get(result.instance_id)
                if result.loss_mask != 1.0 or parsed is None:
                    slot.missing += 1
                    if on_tick is not None:
                        on_tick(slot, tick, None, None, pool)
                    continue
                if on_tick is not None:
                    on_tick(slot, tick, Ring2Sample.from_telem_v1(parsed),
                            result.pixels, pool)


# ------------------------------------------------------------- the probe


def probe(config: Config, adapter: GameAdapter, corpus: Path, out: Path,
          n_runs: int, ticks: int) -> dict:
    """Is the replay deterministic, and if not, WHERE does it diverge?

    Pre-registered before any number came back:
      D1  first-divergence index: the decision at which the replayed
          position first differs from the log by more than 1 unit (the
          telemetry wire quantises to floor(f32), so exact float
          equality is not the right test).
      D2  exact-match fraction over all compared decisions.
      D3  scene agreement: does the replay enter the same scenes at the
          same decisions?
      D4  terminal displacement: how far apart are the two trajectories
          at the last compared decision?
    A run is DETERMINISTIC iff D1 is None over its whole length.
    """

    runs = load_corpus(corpus, adapter, limit=None)
    if not runs:
        raise SystemExit(f"{corpus} produced no replayable runs")
    log(f"{len(runs)} replayable runs in {corpus}")
    chosen = runs if n_runs <= 0 else runs[:n_runs]
    rows: list[dict] = []
    fleet_size = min(len(chosen), MAX_ENVIRONMENTS)
    started = time.perf_counter()

    for batch_start in range(0, len(chosen), fleet_size):
        batch = chosen[batch_start:batch_start + fleet_size]
        per_run: dict[str, dict] = {}
        for slot in batch:
            per_run[slot.run_id] = {
                "run_id": slot.run_id, "seed": slot.seed,
                "lineage": str(slot.lineage), "logged_ticks": slot.length,
                "compared": 0, "exact": 0, "within_1": 0,
                "first_divergence": None, "max_error": 0.0,
                "scene_mismatch": None, "terminal_error": None,
                "scene_changes": 0, "missing": 0, "restarted": False,
            }

        def on_tick(slot: ReplaySlot, tick: int, sample, pixels, pool,
                    per_run=per_run) -> None:
            row = per_run[slot.run.run_id]
            if sample is None:
                row["missing"] += 1
                return
            state = adapter.read(sample)
            want = slot.run.position[tick]
            got = np.asarray(state.position, dtype=np.float64)
            error = float(np.max(np.abs(got - want[:got.size])))
            row["compared"] += 1
            if error == 0.0:
                row["exact"] += 1
            if error <= 1.0:
                row["within_1"] += 1
            elif row["first_divergence"] is None:
                row["first_divergence"] = tick
            row["max_error"] = max(row["max_error"], error)
            if tick and slot.run.scene[tick] != slot.run.scene[tick - 1]:
                row["scene_changes"] += 1
            if int(state.scene[0]) != int(slot.run.scene[tick]) \
                    and row["scene_mismatch"] is None:
                row["scene_mismatch"] = tick
            row["terminal_error"] = error

        root = out / f"fleet-{batch_start // fleet_size:03d}"
        with ReplayFleet(config, root, batch) as fleet:
            fleet.run(min(ticks, max(run.length for run in batch)),
                      on_tick=on_tick)
            for slot in fleet.slots:
                per_run[slot.run.run_id]["restarted"] = slot.restarted
        for row in per_run.values():
            row["deterministic"] = bool(
                row["first_divergence"] is None
                and row["scene_mismatch"] is None
                and row["compared"] > 0
                and not row["restarted"])
            row["exact_fraction"] = (
                round(row["exact"] / row["compared"], 6)
                if row["compared"] else 0.0)
            rows.append(row)
        done = len(rows)
        log(f"{done}/{len(chosen)} runs; "
            f"{sum(1 for r in rows if r['deterministic'])} deterministic")
    elapsed = time.perf_counter() - started

    deterministic = [r for r in rows if r["deterministic"]]
    divergences = [r["first_divergence"] for r in rows
                   if r["first_divergence"] is not None]
    report = {
        "module": "replay-probe",
        "date": time.strftime("%Y-%m-%d"),
        "corpus": str(corpus),
        "runs": len(rows),
        "ticks_requested": ticks,
        "elapsed_s": round(elapsed, 1),
        "decisions_replayed": int(sum(r["compared"] for r in rows)),
        "deterministic_runs": len(deterministic),
        "runs_with_scene_changes": sum(
            1 for r in rows if r.get("scene_changes")),
        "scene_changes_replayed": int(sum(
            r.get("scene_changes", 0) for r in rows if r["deterministic"])),
        "exact_fraction_min": (round(min(r["exact_fraction"] for r in rows), 6)
                               if rows else 0.0),
        "first_divergence_min": (int(min(divergences)) if divergences
                                 else None),
        "first_divergence_median": (int(np.median(divergences)) if divergences
                                    else None),
        "rows": rows,
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "probe.json"
    path.write_text(json.dumps(report, indent=1), encoding="ascii")
    log(f"wrote {path}")
    return report


# ------------------------------------------------------------- the mint


def _spread(records: list[dict], limit: int) -> list[int]:
    """Farthest-point sample over the minted states' own positions.

    A stride in TIME oversamples wherever the logged run stood still.
    A spread in the adapter's state space is what makes a small ring or
    bank cover the region a trajectory actually reached, and it is the
    same greedy k-center the experience deck already uses.
    """

    if limit <= 0 or not records:
        return []
    if len(records) <= limit:
        return list(range(len(records)))
    points = np.array([r["position"] for r in records], dtype=np.float64)
    chosen = [0]
    best = np.linalg.norm(points - points[0], axis=1)
    while len(chosen) < limit:
        index = int(np.argmax(best))
        if best[index] <= 0.0:
            break
        chosen.append(index)
        best = np.minimum(best, np.linalg.norm(points - points[index], axis=1))
    return sorted(chosen)


def _write_goal_bank(directory: Path, records: list[dict],
                     frames: dict[str, np.ndarray], obs_size: int) -> int:
    """The minted frames as a loadable `rl.goals.GoalBank`.

    A goal image must go through the SAME transform the policy's own
    observation does, or one encoder is handed two image distributions.
    The transform is imported, never re-implemented.
    """

    from rl.goals import Goal, GoalBank
    from rl.vecenv import downscale

    bank = GoalBank(int(obs_size), max(len(records), 1))
    for record in records:
        pixels = frames.get(record["key"])
        if pixels is None:
            continue
        bank.add(Goal(
            pixels=downscale(pixels, int(obs_size)),
            position=tuple(float(v) for v in record["position"]),
            scene=tuple(int(v) for v in record["scene"]),
            source="replay",
            label=f"{record['run_id']}@{record['tick']}",
            tick=int(record["tick"])))
    bank.save(directory)
    return len(bank)


def _write_ring(directory: Path, records: list[dict], states_dir: Path,
                capacity: int) -> int:
    """The minted savestates as a droppable `rl.rings.SavestateRing`.

    Capacity-bounded on purpose: `SavestateRing` evicts FIFO and its
    `save()` rewrites the directory, so an over-long index would silently
    lose its earliest entries the first time practice checkpointed. The
    entries kept are a SPREAD, not a prefix.
    """

    from rl.rings import RingEntry, SavestateRing

    keep = _spread(records, int(capacity))
    ring = SavestateRing("replay", int(capacity))
    for i in keep:
        record = records[i]
        path = states_dir / f"{record['key']}.state"
        if not path.exists():
            continue
        ring.add(RingEntry(
            payload=path.read_bytes(),
            position=tuple(float(v) for v in record["position"]),
            scene=tuple(int(v) for v in record["scene"]),
            counters=tuple(int(v) for v in record["counters"]),
            source="replay", minted_at=int(record["tick"])))
    ring.save(directory)
    return len(ring)


def mint(config: Config, adapter: GameAdapter, corpus: Path, out: Path,
         n_runs: int, ticks: int, every: int, verify: int,
         run_ids: list[str] | None = None, ring_capacity: int = 64,
         obs_size: int = 96, rare_scenes: int = 0) -> dict:
    """Mint (savestate, frame, state) triples along replayed trajectories.

    Each record is a START STATE the practice ring can be handed AND a
    GOAL PICTURE the policy can be shown, at a place this agent has
    never been. Every record carries its corpus, run and tick, so the
    disclosure travels with the data.

    `verify` re-reads the live telemetry against the log at every minted
    tick and REFUSES a record whose position has drifted past one unit.
    A replay that has diverged is a different trajectory, and a start
    state minted from it is not the state it claims to be.
    """

    runs = load_corpus(corpus, adapter, limit=None)
    if not runs:
        raise SystemExit(f"{corpus} produced no replayable runs")
    if run_ids:
        by_id = {run.run_id: run for run in runs}
        missing = [r for r in run_ids if r not in by_id]
        if missing:
            raise SystemExit(f"{corpus} has no runs {missing}")
        chosen = [by_id[r] for r in run_ids]
    else:
        chosen = runs[:n_runs]
    if len(chosen) > MAX_ENVIRONMENTS:
        raise SystemExit(
            f"mint replays at most {MAX_ENVIRONMENTS} runs at once")
    out.mkdir(parents=True, exist_ok=True)
    states_dir = out / "states"
    states_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    refused = {"drift": 0, "missing": 0, "not_in_world": 0, "common_scene": 0}
    frames: dict[str, np.ndarray] = {}

    # MINT WHERE THE CORPUS IS THINNEST. A stride over every logged
    # decision spends its disk where the corpus already has hundreds of
    # thousands of samples. Ranking the corpus's OWN scene channel by how
    # little of it there is, and keeping the rarest, is a generic rule
    # over the game's own record -- nobody types which scene is
    # interesting, and on a game with one scene it is a no-op. The filter
    # reads the LOG's scene rather than the live one, which is exact
    # because the replay is (`probe`, 114/114 runs, 0 divergences).
    allowed: set[int] | None = None
    if rare_scenes > 0:
        histogram: dict[int, int] = {}
        for run in runs:
            values, counts = np.unique(run.scene, return_counts=True)
            for value, count in zip(values, counts):
                histogram[int(value)] = histogram.get(int(value), 0) + int(count)
        in_world = {
            key: count for key, count in histogram.items()
            if adapter.history_state(key, (0.0, 0.0, 0.0)).in_world}
        allowed = set(sorted(in_world, key=lambda k: in_world[k])[:rare_scenes])
        log(f"minting only in the {rare_scenes} rarest scene(s) of "
            f"{len(in_world)}: {sorted(allowed)} "
            f"({sum(in_world[k] for k in allowed)} logged decisions)")

    def on_tick(slot: ReplaySlot, tick: int, sample, pixels, pool) -> None:
        if sample is None:
            return
        if tick % every != 0 or tick == 0:
            return
        if allowed is not None and int(slot.run.scene[tick]) not in allowed:
            refused["common_scene"] += 1
            return
        state = adapter.read(sample)
        if not state.in_world:
            refused["not_in_world"] += 1
            return
        if verify:
            want = slot.run.position[tick]
            got = np.asarray(state.position, dtype=np.float64)
            if float(np.max(np.abs(got - want[:got.size]))) > 1.0:
                refused["drift"] += 1
                return
        key = f"{slot.run.run_id}-t{tick:06d}"
        payload = pool.capture_slot(slot.index)
        (states_dir / f"{key}.state").write_bytes(payload)
        frames[key] = np.asarray(pixels, dtype=np.uint8)
        records.append({
            "key": key, "corpus": slot.run.corpus,
            "run_id": slot.run.run_id, "tick": tick,
            "seed": slot.run.seed, "lineage": str(slot.run.lineage),
            "position": [float(v) for v in state.position],
            "scene": [int(v) for v in state.scene],
            "counters": [int(v) for v in state.counters],
            "provenance": "replay",
        })

    started = time.perf_counter()
    with ReplayFleet(config, out / "fleet", chosen) as fleet:
        fleet.run(min(ticks, max(run.length for run in chosen)),
                  on_tick=on_tick)
        restarted = [s.run.run_id for s in fleet.slots if s.restarted]
    elapsed = time.perf_counter() - started

    if frames:
        np.savez_compressed(out / "frames.npz", **frames)
        _write_goal_bank(out / "goals", records, frames, obs_size)
        _write_ring(out / "ring", records, states_dir, ring_capacity)
    index = {
        "module": "replay-mint",
        "date": time.strftime("%Y-%m-%d"),
        "corpus": str(corpus),
        "runs": [run.run_id for run in chosen],
        "restarted_runs": restarted,
        "every": every, "verified": bool(verify),
        "elapsed_s": round(elapsed, 1),
        "minted": len(records),
        "refused": refused,
        "scenes": {str(scene): count for scene, count in sorted(
            {tuple(r["scene"]): sum(1 for x in records
                                    if tuple(x["scene"]) == tuple(r["scene"]))
             for r in records}.items())},
        "goal_bank": str(out / "goals"),
        "ring": str(out / "ring"),
        "ring_capacity": int(ring_capacity),
        "disclosure": (
            "REPLAYED FROM A PRE-EXISTING CORPUS. These are training data "
            "(ring 2/3), not competence. No capability claim may credit "
            "one. On a game with no corpus this tool mints nothing and the "
            "cold-start path is unchanged."),
        "records": records,
    }
    (out / "index.json").write_text(json.dumps(index, indent=1),
                                    encoding="ascii")
    log(f"minted {len(records)} states, refused {refused} -> {out}")
    return index


# ------------------------------------------------------------------ cli


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("probe", "mint"):
        print(__doc__)
        return 2
    command = argv[0]
    config = Config.from_overrides(parse_set_args(argv))
    adapter = load_adapter(config.game)

    def arg(name: str, default):
        if name in argv:
            return type(default)(argv[argv.index(name) + 1])
        return default

    corpus = Path(arg("--corpus", str(REPO / "runs" / "phase2" / "campaign")))
    out = Path(arg("--out", str(REPO / "runs" / "v3" / "replay" / command)))
    n_runs = arg("--runs", 4)
    ticks = arg("--ticks", 3000)
    if command == "probe":
        report = probe(config, adapter, corpus, out, n_runs, ticks)
        print(json.dumps(
            {k: v for k, v in report.items() if k != "rows"}, indent=1))
        for row in report["rows"]:
            print(f"  {row['run_id']}: deterministic={row['deterministic']} "
                  f"exact={row['exact_fraction']} "
                  f"first_div={row['first_divergence']} "
                  f"max_err={row['max_error']:.3f} "
                  f"scene_mismatch={row['scene_mismatch']} "
                  f"missing={row['missing']}")
        return 0
    ids = arg("--run-ids", "")
    index = mint(config, adapter, corpus, out, n_runs, ticks,
                 arg("--every", 200), arg("--verify", 1),
                 run_ids=[v for v in ids.split(",") if v] or None,
                 ring_capacity=arg("--ring", int(config.ring_capacity)),
                 obs_size=int(config.obs_size),
                 rare_scenes=arg("--rare-scenes", 0))
    print(json.dumps({k: v for k, v in index.items() if k != "records"},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
