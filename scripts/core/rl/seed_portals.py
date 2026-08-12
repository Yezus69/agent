"""Mine a portal memory out of already-logged experience, offline.

  .venv/Scripts/python.exe scripts/core/rl/seed_portals.py \
      --corpus runs/phase2/campaign --out runs/v3/portals/seed.json
  .venv/Scripts/python.exe scripts/core/rl/seed_portals.py \
      --corpus runs/phase2/campaign --corpus runs/phase1/... --report

WHAT THIS IS FOR. `rl.portals` needs one portal before its potential has
a gradient, and the agent needs a gradient before it reliably finds a
portal. That circle is real but it is not unbroken: this program has
~47 GB of its own logged experience, and every scene transition in it is
a portal record waiting to be read. The circle is broken by DATA THAT
ALREADY EXISTS, once, and never again -- after the first seed the memory
grows from the agent's own play.

WHAT THIS IS NOT. It is not a route and not a waypoint (rule 3): no
human types a coordinate, and the extraction (`rl.portals.mine`) knows
only "the scene channel changed". It is not competence either. Some of
the logged experience it reads was produced by the frozen SCRIPTED
BASELINE, which is the only thing in this repo's record that has ever
walked through the door. Its experience is data like any other -- but
every record this tool writes carries the corpus it came from, the
summary reports the seeded count separately from the count the agent
found for itself, and no capability claim may credit a seeded portal.

WHAT IT COSTS TO BE WRONG. A bad record is a potential with its minimum
in the wrong place, which is a reward that teaches the agent to stand
somewhere useless. So the tool reports, per portal: how many independent
observations merged into it, how far apart they were, and which corpus
files they came from. A portal observed once is flagged.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rl.adapter import load_adapter  # noqa: E402
from rl.portals import PortalMemory, continuous_tail, dwell  # noqa: E402
from rl.reward import distance  # noqa: E402


def log(message: str) -> None:
    print(f"[seed-portals {time.strftime('%H:%M:%S')}] {message}", flush=True)


def npz_states(path: Path, adapter):
    """One pre-v3 episode log -> a stream of generic GameStates.

    The only corpus-format knowledge in this file. What each array MEANS
    is declared by the adapter (`history_fields` / `history_state`), so
    a second game's corpus needs a second adapter and nothing here.
    """

    fields = adapter.history_fields
    blob = np.load(path, allow_pickle=True)
    missing = [name for name in (fields["level"], fields["position"])
               if name not in blob.files]
    if missing:
        return []
    level = blob[fields["level"]]
    position = blob[fields["position"]]
    stars = (blob[fields["counters"]] if fields["counters"] in blob.files
             else np.zeros(len(level), dtype=np.int64))
    death = (blob[fields["death"]] if fields["death"] in blob.files
             else np.zeros(len(level), dtype=np.int64))
    paused = (blob[fields["paused"]] if fields["paused"] in blob.files
              else np.zeros(len(level), dtype=np.int64))
    return [adapter.history_state(level[i], position[i], stars[i],
                                  death[i], paused[i])
            for i in range(len(level))]


def jsonl_streams(path: Path, adapter):
    """One per-tick telemetry log -> one stream of GameStates PER SLOT.

    The older logging generation interleaves a whole fleet into one file
    and, unlike the npz generation, it carries the AREA id -- so these
    records need no default and are the ones to trust when both corpora
    describe the same doorway.
    """

    by_slot: dict[int, list] = {}
    with open(path, "r", encoding="ascii", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            by_slot.setdefault(int(row.get("slot", 0)), []).append(row)
    streams = []
    for slot in sorted(by_slot):
        rows = sorted(by_slot[slot], key=lambda r: int(r.get("tick", 0)))
        streams.append((slot, [
            adapter.history_state(
                row["level"], row["mario"], row.get("stars", 0),
                int(bool(row.get("death", False))),
                int(bool(row.get("paused", False))),
                area=row.get("area"))
            for row in rows]))
    return streams


def mine_stream(states, source: str, memory: PortalMemory,
                max_step: float, min_dwell: int = 3) -> int:
    """Mine one ordered stream, guarding against degenerate samples.

    `rl.portals.mine` is the pure version; this is the same walk with the
    two guards applied, because a corpus faithfully records what a game
    reports while it is loading: the decision a scene tears down already
    has its position channel reset (continuity guard), and a scene the
    game passed through for one decision was never a place at all (dwell
    guard).
    """

    found = 0
    tail: list = []
    for state in states:
        if not (state.valid and state.in_world):
            continue
        previous = continuous_tail(tail, max_step)
        tail.append(state)
        if len(tail) > 16:
            del tail[:-16]
        if previous is None or previous.scene == state.scene:
            continue
        if dwell(tail[:-1], previous.scene) < int(min_dwell):
            continue
        if memory.observe(previous, state, source) is not None:
            found += 1
    return found


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", action="append", default=[],
                        help="directory of episode logs (repeatable)")
    parser.add_argument("--glob", default="*.npz")
    parser.add_argument("--merge", action="append", default=[],
                        help="an existing portal memory to absorb first "
                             "(repeatable); observation counts add, which "
                             "is what independent corpora should do")
    parser.add_argument("--game", default="sm64")
    parser.add_argument("--out", default="")
    parser.add_argument("--merge-radius", type=float, default=400.0)
    parser.add_argument("--max-step", type=float, default=400.0)
    parser.add_argument("--min-observations", type=int, default=1,
                        help="drop portals seen fewer times than this")
    parser.add_argument("--min-dwell", type=int, default=3,
                        help="decisions a scene must have been occupied "
                             "before a transition out of it counts")
    args = parser.parse_args(argv)

    if not args.corpus and not args.merge:
        parser.error("at least one --corpus or --merge is required")
    adapter = load_adapter(args.game)
    memory = PortalMemory(args.merge_radius)
    merged = 0
    for entry in args.merge:
        read = memory.merge_file(Path(entry))
        if not read:
            parser.error(f"no portal memory at {entry}")
        merged += read
        log(f"absorbed {read} records from {entry}")

    files: list[Path] = []
    for entry in args.corpus:
        root = Path(entry)
        if root.is_file():
            files.append(root)
        else:
            files.extend(sorted(root.glob(args.glob)))
    if not files and not args.merge:
        log("no corpus files matched; nothing to mine")
        return 1
    log(f"mining {len(files)} logs from {len(args.corpus)} corpora")

    scanned = 0
    transitions = 0
    per_file: dict[str, int] = {}
    for path in files:
        try:
            if path.suffix == ".jsonl":
                streams = jsonl_streams(path, adapter)
            else:
                streams = [(0, npz_states(path, adapter))]
        except Exception as error:                       # noqa: BLE001
            log(f"  skipped {path.name}: {type(error).__name__}: {error}")
            continue
        if not any(states for _slot, states in streams):
            continue
        scanned += 1
        found = 0
        for slot, states in streams:
            if not states:
                continue
            found += mine_stream(
                states, f"{path.parent.name}/{path.name}#s{slot}",
                memory, args.max_step, args.min_dwell)
        transitions += found
        if found:
            per_file[path.name] = found

    log(f"scanned {scanned} logs, {transitions} transitions, "
        f"{len(memory)} distinct portals")

    kept = PortalMemory(args.merge_radius)
    dropped = []
    for portal in memory.portals:
        if portal.observations >= int(args.min_observations):
            kept.add(portal)
        else:
            dropped.append(portal.meta())

    rows = []
    for portal in sorted(kept.portals, key=lambda p: (-p.observations,
                                                      p.label)):
        row = portal.meta()
        row["single_observation"] = portal.observations < 2
        rows.append(row)
        flag = "  <-- ONE OBSERVATION, treat as a hint" \
            if portal.observations < 2 else ""
        log(f"  {portal.label:>28}  n={portal.observations:>3}  "
            f"{[round(v, 1) for v in portal.position]}{flag}")

    # How far apart are two portals out of the same scene? A potential
    # picks ONE of them, so this is the number that says whether the
    # choice matters.
    spreads = []
    for scene in kept.scenes():
        group = kept.for_scene(scene)
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                spreads.append({"scene": [int(v) for v in scene],
                                "a": a.label, "b": b.label,
                                "distance": round(
                                    distance(a.position, b.position), 1)})

    report = {
        "module": "seed_portals",
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "game": args.game,
        "corpora": list(args.corpus),
        "merged_memories": list(args.merge),
        "merged_records": merged,
        "logs_scanned": scanned,
        "transitions_observed": transitions,
        "merge_radius": args.merge_radius,
        "max_step": args.max_step,
        "min_dwell": int(args.min_dwell),
        "min_observations": int(args.min_observations),
        "portals": rows,
        "dropped": dropped,
        "same_scene_spread": spreads,
        "per_file_transitions": per_file,
        "disclosure": (
            "Every portal here was mined from experience logged BEFORE "
            "this run, some of it produced by the frozen scripted "
            "baseline. It is training data (ring 2/3), not competence: "
            "no capability claim may credit a seeded portal."),
    }

    if args.out:
        out = Path(args.out)
        kept.save(out)
        out.with_suffix(".report.json").write_text(
            json.dumps(report, indent=1), encoding="ascii")
        log(f"wrote {len(kept)} portals -> {out}")
        log(f"wrote report      -> {out.with_suffix('.report.json')}")
    else:
        print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
