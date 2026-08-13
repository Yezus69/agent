"""THE LABELLER: a continuous background process that turns forks into
judged pairs, with its own calibration woven through the stream.

Read this before touching anything below it.

WHY THIS IS A SEPARATE PROCESS. `src/sm64rl/backend2.py` takes a named
singleton lease PER PYTHON PROCESS, so nothing that touches the emulator
can run beside a practice session. This module touches no emulator: it
reads a fork corpus off disk and talks to the reasoner's server. It is
therefore the one part of the loop that CAN run around the clock beside a
learner, which is exactly the shape the design needs -- the learner on one
4090, the reasoner on the other, labels accumulating between them.

THE BUDGET IS THE DESIGN CONSTRAINT AND IT WAS MEASURED, NOT ASSUMED.
On this box, gemma-4-26B-A4B-it-Q4_0, thinking on, 11 images per call: a
COMPLETE call costs ~120 s and ~11,300 generated tokens, and a call that
does not complete is refused rather than mined (`rl.judge`). A
symmetrised pair is two calls. Everything below follows from that:

  * PAIRS ARE CHOSEN, NOT ENUMERATED. Four branches offer six pairs and
    judging all six costs half an hour per fork. One pair from many forks
    covers far more distinct histories than six pairs from few, and
    Bradley-Terry consumes pairs rather than rankings, so nothing is lost
    by not completing the graph.
  * THE PAIR CHOSEN SPANS THE SUPPORT BOUNDARY: a chunk the policy
    actually sampled against a structured perturbation of it. That is
    precisely the comparison the steering prior has to make later -- is
    what mu was going to do better than the alternative -- so the
    training distribution matches the deployment distribution by
    construction. The bias this introduces is disclosed rather than
    hidden: A_phi is fit on policy-vs-perturbation pairs and is
    extrapolating on perturbation-vs-perturbation ones.
  * EVERY REPLY IS CACHED, INCLUDING REFUSALS. A refused call cost two
    minutes and will be refused again for the same reason.

CALIBRATION IS NOT A STAGE (`rl.calibrate`). A known-answer pair goes
into the same queue, gets the same prompt and the same two calls, and its
accuracy is printed in every progress row beside the throughput. This
repo's whole failure record is mechanisms that ran for hours while their
own instruments said they were fine.

GAME-AGNOSTIC. No game name; the reasoner supplies every word of content.

  .venv/Scripts/python.exe scripts/core/rl/label.py plan \\
      --forks runs/v3/forks/<name> --portals runs/v3/portals/portals.json
  .venv/Scripts/python.exe scripts/core/rl/label.py run \\
      --forks runs/v3/forks/<name> --out runs/v3/labels/<name> \\
      --hours 6 --concurrency 8
"""

from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rl import REPO  # noqa: E402
from rl.calibrate import (  # noqa: E402
    CalibrationMiner, kill_check, load_reference, score)
from rl.fork import ForkReader  # noqa: E402
from rl.judge import Clip, JudgeClient, JudgeSettings, PairwiseJudge  # noqa: E402


def log(message: str) -> None:
    print(f"[label {time.strftime('%H:%M:%S')}] {message}", flush=True)


# ---------------------------------------------------------------- the plan


def sibling_pairs(record: dict, limit: int = 1) -> list[tuple[int, int]]:
    """Which sibling pairs to spend a judge call on, best first.

    POLICY-VS-PERTURBATION FIRST, then by how far apart the two branches
    ended. The first rule matches the comparison the steering prior makes
    at act time; the second spends an expensive call on a question that
    has a visible answer rather than on two branches that ended in the
    same place. Both are recorded in the label row, so the selection bias
    is a number a later analysis can condition on rather than a silent
    property of the corpus.
    """

    branches = record.get("branches") or []
    policy = [k for k, b in enumerate(branches) if b.get("source") == "policy"]
    other = [k for k, b in enumerate(branches) if b.get("source") != "policy"]
    candidates = [(a, b) for a in policy for b in other]
    if not candidates:
        candidates = [(a, b) for a in range(len(branches))
                      for b in range(a + 1, len(branches))]
    if not candidates:
        return []

    def separation(pair: tuple[int, int]) -> float:
        a = np.asarray(branches[pair[0]].get("end_position") or [0.0],
                       dtype=np.float64)
        b = np.asarray(branches[pair[1]].get("end_position") or [0.0],
                       dtype=np.float64)
        return float(np.linalg.norm(a - b)) if a.shape == b.shape else 0.0

    candidates.sort(key=separation, reverse=True)
    return candidates[:max(1, int(limit))]


def plan(forks: Path, portals: Path | None, pairs_per_fork: int = 1) -> dict:
    """What a labelling run would have to work with, before spending on it."""

    reader = ForkReader(forks)
    miner = CalibrationMiner(load_reference(portals))
    calibration = miner.mine(reader.records)
    families: dict[str, int] = {}
    for pair in calibration:
        families[pair.family] = families.get(pair.family, 0) + 1
    ordinary = sum(len(sibling_pairs(r, pairs_per_fork)) for r in reader.records)
    settings = (reader.index.get("settings") or {})
    return {
        "module": "label-plan",
        "forks": str(forks),
        "records": len(reader.records),
        "horizon": settings.get("horizon"),
        "branches": settings.get("branches"),
        "ordinary_pairs": ordinary,
        "calibration_pairs": len(calibration),
        "calibration_by_family": families,
        "calibration_skipped": miner.skipped,
        "reference_scenes": len(miner.reference),
        "portals": str(portals) if portals else None,
    }


# --------------------------------------------------------------- the queue


class LabelStore:
    """labels.jsonl, append-only, resumable, safe for one writer."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "labels.jsonl"
        self.rows: list[dict] = []
        self.done: set = set()
        if self.path.exists():
            for line in self.path.read_text(encoding="ascii").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                self.rows.append(row)
                self.done.add((int(row["fork"]), int(row["i"]), int(row["j"])))
        self._handle = open(self.path, "a", encoding="ascii")
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.rows)

    def add(self, row: dict) -> None:
        with self._lock:
            self.rows.append(row)
            self.done.add((int(row["fork"]), int(row["i"]), int(row["j"])))
            self._handle.write(json.dumps(row, sort_keys=True) + "\n")
            self._handle.flush()

    def close(self) -> None:
        self._handle.close()


def build_queue(reader: ForkReader, calibration: list, pairs_per_fork: int,
                calibration_every: int, seed: int = 0) -> list[dict]:
    """Interleave ordinary pairs with known-answer pairs.

    The calibration pairs are ORDINARY SIBLING PAIRS that happen to have
    a telemetry-derived right answer, so they are also training data --
    nothing is spent twice, and the accuracy number is measured on
    exactly the call the real pairs get.
    """

    rng = np.random.default_rng(seed)
    known = {}
    for pair in calibration:
        key = (int(pair.fork), int(pair.i), int(pair.j))
        # A pair can satisfy more than one family; keep the strongest,
        # which is the order FAMILIES is written in.
        from rl.calibrate import FAMILIES

        current = known.get(key)
        if current is None or FAMILIES.index(pair.family) \
                < FAMILIES.index(current.family):
            known[key] = pair

    ordinary: list[dict] = []
    for record in reader.records:
        fork = int(record.get("index", -1))
        for i, j in sibling_pairs(record, pairs_per_fork):
            key = (fork, i, j)
            if key in known or (fork, j, i) in known:
                continue
            ordinary.append({"fork": fork, "i": i, "j": j, "family": "fork",
                             "truth": 0.0,
                             "horizon": int(record.get("horizon", 0))})
    calibration_rows = [
        {"fork": int(p.fork), "i": int(p.i), "j": int(p.j), "family": p.family,
         "truth": float(p.truth), "margin": float(p.margin),
         "horizon": int(reader.records[int(p.fork)].get("horizon", 0)),
         "evidence": p.evidence}
        for p in known.values()]
    rng.shuffle(ordinary)
    rng.shuffle(calibration_rows)

    queue: list[dict] = []
    ci = 0
    for index, row in enumerate(ordinary):
        queue.append(row)
        if calibration_every > 0 and (index + 1) % int(calibration_every) == 0 \
                and ci < len(calibration_rows):
            queue.append(calibration_rows[ci])
            ci += 1
    # Anything left over goes on the end rather than being dropped: an
    # unspent calibration pair is the cheapest evidence in the run.
    queue.extend(calibration_rows[ci:])
    # SHARD LOCALITY. Pixels live in ~50 MB compressed shards and a fork
    # reader holds two at a time, so a queue in random fork order makes
    # every single task decompress a fresh shard -- under a lock, because
    # the reader is not thread safe. Measured on the first labelling run:
    # it took four minutes to get six judge calls in flight at all.
    # Sorting by SHARD (not by fork) keeps the interleave inside each
    # shard, so the calibration ratio is unchanged and the decompression
    # is paid once per shard instead of once per pair.
    shard = max(1, int(reader.shard_size))
    return sorted(queue, key=lambda row: int(row["fork"]) // shard)


# ---------------------------------------------------------------- the loop


def run(forks: Path, out: Path, hours: float, portals: Path | None,
        concurrency: int, pairs_per_fork: int, calibration_every: int,
        settings: JudgeSettings, base_url: str, seed: int = 0,
        stop_file: Path | None = None, context_frames: int = 2,
        clip_frames: int = 3, families: str = "") -> dict:
    reader = ForkReader(forks)
    if not len(reader):
        raise SystemExit(f"{forks} holds no fork records")
    miner = CalibrationMiner(load_reference(portals))
    calibration = miner.mine(reader.records)
    store = LabelStore(out)
    queue = [row for row in build_queue(reader, calibration, pairs_per_fork,
                                        calibration_every, seed)
             if (row["fork"], row["i"], row["j"]) not in store.done]
    if families:
        # A TARGETED TOP-UP. The GATE that decides whether A_phi may touch
        # the policy is `stand_vs_approach`, and in the natural mix it is
        # about 8% of the stream (58 of 228 calibration pairs, and
        # calibration is a third of the queue). At ~25 pairs/hour that
        # leaves the one number the run turns on as the LEAST measured
        # thing in it. Restricting a pass to named families spends the
        # scarce resource where the decision is, and it changes nothing
        # about how a pair is judged -- same prompt, same two calls.
        wanted = {f.strip() for f in families.split(",") if f.strip()}
        queue = [row for row in queue if row["family"] in wanted]
        log(f"restricted to families {sorted(wanted)}")
    log(f"{len(reader)} forks; {len(queue)} pairs queued "
        f"({sum(1 for r in queue if r['family'] != 'fork')} calibration), "
        f"{len(store)} already labelled")

    client = JudgeClient(base_url=base_url, settings=settings)
    judge = PairwiseJudge(client, settings)
    pixel_lock = threading.Lock()
    started = time.time()
    deadline = started + float(hours) * 3600.0
    stop_file = Path(stop_file) if stop_file else None
    stop_reason = "budget"
    last_log = [started]

    def trim(frames: np.ndarray, keep: int) -> np.ndarray:
        """The last `keep` frames, evenly spaced, always including the end.

        THE IMAGE COUNT IS A BUDGET, NOT A PREFERENCE. llama-server
        divides its context between slots, so at `--parallel 6 -c 96000`
        each call has 16,000 tokens for prompt AND generation, and a
        complete thinking reply was measured at ~11,300 generated tokens.
        Every image is ~256 more tokens of prompt taken out of that. The
        measured failure when it does not fit is not a smaller answer, it
        is an EMPTY one: the thought runs to the cap, `content` comes
        back blank, and the call is refused after two minutes of GPU.
        """

        if keep <= 0 or frames.shape[0] <= keep:
            return frames
        picks = sorted({int(round(k * (frames.shape[0] - 1) / (keep - 1)))
                        for k in range(keep)}) if keep > 1 else [-1]
        return frames[picks]

    def pixels(fork: int) -> dict:
        # ForkReader keeps a small shard cache and is not thread safe.
        with pixel_lock:
            payload = reader.pixels(int(fork))
            return {"context": trim(np.array(payload["context_judge"],
                                             copy=True), context_frames),
                    "clips": [trim(np.array(c, copy=True), clip_frames)
                              for c in payload["clips"]]}

    def work(row: dict) -> dict | None:
        if time.time() > deadline:
            return None
        payload = pixels(row["fork"])
        clips = payload["clips"]
        if row["i"] >= len(clips) or row["j"] >= len(clips):
            return None
        verdict = judge.judge(
            payload["context"],
            Clip(clips[row["i"]], key=f"{row['fork']}b{row['i']}"),
            Clip(clips[row["j"]], key=f"{row['fork']}b{row['j']}"),
            salt=f"f{row['fork']}-{row['i']}v{row['j']}")
        return {**row, **verdict.meta(), "ts": round(time.time(), 1)}

    def progress() -> dict:
        elapsed = max(time.time() - started, 1e-6)
        report = score(store.rows)
        return {"kind": "progress",
                "elapsed_min": round(elapsed / 60.0, 1),
                "labelled": len(store),
                "pairs_per_hour": round(len(store) / (elapsed / 3600.0), 1),
                "queue_left": max(0, len(queue) - len(store)),
                "judge": client.report(),
                "calibration": report,
                "kill": kill_check(report)}

    try:
        # AS COMPLETED, NEVER IN ORDER. `Executor.map` yields results in
        # SUBMISSION order, so one slow pair holds back every row behind
        # it -- including the calibration rows, which are the run's only
        # evidence that the judge is working at all. A progress
        # instrument that can go blank while the mechanism is running is
        # this repo's most-repeated failure, and it is not worth
        # re-earning for the sake of an ordered file.
        with ThreadPoolExecutor(max(1, int(concurrency))) as pool:
            futures = [pool.submit(work, row) for row in queue]
            for future in as_completed(futures):
                row = future.result()
                if row is None:
                    continue
                store.add(row)
                if stop_file is not None and stop_file.exists():
                    stop_reason = "stop_file"
                    log("STOP file present; shutting down")
                    break
                if time.time() > deadline:
                    stop_reason = "budget"
                    break
                if time.time() - last_log[0] >= 300.0:
                    last_log[0] = time.time()
                    line = progress()
                    calib = line["calibration"].get("overall", {})
                    strong = line["calibration"].get("strong", {})
                    log(f"{line['labelled']} labelled "
                        f"({line['pairs_per_hour']}/h, "
                        f"{line['judge']['s_per_call']}s/call) "
                        f"calib n={calib.get('n')} acc={calib.get('accuracy')} "
                        f"[strong n={strong.get('n')} "
                        f"acc={strong.get('accuracy')}] "
                        f"by_horizon={ {k: v.get('accuracy') for k, v in line['calibration'].get('by_horizon', {}).items()} } "
                        f"kill={line['kill']['verdict']}")
                    (out / "progress.json").write_text(
                        json.dumps(line, indent=1), encoding="ascii")
    except KeyboardInterrupt:
        stop_reason = "interrupt"
    finally:
        final = progress()
        final.update({"module": "label", "stop_reason": stop_reason,
                      "forks": str(forks),
                      "pairs_per_fork": int(pairs_per_fork),
                      "images_per_call": int(context_frames
                                             + 2 * clip_frames),
                      "calibration_every": int(calibration_every),
                      "families": families or "all",
                      "judge_settings": {
                          "thinking": settings.thinking,
                          "max_tokens": settings.max_tokens,
                          "top_logprobs": settings.top_logprobs},
                      "calibration_skipped": miner.skipped})
        (out / "summary.json").write_text(json.dumps(final, indent=1),
                                          encoding="ascii")
        store.close()
    log(f"done: {len(store)} labels, kill={final['kill']['verdict']}")
    return final


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("plan", "run"):
        print(__doc__)
        return 2

    def arg(name: str, default):
        if name in argv:
            return type(default)(argv[argv.index(name) + 1])
        return default

    forks = Path(arg("--forks", str(REPO / "runs" / "v3" / "forks" / "dev")))
    portals_arg = arg("--portals",
                      str(REPO / "runs" / "v3" / "portals" / "portals.json"))
    portals = Path(portals_arg) if portals_arg else None
    if argv[0] == "plan":
        report = plan(forks, portals, arg("--pairs-per-fork", 1))
        print(json.dumps(report, indent=1))
        return 0
    out = Path(arg("--out", str(REPO / "runs" / "v3" / "labels" / "dev")))
    settings = JudgeSettings(
        thinking=bool(int(arg("--thinking", 1))),
        max_tokens=arg("--max-tokens", 12_000),
        top_logprobs=arg("--top-logprobs", 20),
        timeout_s=arg("--timeout", 900.0))
    report = run(forks, out, arg("--hours", 6.0), portals,
                 arg("--concurrency", 8), arg("--pairs-per-fork", 1),
                 arg("--calibration-every", 4), settings,
                 arg("--url", "http://127.0.0.1:8090"),
                 seed=arg("--seed", 0),
                 stop_file=Path(REPO / "runs" / "v3" / "STOP"),
                 context_frames=arg("--context-frames", 2),
                 clip_frames=arg("--clip-frames", 3),
                 families=arg("--families", ""))
    print(json.dumps({k: v for k, v in report.items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))


__all__ = ["LabelStore", "build_queue", "plan", "run", "sibling_pairs"]
