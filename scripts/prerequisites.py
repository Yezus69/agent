import hashlib
import json
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

from couch.configs import load
from couch.memory.replay import Table
from couch.runtime.main import main
from couch.teacher.client import Client
from couch.teacher.prompts import messages


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def latency(rows):
    if not rows:
        return {}
    return dict(n=len(rows), p50=float(np.median(rows)), p99=float(np.percentile(rows, 99)), max=float(max(rows)))


def profile_evidence(run):
    trace = Path(run) / "tick_trace.json"
    events = read_json(trace).get("traceEvents", [])
    calls = [e for e in events if e.get("cat") in ("cuda_runtime", "cuda_driver")]
    names = [e["name"] for e in calls]
    syncs, blocking, graphs, launches, correlations = [], [], [], [], set()
    ticks = [e for e in events if e.get("name") == "couch_tick" and e.get("cat") == "user_annotation" and "dur" in e]
    for tick in ticks:
        current = [
            e
            for e in calls
            if tick["ts"] <= e["ts"] < tick["ts"] + tick["dur"] and e["tid"] == tick["tid"] and e["pid"] == tick["pid"]
        ]
        current_names = [e["name"] for e in current]
        syncs.append(sum("Synchronize" in n for n in current_names))
        block = [
            n
            for n in current_names
            if "Synchronize" in n
            or (
                "Async" not in n
                and n.startswith(("cudaMemcpy", "cudaFree", "cudaMalloc", "cuMemcpy", "cuMemFree", "cuMemAlloc"))
            )
        ]
        blocking.append({n: block.count(n) for n in sorted(set(block))})
        graphs.append(sum(n.startswith(("cudaGraphLaunch", "cuGraphLaunch")) for n in current_names))
        eager = [e for e in current if e["name"].startswith(("cudaLaunchKernel", "cuLaunchKernel"))]
        launches.append(len(eager))
        correlations.update(e.get("args", {}).get("correlation") for e in eager)
    kernels = [
        e["name"] for e in events if e.get("cat") == "kernel" and e.get("args", {}).get("correlation") in correlations
    ]
    return dict(
        cuda_runtime_calls={n: names.count(n) for n in sorted(set(names))},
        cpu_tick_events=len(ticks),
        gpu_tick_annotations=sum(
            e.get("name") == "couch_tick" and e.get("cat") == "gpu_user_annotation" for e in events
        ),
        explicit_syncs_per_tick=syncs,
        blocking_cuda_calls_per_tick=blocking,
        graph_launches_per_tick=graphs,
        eager_kernel_launches_per_tick=launches,
        eager_kernel_names={n: kernels.count(n) for n in sorted(set(kernels))},
        profile_requirements=dict(
            single_graph_profile=len(graphs) == 20 and all(n == 1 for n in graphs),
            one_host_sync_profile=len(blocking) == 20 and all(sum(b.values()) <= 1 for b in blocking),
        ),
    )


def rehydrate_evidence(run, server=None):
    run = Path(run)
    if server is not None:
        prefill_overlap(run, server)
    result = read_json(run / "smoke.json")
    result.update(profile_evidence(run))
    result["whole_run_tick_ms"] = latency([t["ms"] for t in read_json(run / "tick_intervals.json")])
    result["tick_p99_limit_ms"] = 40
    result["smoke_requirements"].update(result["profile_requirements"])
    whole, prefill = result["whole_run_tick_ms"], result.get("actual_prefill_ms", {})
    result["smoke_requirements"].update(
        whole_run_p99_below_40_ms=whole.get("n", 0) > 0 and whole["p99"] < result["tick_p99_limit_ms"],
        actual_prefill_p99_below_40_ms=bool(result.get("prefill_evidence", {}).get("clock_bounds_consistent"))
        and prefill.get("n", 0) > 0
        and prefill["p99"] < result["tick_p99_limit_ms"],
    )
    result["smoke_pass"] = all(result["smoke_requirements"].values())
    (run / "smoke.json").write_text(json.dumps(result, indent=2))
    return result


def prefill_overlap(run, server):
    run, server = Path(run), read_json(Path(server))
    smoke = read_json(run / "smoke.json")
    tasks = {}
    pattern = r"^(\d+)\.(\d+)\.(\d+)\.(\d+)\s+\w\s+slot\s+(\w+):\s+id\s+(\d+)\s*\|\s*task\s+(-?\d+)\s*\|(.*)"
    for line in Path(server["log"]).read_text(errors="replace").splitlines():
        match = re.match(pattern, line)
        if match is None:
            continue
        minute, second, ms, us, kind, slot, task, text = match.groups()
        if int(task) < 0:
            continue
        stamp = int(minute) * 60 + int(second) + int(ms) / 1000 + int(us) / 1e6
        row = tasks.setdefault((int(slot), int(task)), dict(slot=int(slot), task=int(task)))
        if kind == "launch_slot_":
            row["launch"] = stamp
        timing = re.search(r"(prompt eval|eval|total) time\s*=\s*([\d.]+) ms\s*/\s*(\d+) tokens", text)
        release = re.search(r"n_tokens\s*=\s*(\d+),\s*truncated\s*=\s*(\d+)", text)
        if timing:
            name, duration, tokens = timing.groups()
            name = "prompt" if name == "prompt eval" else name
            row[name + "_s"], row[name + "_tokens"] = float(duration) / 1000, int(tokens)
            if name == "total":
                row["end"] = stamp
        if release:
            row["n_tokens"], row["truncated"] = map(int, release.groups())
    matched, unmatched, used = [], [], set()
    origin = server["start_wall"]
    for i, request in enumerate(smoke.get("teacher_workload_requests", [])):
        if request.get("images") != 12 or request.get("finish") != "stop" or request.get("prompt_tokens", 0) <= 0:
            continue
        candidates = []
        for key, row in tasks.items():
            if key in used or not {"prompt_s", "eval_s", "total_s", "end", "n_tokens"} <= row.keys():
                continue
            full_prompt = row["n_tokens"] - row["eval_tokens"] + 1
            if (
                not row["truncated"]
                and full_prompt == request["prompt_tokens"]
                and row["eval_tokens"] == request["completion_tokens"]
                and 0 < row["prompt_tokens"] <= full_prompt
                and 0 < row["total_s"] <= request["end"] - request["start"]
                and request["start"] <= origin + row["end"] <= request["end"]
            ):
                candidates.append((key, row))
        if len(candidates) != 1:
            unmatched.append(dict(request=i, candidate_tasks=[list(key) for key, _ in candidates]))
            continue
        key, row = candidates[0]
        used.add(key)
        end = origin + row["end"]
        start = end - row["total_s"]
        matched.append(
            dict(
                request=i,
                slot=row["slot"],
                task=row["task"],
                prompt_tokens=request["prompt_tokens"],
                evaluated_prompt_tokens=row["prompt_tokens"],
                completion_tokens=row["eval_tokens"],
                prompt_s=row["prompt_s"],
                eval_s=row["eval_s"],
                total_s=row["total_s"],
                nominal_start=start,
                nominal_end=end - row["eval_s"],
                offset_low=max(0.0, request["start"] - start),
                offset_high=request["end"] - end,
                launch_timing_error_s=start - origin - row["launch"] if "launch" in row else None,
            )
        )
    low = max((r["offset_low"] for r in matched), default=0.0)
    high = min((r["offset_high"] for r in matched), default=float("inf"))
    valid_clock = bool(matched) and low <= high
    ticks = []
    if valid_clock:
        for row in matched:
            row["guaranteed_start"] = row["nominal_start"] + high
            row["guaranteed_end"] = row["nominal_end"] + low
        for tick in smoke.get("workload_tick_intervals", []):
            if tick["t"] >= smoke.get("profile_start", 2700):
                continue
            overlap = [
                r["task"]
                for r in matched
                if r["guaranteed_start"] < r["guaranteed_end"]
                and tick["start"] < r["guaranteed_end"]
                and tick["end"] > r["guaranteed_start"]
            ]
            if overlap:
                ticks.append(dict(tick, server_tasks=overlap))
    out = dict(
        server_log=server["log"],
        server_start_wall=origin,
        timestamp_format="minutes.seconds.milliseconds.microseconds",
        clock_offset_bounds_s=[low, high] if matched else None,
        clock_bounds_consistent=valid_clock,
        matched_requests=matched,
        unmatched_requests=unmatched,
        overlap_ticks=ticks,
        prefill_tick_ms=latency([t["ms"] for t in ticks]),
    )
    (run / "prefill.json").write_text(json.dumps(out, indent=2))
    smoke["actual_prefill_ms"], smoke["prefill_evidence"] = out["prefill_tick_ms"], out
    (run / "smoke.json").write_text(json.dumps(smoke, indent=2))
    return out


def smoke(run, minutes, server=None):
    run, cfg = Path(run), load("sm64")
    workload_start = max(2100, minutes * 600 - 900)
    profile_start = workload_start + 600
    done, client = threading.Event(), Client()
    requests, ticks, errors = [], [], []
    profiler, worker, tick, actor_ref = None, None, None, None

    def load_teacher(replay):
        try:
            while not done.is_set():
                t = len(replay) - 1
                frames = [replay.jpeg(max(0, t - d)) for d in (50, 40, 30, 20, 10, 0)]
                ctx = dict(
                    narrative=f"Latency workload {len(requests)}; this answer is discarded.",
                    brief=cfg["brief"],
                    controls="",
                    hud="",
                    done=[],
                    active="",
                    stats="",
                    thumbs=list(enumerate(frames[:5])),
                    clip=frames,
                    current=frames[-1],
                )
                prompt = messages("LIVE", ctx)
                if done.is_set():
                    return
                request = dict(start=time.time(), images=12)
                try:
                    reply = client.chat(prompt, "LIVE")
                    request.update(
                        ok=reply.ok,
                        finish=reply.finish,
                        prompt_tokens=reply.prompt_tokens,
                        completion_tokens=reply.completion_tokens,
                        service_s=reply.seconds,
                        server_timings=getattr(reply, "timings", None),
                    )
                    if reply.finish == "error":
                        errors.append(reply.text)
                        return
                finally:
                    request["end"] = time.time()
                    requests.append(request)
        except Exception as error:
            errors.append(repr(error))

    def observe(actor):
        nonlocal profiler, worker, tick, actor_ref
        actor_ref = actor
        if tick is None:
            tick = actor.tick

            def timed_tick():
                t, start, timer = actor.t, time.time(), time.perf_counter()
                if profiler is None:
                    result = tick()
                else:
                    with torch.profiler.record_function("couch_tick"):
                        result = tick()
                end = time.time()
                ticks.append(dict(t=t, start=start, end=end, ms=(time.perf_counter() - timer) * 1000))
                return result

            actor.tick = timed_tick
        if actor.t == workload_start:
            worker = threading.Thread(target=load_teacher, args=(actor.replay,), daemon=True)
            worker.start()
        if actor.t == profile_start:
            profiler = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            )
            profiler.__enter__()
        if actor.t == profile_start + 20:
            profiler.__exit__(None, None, None)
            profiler.export_chrome_trace(str(run / "tick_trace.json"))
            profiler = None
            done.set()
        return False

    result = {}
    try:
        result = main(run, minutes=minutes, stop=observe)
    except Exception as error:
        result["runtime_error"] = repr(error)
    finally:
        done.set()
        client.abort()
        if worker is not None:
            worker.join(timeout=5)
            if worker.is_alive():
                errors.append("Teacher workload thread did not stop after abort.")
        if profiler is not None:
            profiler.__exit__(None, None, None)
            profiler.export_chrome_trace(str(run / "tick_trace.json"))
    result["teacher_workload_requests"], result["workload_errors"] = requests, errors
    result["profile_start"] = profile_start
    result["workload_tick_intervals"] = [t for t in ticks if workload_start <= t["t"] < profile_start + 20]
    result["concurrent_request_ms"] = latency(
        [
            t["ms"]
            for t in ticks
            if workload_start <= t["t"] < profile_start
            and any(t["start"] < r["end"] and t["end"] > r["start"] for r in requests)
        ]
    )
    result["profile_tick_ms"] = latency([t["ms"] for t in ticks if profile_start <= t["t"] < profile_start + 20])
    (run / "tick_intervals.json").write_text(json.dumps(ticks))
    for name in ("actor_stats", "learner_stats", "teacher_report"):
        result[name] = read_json(run / f"{name}.json")
    tables = {}
    for name in (
        "clip_labels",
        "pair_labels",
        "verify_labels",
        "hud_labels",
        "hud_crops",
        "contracts",
        "attempts",
        "ledger",
    ):
        tables[name] = Table.open(run / "replay", name).rows if (run / "replay" / f"{name}.bin").exists() else []
    result["table_rows"] = {name: len(rows) for name, rows in tables.items()}
    clips, pairs = tables["clip_labels"], tables["pair_labels"]

    def identity(i):
        return tuple(int(clips[i][k]) for k in ("t_start", "t_end", "instance")) if 0 <= i < len(clips) else None

    swapped = sum(
        a["order"] == 0
        and b["order"] == 1
        and identity(a["clip_a"]) is not None
        and identity(a["clip_b"]) is not None
        and identity(a["clip_a"]) == identity(b["clip_b"])
        and identity(a["clip_b"]) == identity(b["clip_a"])
        for a, b in zip(pairs[::2], pairs[1::2], strict=False)
    )
    canonical = [p for p in pairs if p["order"] == 0]
    result["retro_evidence"] = dict(
        raw_pairs=len(pairs),
        canonical_pairs=len(canonical),
        swapped_pairs=int(swapped),
        consistent_labels=np.sum([p["consistent"] for p in canonical], axis=0).tolist() if canonical else [0] * 5,
        live_clips=sum(int(c["kind"] == 1) for c in clips),
        retro_clips=sum(int(c["kind"] == 0) for c in clips),
    )
    published = []
    for path in sorted((run / "pub").glob("sidecar-*.json")):
        side = read_json(path)
        version = int(path.stem.split("-")[-1])
        blob = run / "pub" / f"blob-{version}.bin"
        size, digest = (blob.stat().st_size if blob.exists() else 0), None
        if blob.exists():
            h = hashlib.sha256()
            with blob.open("rb") as handle:
                for chunk in iter(lambda: handle.read(8 << 20), b""):
                    h.update(chunk)
            digest = h.hexdigest()
        published.append(
            dict(
                sidecar=side,
                bytes=size,
                sha256=digest,
                aligned=side.get("version") == version
                and size > 0
                and size == 2 * (side.get("params", 0) + side.get("assessor_params", 0)),
                measured_approval=side.get("anchor_n", 0) > 0
                and side.get("anchor_rise", float("inf"))
                < cfg["anchors"]["max_kl_rise"] * side.get("anchor_baseline_kl", 0) + 1e-7,
            )
        )
    applied = [] if actor_ref is None else [dict(t=t, time=wall, sidecar=sc) for t, wall, sc in actor_ref.sidecars]
    result["published_snapshots"], result["applied_publishes"] = published, applied
    stats, retro = result["learner_stats"], result["retro_evidence"]
    checks = dict(
        runtime_clean="runtime_error" not in result and result.get("rc") == [0, 0] and not errors,
        actual_teacher_requests=any(r.get("ok") and r.get("prompt_tokens", 0) > 0 for r in requests),
        teacher_runtime=bool(result["teacher_report"].get("counts", {}).get("LIVE", {}).get("ok", 0)),
        concurrent_request_ticks=result["concurrent_request_ms"].get("n", 0) > 0,
        actual_swapped_retro=len(pairs) > 0 and swapped == len(canonical) and len(pairs) == 2 * swapped,
        consistent_retro_labels=bool(sum(retro["consistent_labels"])) and stats.get("consistent_pair_batches", 0) > 0,
        stream_batches=all(
            stats.get(name, 0) > 0
            for name in (
                "labeled_batches",
                "labeled_live_clips",
                "labeled_retro_clips",
                "hud_batches",
                "idm_batches",
                "kappa_batches",
            )
        ),
        override_activity=any(result["actor_stats"].get("override_fractions", [])),
        approved_publish=any(
            p["aligned"] and p["measured_approval"] and any(a["sidecar"] == p["sidecar"] for a in applied)
            for p in published
        ),
    )
    result["smoke_requirements"], result["smoke_pass"] = {k: bool(v) for k, v in checks.items()}, all(checks.values())
    (run / "smoke.json").write_text(json.dumps(result, indent=2))
    result = rehydrate_evidence(run, server)
    print(json.dumps(result, indent=2), flush=True)
    return result["smoke_pass"]


if __name__ == "__main__":
    passed = smoke(
        sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10, sys.argv[3] if len(sys.argv) > 3 else None
    )
    raise SystemExit(0 if passed else 1)
