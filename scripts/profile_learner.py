import argparse
import json
import time
from functools import wraps
from pathlib import Path
from threading import local

import numpy as np
import torch

from couch.adapter.sm64 import SPEC
from couch.assessor.psi_kappa import Assessor
from couch.configs import load
from couch.learn import rewards, streams
from couch.learn.trainer import Trainer
from couch.memory.replay import Replay
from couch.runtime.learner import providers, ready
from couch.student.model import Student


def stats(values):
    return dict(
        mean=float(np.mean(values)),
        **dict(zip(("p50", "p90", "max"), np.percentile(values, [50, 90, 100]), strict=True)),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--device")
    p.add_argument("--threads", type=int)
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--updates", type=int, default=20)
    p.add_argument("--profile", type=int, default=3)
    args = p.parse_args()
    run, output, cfg = args.run.resolve(), args.output.resolve(), load("sm64")
    if run == output or run in output.parents:
        p.error("Output must be outside the recorded run")
    if not (run / "pub" / "STOP").exists():
        p.error("Stop the recorded run before profiling it")
    if min(args.warmup, args.updates, args.profile) < 1:
        p.error("Warmup, measured, and profiler update counts must be positive")
    checkpoint = args.checkpoint
    if checkpoint is None:
        marker = run / "checkpoints" / "checkpoint.json"
        meta = (
            json.loads(marker.read_text())
            if marker.exists()
            else json.loads(marker.with_name("snapshots.json").read_text())[-1]
        )
        checkpoint = marker.parent / meta["file"]
    checkpoint = checkpoint.resolve()
    experiment = run / "experiment.json"
    if experiment.exists() and json.loads(experiment.read_text()).get("tracker_matching") == "unwhitened":
        cfg["perception"]["tracker"]["unwhitened_matching"] = True
    replay = Replay.open(run / "replay")
    if not ready(replay, cfg):
        p.error("Replay has no eligible training window")
    inputs = [*replay.root.iterdir(), run / "map" / "snapshot.npz", run / "hud_schema.json", checkpoint]
    before = {str(f): (f.stat().st_size, f.stat().st_mtime_ns) for f in inputs if f.is_file()}
    dev = torch.device(args.device or cfg["runtime"]["learner_device"])
    if dev.type != "cuda":
        p.error("This measures the CUDA learner")
    torch.cuda.set_device(dev)
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    w, h = cfg["adapter"]["framebuffer"]
    student = Student(
        w * h // 256, h // 16, w // 16, SPEC.factors, cfg["student"], cfg["perception"]["idm"]["hidden"]
    ).to(dev)
    tr = Trainer(student, Assessor().to(dev), replay, cfg, dev, providers(run, cfg, replay, np.random.default_rng(0)))
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    tr.load_state_dict(saved["state"])
    tr.approved.state, tr.approved.sidecar, tr.approved.blob = saved["state"], saved["sidecar"], saved["blob"]
    tr.approved.blocked = False
    tr.counters.update(saved["counters"])
    start_step, start_counters = tr.step, tr.counters.copy()
    samples, phases, updates = [], [], []
    stage, index = "warmup", 0
    originals, context = [], local()

    def wrap(owner, name, gpu=False, label=None):
        fn = owner[name] if isinstance(owner, dict) else getattr(owner, name)
        originals.append((owner, name, fn))

        @wraps(fn)
        def timed(*xs, **kw):
            if name == "pin" and len(xs[1]) != 2:
                return fn(*xs, **kw)
            if name == "sample":
                context.sample = stage, index, tr.n_sampled
            phase, i, sample_id = getattr(context, "sample", (stage, index, None))
            start, cpu = time.perf_counter(), time.thread_time()
            events = [torch.cuda.Event(enable_timing=True) for _ in range(2)] if gpu else None
            if events is not None:
                events[0].record()
            with torch.profiler.record_function("couch/" + (label or name)):
                value = fn(*xs, **kw)
            if events is not None:
                events[1].record()
            row = dict(
                stage=phase,
                index=i,
                sample_id=sample_id,
                start_s=start,
                wall_ms=(time.perf_counter() - start) * 1000,
                thread_cpu_ms=(time.thread_time() - cpu) * 1000,
            )
            if name == "sample":
                samples.append(row)
                del context.sample
            else:
                phases.append(dict(row, name=label or name, events=events))
            return value

        if isinstance(owner, dict):
            owner[name] = timed
        else:
            setattr(owner, name, timed)

    def update(i):
        nonlocal index
        index = i
        step, full, graphs = tr.step, tr.counters["full_updates"], len(tr.graphs)
        started = time.perf_counter()
        loss = tr.update()
        row = dict(stage=stage, index=index, step=step, wall_ms=(time.perf_counter() - started) * 1000)
        row.update(
            full_updates=tr.counters["full_updates"] - full,
            graph_captures=len(tr.graphs) - graphs,
            total=loss.get("total"),
        )
        updates.append(row)
        print(json.dumps(row), flush=True)

    output.mkdir(parents=True, exist_ok=True)
    report = dict(
        run=str(run),
        checkpoint=str(checkpoint),
        replay_ticks=len(replay),
        approved_step=start_step,
        device=torch.cuda.get_device_name(dev),
        threads=torch.get_num_threads(),
        torch=torch.__version__,
        B=tr.lc["B"],
        T=tr.lc["T"],
        burnin=tr.lc["burnin"],
        open_starts=tr.open_starts,
        w_im=tr.w_im,
        H_eff=tr.H_eff,
        timing=(
            "Uncapped updates; sample IDs join CPU stages. Nested spans overlap; CUDA spans include idle time. "
            "Thread CPU excludes other Torch threads."
        ),
    )
    print(json.dumps(report), flush=True)
    for name in ("sample", "pin", "rows"):
        wrap(tr, name)
    for name in ("sample_windows", "goal_inputs"):
        wrap(replay, name)
    for name in tr.providers:
        wrap(tr.providers, name, label="provider/" + name)
    wrap(rewards, "window", label="gather/window")
    wrap(streams, "features", label="gather/clip_features")
    try:
        for i in range(args.warmup):
            update(i)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        stage, started, full = "measure", time.perf_counter(), tr.counters["full_updates"]
        for i in range(args.updates):
            update(i)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        report.update(
            seconds=elapsed,
            calls_per_s=args.updates / elapsed,
            full_updates_per_s=(tr.counters["full_updates"] - full) / elapsed,
        )
        report.update(peak_gb=torch.cuda.max_memory_allocated() / 1e9, reserved_gb=torch.cuda.memory_reserved() / 1e9)
        stage = "profile"
        for name in (
            "burnin",
            "parts",
            "main",
            "labeled",
            "skill",
            "idm",
            "step_groups",
            "evaluate",
            "anchor_check",
            "evaluate_idm",
            "skill_probe",
        ):
            wrap(tr, name, gpu=True)
        wrap(torch.autograd, "backward", gpu=True)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            for i in range(args.profile):
                with torch.profiler.record_function("couch/update"):
                    update(i)
                prof.step()
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(output / "trace.json"))
        (output / "operators.txt").write_text(prof.key_averages().table(sort_by="self_device_time_total", row_limit=80))
    finally:
        tr.pool.shutdown(wait=True)
        torch.cuda.synchronize()
        for owner, name, fn in originals:
            if isinstance(owner, dict):
                owner[name] = fn
            else:
                setattr(owner, name, fn)
        for row in phases:
            events = row.pop("events")
            if events is not None:
                row["cuda_span_ms"] = events[0].elapsed_time(events[1])
        after = {f: (Path(f).stat().st_size, Path(f).stat().st_mtime_ns) for f in before}
        report.update(input_metadata_unchanged=before == after, updates=updates, samples=samples, phases=phases)
        report["counters"] = {k: v - start_counters.get(k, 0) for k, v in tr.counters.items()}
        report["sample_ms"] = {
            s: stats([r["wall_ms"] for r in samples if r["stage"] == s])
            for s in ("warmup", "measure", "profile")
            if any(r["stage"] == s for r in samples)
        }
        report["phase_ms"] = {
            n: {
                k: stats([r[k] for r in phases if r["name"] == n and r["stage"] == "profile"])
                for k in ("wall_ms", "thread_cpu_ms", "cuda_span_ms")
                if any(r["name"] == n and r["stage"] == "profile" and k in r for r in phases)
            }
            for n in sorted({r["name"] for r in phases})
        }
        (output / "report.json").write_text(json.dumps(report, indent=2))
        print(
            json.dumps({k: v for k, v in report.items() if k not in ("updates", "samples", "phases", "counters")}),
            flush=True,
        )


if __name__ == "__main__":
    main()
