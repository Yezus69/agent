"""Closed loop. Each lane always owns the same twin and the same KV rows."""
import argparse
import os
from contextlib import ExitStack
from time import perf_counter as clock

import numpy as np
import torch
from brain import Brain, MEM
from worlds import Worlds, GAMES, FAST, _bridge


@torch.inference_mode()
def run(a, stack):
    n = a.batch
    games = FAST if a.fast_games else GAMES
    print(torch.cuda.get_device_name(), torch.__version__, "CPUs", len(os.sched_getaffinity(0)),
          "games", games, vars(a), flush=True)
    cpus = sorted(os.sched_getaffinity(0))
    if not a.unpinned:
        # Twins inherit the other CPUs. Keep their wakeups off the controller.
        stack.callback(os.sched_setaffinity, 0, cpus)
        os.sched_setaffinity(0, cpus[1:])
    groups = []
    for i in range(a.groups):
        b = Brain(n, kv=a.kv, dice=True, shared=groups[0][0] if i else None)
        w = Worlds(n, offset=i*n, games=games)
        stack.callback(w.close)
        host = torch.empty((n, 384), pin_memory=True)
        x = host.numpy()
        w.gather(x)
        groups.append((b, w, host, x))

    if not a.unpinned:
        os.sched_setaffinity(0, cpus[:1])
    for b, *_ in groups:
        assert all(q is r for q, r in zip(b.parameters(), groups[0][0].parameters()))
    pads = torch.empty((n, 18), pin_memory=True)
    p = pads.numpy()
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    stream = torch.cuda.current_stream()
    print("Weights", b.weights, "lanes", n*a.groups, flush=True)

    def measure(seconds, warm=0):
        # Start and end with all games idle. Drain once per phase, not per round.
        resets = sum(w.resets for _, w, _, _ in groups)
        initial = np.vstack([x[:, 4:7] for _, _, _, x in groups])
        samples = []
        # Compare successive positions once per 32 rounds, separately per game.
        previous = np.empty_like(initial)
        changes = np.zeros(len(initial), dtype=int)
        wait = net = post = 0.
        rounds = 0
        before = _bridge.wait_seconds()
        start = clock()
        while rounds < warm or clock() - start < seconds:
            for i, (b, w, host, x) in enumerate(groups):
                t = clock()
                if rounds:
                    w.gather(x)
                u = clock()
                sample = rounds % 32 == 5
                if sample:
                    ev[0].record()
                b.x.copy_(host, non_blocking=True)
                if sample:
                    ev[1].record()
                y = b.step(b.x)
                if sample:
                    ev[2].record()
                pads.copy_(y, non_blocking=True)
                if sample:
                    ev[3].record()
                stream.synchronize()  # pad must be on CPU before posting
                v = clock()
                w.press(p)
                post += clock() - v
                net += v - u
                wait += u - t
                rows = slice(i*n, (i+1)*n)
                if rounds % 32 == 4:
                    previous[rows] = x[:, 4:7]
                if sample:
                    changes[rows] += (np.abs(x[:, 4:7] - previous[rows]) > 1e-4).any(axis=1)
                    samples.append([j.elapsed_time(k) for j, k in zip(ev, ev[1:])])
                    if not np.isfinite(p).all() or np.abs(p).max() > 1:
                        raise ValueError("invalid gamepad")
            rounds += 1
        t = clock()
        for _, w, _, x in groups:
            w.gather(x)
        end = clock()
        wait += end - t
        elapsed = end - start
        sem = _bridge.wait_seconds() - before
        count = n * a.groups * rounds
        moved = np.any(initial != np.vstack([x[:, 4:7] for _, _, _, x in groups]), axis=1)
        print(f"{'Warm' if warm else 'Measured'} {count} completed / {elapsed:.6f}s = "
              f"{count/elapsed:.1f} moments/s, {rounds} per game, "
              f"resets {sum(w.resets for _, w, _, _ in groups) - resets}, "
              f"changed xyz {moved.sum()}/{len(moved)}", flush=True)
        print(f"Wall wait {sem/elapsed:.2%}, gather+reset {(wait-sem)/elapsed:.2%}, inference incl transfers+sync {net/elapsed:.2%}, "
              f"post {post/elapsed:.2%}, other {1-(wait+net+post)/elapsed:.2%}", flush=True)
        if samples:
            rates = changes * (100*a.groups / len(samples))
            print("Player xyz changed on sampled steps (%)",
                  {g: round(float(rates[j::len(games)].mean()), 1) for j, g in enumerate(games)}, flush=True)
            print("CUDA sample mean us/batch [upload, brain, download]",
                  (1000*np.mean(samples, axis=0)).round(2), flush=True)

    measure(0, a.warm)
    for b, *_ in groups:
        assert b.t.item() == a.warm and b.known.sum().item() == n * min(a.warm, MEM)
        if a.warm >= MEM:
            b.full()
    stream.synchronize()
    measure(a.seconds)
    output = torch.cat([b.out for b, *_ in groups]).cpu().numpy()
    print(f"Last pads: mean |stick| {np.abs(output[:, :4]).mean():.3f}, "
          f"mean button {output[:, 4:].mean():.3f}, distinct pads {len(np.unique(output, axis=0))}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--batch", type=int, default=36)
    cli.add_argument("--groups", type=int, default=4)
    cli.add_argument("--kv", type=int, choices=[1, 6], default=1)
    cli.add_argument("--fast-games", action="store_true")
    cli.add_argument("--unpinned", action="store_true")
    cli.add_argument("--warm", type=int, default=MEM)
    cli.add_argument("--seconds", type=float, default=21)
    args = cli.parse_args()
    if min(args.batch, args.groups, args.seconds, args.warm) <= 0 or args.batch*args.groups < len(GAMES):
        cli.error("use positive arguments and enough lanes for all games")
    torch.set_num_threads(1)
    with ExitStack() as stack:
        run(args, stack)
