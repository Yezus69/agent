import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, VJEPA2Model

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def sync(dev):
    torch.cuda.synchronize(dev)


def bench_fn(fn, dev, warmup=10, iters=60):
    for _ in range(warmup):
        fn()
    sync(dev)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        sync(dev)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    n = len(times)
    return {
        "p50_ms": round(times[n // 2], 3),
        "p95_ms": round(times[int(n * 0.95)], 3),
        "p99_ms": round(times[int(n * 0.99)], 3),
        "mean_ms": round(sum(times) / n, 3),
    }


def make_graph(fn, x_in, dev):
    s = torch.cuda.Stream(dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.inference_mode(), torch.cuda.stream(s):
        for _ in range(3):
            out = fn(x_in)
    torch.cuda.current_stream(dev).wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.inference_mode(), torch.cuda.graph(g, stream=s):
        static_out = fn(x_in)
    return g, static_out


def run_device(dev_str):
    dev = torch.device(dev_str)
    name = torch.cuda.get_device_name(dev)
    print(f"\n=== {dev_str}: {name} ===", flush=True)
    results = {"device": dev_str, "gpu": name, "dinov3": {}, "vjepa2": {}}

    dino = AutoModel.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m", dtype=torch.float32).to(dev, torch.bfloat16).eval().requires_grad_(False)
    for b in (1, 16, 32):
        x = torch.randn(b, 3, 240, 320, device=dev, dtype=torch.bfloat16)
        with torch.inference_mode():
            eager = bench_fn(lambda: dino(pixel_values=x).last_hidden_state, dev)
            g, _ = make_graph(lambda t: dino(pixel_values=t).last_hidden_state, x, dev)
            graph = bench_fn(lambda: g.replay(), dev)
        results["dinov3"][f"B{b}_240x320"] = {"eager": eager, "cuda_graph": graph}
        print(f"  DINOv3 B={b} 240x320: eager p50={eager['p50_ms']}ms  graph p50={graph['p50_ms']}ms p99={graph['p99_ms']}ms", flush=True)
    del dino
    torch.cuda.empty_cache()

    vjepa = VJEPA2Model.from_pretrained("facebook/vjepa2-vitl-fpc64-256", dtype=torch.float32).to(dev, torch.bfloat16).eval().requires_grad_(False)
    enc = vjepa.encoder
    for hw in ((256, 256), (192, 256)):
        for t in (2, 4, 8, 16):
            for b in (1, 16):
                if b == 16 and t == 16 and hw == (256, 256):
                    pass
                x = torch.randn(b, t, 3, hw[0], hw[1], device=dev, dtype=torch.bfloat16)
                try:
                    with torch.inference_mode():
                        out = vjepa(pixel_values_videos=x, skip_predictor=True).last_hidden_state
                        eager = bench_fn(lambda: vjepa(pixel_values_videos=x, skip_predictor=True).last_hidden_state, dev, warmup=5, iters=30)
                        try:
                            g, _ = make_graph(lambda v: vjepa(pixel_values_videos=v, skip_predictor=True).last_hidden_state, x, dev)
                            graph = bench_fn(lambda: g.replay(), dev, warmup=5, iters=30)
                        except Exception as ge:
                            graph = {"error": str(ge)}
                    key = f"B{b}_T{t}_{hw[0]}x{hw[1]}"
                    results["vjepa2"][key] = {"out_shape": list(out.shape), "eager": eager, "cuda_graph": graph}
                    gp = graph.get("p50_ms", "err")
                    gp99 = graph.get("p99_ms", "err")
                    print(f"  V-JEPA2 {key} out={tuple(out.shape)}: eager p50={eager['p50_ms']}ms  graph p50={gp}ms p99={gp99}ms", flush=True)
                except Exception as e:
                    print(f"  V-JEPA2 B{b}_T{t}_{hw[0]}x{hw[1]} FAILED: {e}", flush=True)
                    results["vjepa2"][f"B{b}_T{t}_{hw[0]}x{hw[1]}"] = {"error": str(e)}

    # End-to-end streaming preprocess (uint8 240x320 -> resize -> norm -> ring buffer -> V-JEPA2 forward)
    raw = torch.randint(0, 255, (1, 240, 320, 3), dtype=torch.uint8)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=torch.bfloat16).view(1, 1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=torch.bfloat16).view(1, 1, 3, 1, 1)
    for t in (4, 8, 16):
        ring = torch.zeros(1, t, 3, 256, 256, device=dev, dtype=torch.bfloat16)
        tmp = torch.zeros(1, t - 1, 3, 256, 256, device=dev, dtype=torch.bfloat16)
        g, _ = make_graph(lambda v: vjepa(pixel_values_videos=v, skip_predictor=True).last_hidden_state, ring, dev)
        def stream_step():
            f = raw.to(dev, non_blocking=True).permute(0, 3, 1, 2).to(torch.float32).div_(255.0)
            f = F.interpolate(f, (256, 256), mode="bilinear", align_corners=False)
            f = (f.to(torch.bfloat16).unsqueeze(1) - mean) / std
            tmp.copy_(ring[:, 1:])
            ring[:, :-1].copy_(tmp)
            ring[:, -1:].copy_(f)
            g.replay()
        with torch.inference_mode():
            st = bench_fn(stream_step, dev, warmup=10, iters=50)
        results["vjepa2"][f"stream_B1_T{t}_256x256"] = st
        print(f"  V-JEPA2 STREAM E2E (CPU uint8 -> GPU -> graph) T={t} 256x256: p50={st['p50_ms']}ms p95={st['p95_ms']}ms p99={st['p99_ms']}ms", flush=True)

    del vjepa
    torch.cuda.empty_cache()
    return results


def main():
    out_dir = Path("runs/lab/H1-backbone/20261201")
    out_dir.mkdir(parents=True, exist_ok=True)
    all_res = {}
    for dev in ("cuda:0", "cuda:2"):
        all_res[dev] = run_device(dev)
    (out_dir / "latency.json").write_text(json.dumps(all_res, indent=2))
    print("\nSaved to", out_dir / "latency.json")


if __name__ == "__main__":
    main()
