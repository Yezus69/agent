import numpy as np
import pytest
import torch

from couch.configs import load
from couch.perception.tracker import Tracker
from couch.perception.tracker_gpu import GPUTracker

CFG, R, C = load("sm64")["perception"]["tracker"], 15, 20
TEMPLATE = np.eye(1, 128, dtype=np.float32)[0]


def frame(*regions):
    f = np.zeros((R, C, 128), np.float32)
    f[..., 1] = 1
    for rows, cols in regions:
        f[rows, cols] = TEMPLATE
    return f.reshape(R * C, 128)


@pytest.fixture
def device():
    ids = [i for i in range(torch.cuda.device_count()) if "4090" in torch.cuda.get_device_name(i)]
    if not ids:
        pytest.skip("RTX 4090 required")
    torch.cuda.set_device(ids[-1])
    return torch.device("cuda", ids[-1])


def compare(cpu, gpu, t):
    gpu.sync(gpu.s.cpu().numpy(), gpu.hist.cpu().numpy(), gpu.counters.cpu().numpy(), t)
    for key in ("cx", "cy", "area", "conf", "low", "lost", "changed", "last_dir", "area_hist"):
        assert np.allclose(getattr(cpu, key), getattr(gpu, key), atol=2e-6), key
    assert np.array_equal(cpu.reacquired, gpu.reacquired)
    assert np.array_equal(cpu.counts, gpu.counts)


def test_gpu_tracker_matching_scale_replay_and_capture(device):
    scale = np.geomspace(0.01, 10, 128).astype(np.float32)
    rng = np.random.default_rng(18)
    raw = rng.standard_normal((R * C, 128)).astype(np.float32)
    template = raw.reshape(R, C, 128)[6:9, 3:6].mean((0, 1))
    frames = [raw + rng.standard_normal(raw.shape).astype(np.float32) * 0.01 for _ in range(6)]
    cpu, gpu = Tracker(CFG | {"matching_scale": scale.tolist()}, R, C), GPUTracker(CFG, R, C, device)
    pointer = gpu.scale.data_ptr()
    f, tick = torch.zeros_like(gpu.ring[0]), torch.zeros((), dtype=torch.int64, device=device)
    stream = torch.cuda.Stream(device)
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        gpu.update(f, tick)
    torch.cuda.current_stream().wait_stream(stream)
    gpu.set_scale(scale)
    assert gpu.scale.data_ptr() == pointer
    for t, features in enumerate(frames):
        if t == 5:
            torch.cuda.synchronize(device)
            cpu.set(0, template, (4.5 / C, 7.5 / R), 0, frames.__getitem__)
            gpu.set(0, template, (4.5 / C, 7.5 / R), 0)
        f.copy_(torch.as_tensor(features, device=device))
        tick.fill_(t)
        graph.replay()
        cpu.update(features, t)
    compare(cpu, gpu, 5)
    np.testing.assert_array_equal(gpu.tpl.cpu().numpy()[0], template)
    np.testing.assert_array_equal(gpu.ring[5].cpu().numpy(), frames[5])


def test_gpu_tracker_local_component_and_reacquisition(device):
    cpu, gpu = Tracker(CFG, R, C), GPUTracker(CFG, R, C, device)
    assert gpu.n == len(gpu.conf) == len(gpu.last_dir) and not (gpu.active.any() or gpu.changed.any())
    center = (4.5 / C, 7.5 / R)
    cpu.set(0, TEMPLATE, center, -1, None)
    gpu.set(0, TEMPLATE, center, -1)
    frames = [frame((slice(6, 9), slice(3, 6)), (slice(2, 5), slice(12, 15)), (9, 6))]
    frames += [frame((7, 15), (2, 15))] * 20 + [frame()] * 20
    frames += [frame((slice(6, 9), slice(13, 16)))]
    for t, f in enumerate(frames):
        cpu.update(f, t)
        gpu.update(torch.as_tensor(f, device=device), torch.tensor(t, device=device))
        compare(cpu, gpu, t)
        if t == 0:
            assert gpu.area[0] == np.float32(9 / (R * C))
        if t == 20:
            assert gpu.lost[0] and not gpu.reacquired[0] and gpu.conf[0] == 0
    assert gpu.reacquired[0] and not gpu.lost[0] and gpu.counts[-1] == 1


def test_gpu_tracker_delayed_replay_and_capture(device):
    cpu, gpu = Tracker(CFG, R, C), GPUTracker(CFG, R, C, device)
    frames = [frame((7, 4 + min(t, 11)), (2, 2)) for t in range(121)]
    f, tick = torch.empty((R * C, 128), device=device), torch.zeros((), dtype=torch.int64, device=device)
    stream = torch.cuda.Stream(device)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        gpu.update(f, tick)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        gpu.update(f, tick)
    for t, features in enumerate(frames[:120]):
        f.copy_(torch.as_tensor(features, device=device))
        tick.fill_(t)
        graph.replay()
        cpu.update(features, t)
    gpu.sync(gpu.s.cpu().numpy(), gpu.hist.cpu().numpy(), gpu.counters.cpu().numpy(), 119)
    center = (4.5 / C, 7.5 / R)
    cpu.set(0, TEMPLATE, center, 0, frames.__getitem__)
    gpu.set(0, TEMPLATE, center, 0)
    assert not gpu.s.cpu().numpy()[:, 8].any()
    f.copy_(torch.as_tensor(frames[120], device=device))
    tick.fill_(120)
    graph.replay()
    cpu.update(frames[120], 120)
    compare(cpu, gpu, 120)
    assert gpu.lost[0] and gpu.counts[0] == 1
    gpu.clear_all()
    cpu.clear_all()
    center = (15.5 / C, 7.5 / R)
    cpu.set(0, TEMPLATE, center, 118, frames.__getitem__)
    gpu.set(0, TEMPLATE, center, 118)
    f.copy_(torch.as_tensor(frame(), device=device))
    for t in range(121, 141):
        cpu.update(frame(), t)
        tick.fill_(t)
        graph.replay()
        compare(cpu, gpu, t)
    assert gpu.lost[0] and gpu.changed[0] and gpu.counts[0] == 21
    gpu.clear_all()
    cpu.clear_all()
    tick.fill_(141)
    graph.replay()
    cpu.update(frame(), 141)
    compare(cpu, gpu, 141)
    assert not gpu.active.any() and not gpu.tpl.cpu().numpy().any()


def test_gpu_tracker_multiple_pending_boxes_replay_oldest_ring_frame(device):
    cpu, gpu = Tracker(CFG, R, C), GPUTracker(CFG, R, C, device)
    frames = [frame((7, 4 + (t // 10) % 4), (2, 15)) for t in range(102)]
    f = torch.zeros(R * C, 128, device=device)
    tick = torch.zeros((), dtype=torch.int64, device=device)
    other = next(
        (i for i in range(torch.cuda.device_count()) if i != device.index and "4090" in torch.cuda.get_device_name(i)),
        None,
    )
    if other is not None:
        with torch.cuda.device(other), pytest.raises(ValueError, match="tracker device"):
            gpu.update(f, tick)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(graph, stream=stream):
        gpu.update(f, tick)
    torch.cuda.current_stream().wait_stream(stream)
    for t in range(101):
        f.copy_(torch.tensor(frames[t], device=device))
        tick.fill_(t)
        graph.replay()
        cpu.update(frames[t], t)
    gpu.sync(gpu.s.cpu().numpy(), gpu.hist.cpu().numpy(), gpu.counters.cpu().numpy(), 100)
    for j in range(gpu.n):
        center = (4.5 / C, 7.5 / R) if j % 2 == 0 else (15.5 / C, 2.5 / R)
        cpu.set(j, TEMPLATE, center, 0, frames.__getitem__)
        gpu.set(j, TEMPLATE, center, 0)
    f.copy_(torch.tensor(frames[101], device=device))
    tick.fill_(101)
    graph.replay()
    cpu.update(frames[101], 101)
    compare(cpu, gpu, 101)
    before = gpu.counts.copy()
    tick.fill_(102)
    graph.replay()
    cpu.update(frames[101], 102)
    compare(cpu, gpu, 102)
    assert gpu.counts[0] - before[0] == gpu.n
