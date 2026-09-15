from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from couch.learn.trainer import Trainer
from couch.student.model import PERCEPTION


@pytest.mark.parametrize("count", [1, 9, 64])
def test_semantic_eval_bounds_batches_preserves_weighted_metrics_without_graphs(count):
    bi, width = 2, 5
    ticks = np.arange(count * width).reshape(count, width)
    valid_ticks = ticks[:, bi:]
    target = np.stack([np.ones_like(valid_ticks), np.full_like(valid_ticks, 2)], -1).astype(np.float32)
    iv, cv = valid_ticks % 4 != 0, valid_ticks % 3 == 0
    lab = dict(
        ledger_in=np.zeros((count, width - bi, 1, 1), np.float32),
        ledger_mask=np.ones((count, width - bi, 1), np.uint8),
        ledger_flags=np.zeros((count, width - bi, 1), np.float32),
        intent_valid=iv,
        contract_valid=cv,
        e_g_next=target,
        type=(valid_ticks + (valid_ticks % 5 == 0)) % 2,
        succ=(valid_ticks + (valid_ticks % 2 == 0)) % 3,
    )
    win = dict(t=ticks, goal_instance_id=ticks)
    calls, graphs = [], {("training",): object()}

    def burnin(parts, graph=True):
        calls.append((len(parts[0][0]["t"]), graph, torch.is_grad_enabled()))
        return dict(hz=parts[0][0]["t"].float()[..., None])

    def semantic(hz, goal, ledger, flags, force):
        ids = hz[:, 0].long()
        return dict(
            intent=torch.stack([torch.ones_like(ids), ids % 3 - 1], -1).float(),
            type=F.one_hot(ids % 2, 2),
            success=F.one_hot(ids % 3, 3),
        )

    trainer = SimpleNamespace(
        providers={"semantic_holdout": lambda: (win, lab, count)},
        student=SimpleNamespace(ledger=lambda x, mask: x[:, 0], sem_forward=semantic),
        lc={"burnin": bi},
        device=torch.device("cpu"),
        burnin=burnin,
        metrics={},
        graphs=graphs,
        replay=SimpleNamespace(goal_inputs=lambda ids: np.zeros((*ids.shape, 256), np.float32)),
    )
    Trainer.semantic_eval(trainer)
    prediction = np.stack([np.ones_like(valid_ticks), valid_ticks % 3 - 1], -1)
    cos = (prediction * target).sum(-1) / np.linalg.norm(prediction, axis=-1) / np.linalg.norm(target, axis=-1)
    assert trainer.metrics["intent_cos"] == pytest.approx(cos[iv].mean(), abs=1e-7)
    assert trainer.metrics["contract_type_acc"] == pytest.approx(((valid_ticks % 2) == lab["type"])[cv].mean())
    assert trainer.metrics["contract_success_acc"] == pytest.approx(((valid_ticks % 3) == lab["succ"])[cv].mean())
    assert trainer.metrics["intent_switches"] == count
    assert sum(n for n, _, _ in calls) == count
    assert all(n <= 4 and not graph and not grad for n, graph, grad in calls)
    assert trainer.graphs is graphs and len(graphs) == 1


def test_burnin_eager_bypasses_cache_without_changing_default_training_path():
    d = {k: torch.zeros(2, 3, 1) for k in PERCEPTION + ("a", "t")}
    d["hz0"] = torch.zeros(2, 2)
    calls = []
    trainer = SimpleNamespace(
        student=SimpleNamespace(d_h=1),
        core=lambda inputs: calls.append("eager") or inputs,
        graphed=lambda name, fn, params, inputs: calls.append(name) or inputs,
    )
    eager = Trainer.burnin(trainer, [(d, slice(None))], graph=False)
    graphed = Trainer.burnin(trainer, [(d, slice(None))])
    assert calls == ["eager", "core"]
    assert eager.keys() == graphed.keys()
    for key in eager:
        torch.testing.assert_close(eager[key], graphed[key])


def test_cache_stats_cpu_reports_retained_shapes_without_cuda_queries(monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *args: pytest.fail("CPU stats touched CUDA"))
    trainer = SimpleNamespace(
        graphs={
            ("core", False, None): object(),
            ("core", False, torch.bfloat16): object(),
            ("wm", True, torch.bfloat16): object(),
        },
        host={0: torch.empty(3, dtype=torch.float32)},
        devb={0: torch.empty(5, dtype=torch.float16)},
        device=torch.device("cpu"),
    )
    assert Trainer.cache_stats(trainer) == dict(
        graph_count=3, core_graph_count=2, fp32_core_graph_count=1, host_cache_bytes=12, device_cache_bytes=10
    )
