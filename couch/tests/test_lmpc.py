import time
import torch

from couch.brain.geosem_eye import N_AFF
from couch.brain.lmpc import ACT_DIM, LatentMPCBrain, N_SENSE_LMPC, dense_affordance_prior


def test_lmpc_plan_speed_and_invariants():
    torch.manual_seed(0)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    brain = LatentMPCBrain(d_vis=32, d_mot=64, d=256, layers=2, heads=4, L=32, n_buttons=9, macro_h=4).to(dev).eval()
    B = 1
    allow = torch.tensor([1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=torch.bool, device=dev)
    st = brain.new_stream(B, device=dev, dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32)

    geo = torch.randn(B, 14, 14, 4, device=dev)
    aff = torch.softmax(torch.randn(B, 14, 14, N_AFF, device=dev), dim=-1)
    vis = torch.randn(B, 14, 14, 32, device=dev)
    mot = torch.randn(B, 8, 8, 64, device=dev)
    vjl = torch.randn(B, 8, 8, 64, device=dev)
    nov = torch.rand(B, 14, 14, device=dev)
    ppad = torch.zeros(B, 10, dtype=torch.long, device=dev); ppad[:, 0] = 12
    sense = torch.randn(B, N_SENSE_LMPC, device=dev)

    with torch.no_grad():
        for _ in range(5):
            with torch.autocast(dev.type, torch.bfloat16) if dev.type == "cuda" else torch.no_grad():
                c, z = brain.step_context(st, geo, aff, vis, mot, vjl, nov, ppad, sense)
                pad, act, score = brain.plan(z, c, allow, H=4, K=64)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        N_IT = 20
        for _ in range(N_IT):
            with torch.autocast(dev.type, torch.bfloat16) if dev.type == "cuda" else torch.no_grad():
                c, z = brain.step_context(st, geo, aff, vis, mot, vjl, nov, ppad, sense)
                pad, act, score = brain.plan(z, c, allow, H=4, K=64)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / N_IT

    assert pad.shape == (B, 10) and act.shape == (B, ACT_DIM)
    assert int(pad[:, 4:].sum()) == 0, "Disallowed buttons leaked in plan!"
    assert float(act[:, 5:].abs().max()) == 0.0, "Disallowed continuous buttons leaked!"
    if dev.type == "cuda":
        assert ms < 15.0, f"B=1 Latent MPC planning too slow: {ms:.2f} ms"


def test_lmpc_multistep_backward_and_ema():
    torch.manual_seed(1)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    brain = LatentMPCBrain(d_vis=32, d_mot=64, d=128, layers=2, heads=4, L=16, n_buttons=9, macro_h=4).to(dev)
    B = 4
    allow = torch.tensor([1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=torch.bool, device=dev)
    geo = torch.randn(B, 14, 14, 4, device=dev)
    aff = torch.softmax(torch.randn(B, 14, 14, N_AFF, device=dev), dim=-1)
    vis = torch.randn(B, 14, 14, 32, device=dev)
    mot = torch.randn(B, 8, 8, 64, device=dev)
    vjl = torch.randn(B, 8, 8, 64, device=dev)
    nov = torch.rand(B, 14, 14, device=dev)

    v_aff, haz_pk, haz_bot = dense_affordance_prior(aff)
    assert v_aff.shape == (B,) and haz_pk.shape == (B,) and haz_bot.shape == (B,)

    z0 = brain.encode_z(geo, aff, vis, mot, vjl, nov)
    c0 = torch.randn(B, 128, device=dev)
    a0, b_log = brain.prior_action(z0, c0, allow)
    z1, r_h, f_h, wmt_h, _ = brain.step_world(z0, c0, a0)
    q1, q2 = brain.q_values(z0, c0, a0)
    loss = z1.pow(2).mean() + r_h.pow(2).mean() + f_h.pow(2).mean() + wmt_h.pow(2).mean() + q1.pow(2).mean() + q2.pow(2).mean()
    loss.backward()
    for n, p in brain.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {n}"
    before = brain.enc_ema.fc.weight.clone()
    with torch.no_grad():
        brain.enc.fc.weight.add_(0.5)
    brain.update_ema(tau=0.1)
    assert float((brain.enc_ema.fc.weight - before).abs().max()) > 0.01

    # Regression guard: policy actor loss through q_ema MUST NOT leak gradients into Q1/Q2/world model!
    brain.zero_grad()
    a_pi, _ = brain.prior_action(z0.detach(), c0.detach(), allow)
    q1e, q2e = brain.q_values(z0.detach(), c0.detach(), a_pi, ema=True)
    (-torch.minimum(q1e, q2e).mean()).backward()
    assert brain.q1[1].weight.grad is None, "Actor loss leaked grad into q1!"
    assert brain.dyn_mlp[1].weight.grad is None, "Actor loss leaked grad into dyn_mlp!"
    assert brain.pi_xy.weight.grad is not None and torch.isfinite(brain.pi_xy.weight.grad).all()
