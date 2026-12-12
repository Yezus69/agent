"""Quick CPU unit test for G5SpatialNet grads and select_corridor_waypoint."""
import torch
import torch.nn.functional as F
from couch.brain.g5_spatial import G5SpatialNet, select_corridor_waypoint

def test_g5_spatial():
    net = G5SpatialNet(patch_dim=96, n_commands=12, n_goals=9, hidden=256)
    b, t = 4, 8
    p = F.normalize(torch.randn(b, t, 300, 96), dim=-1)
    d = torch.randn(b, t, 3, 15, 20)
    dd = torch.randn(b, t, 1, 15, 20)
    c = F.normalize(torch.randn(b, t, 768), dim=-1)
    wp_p = F.normalize(torch.randn(6, 300, 96), dim=-1)
    wp_d = torch.randn(6, 3, 15, 20)
    tk = select_corridor_waypoint(p[:, -1], wp_p, 0.68)
    assert tk.shape == (b,)
    z = net.encode_seq(p, d, dd, c)[:, -1]
    logits, done = net.forward_head(z, p[:, -1], d[:, -1], dd[:, -1], wp_p[tk], wp_d[tk], torch.randint(0, 9, (b,)))
    loss = F.cross_entropy(logits, torch.randint(0, 12, (b,))) + F.binary_cross_entropy_with_logits(done, torch.zeros(b))
    loss.backward()
    zeros = [n for n, pr in net.named_parameters() if pr.requires_grad and (pr.grad is None or pr.grad.abs().sum().item() == 0)]
    assert not zeros, f"Zero grads: {zeros}"
    print("test_g5_spatial PASSED (0 zero-grad params)")

if __name__ == "__main__":
    test_g5_spatial()
