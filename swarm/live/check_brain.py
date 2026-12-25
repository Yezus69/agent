"""Does the ring say the same as reading the last MEM moments anew, beyond the point where it goes round? Does it hold 1,500, and forget?"""
import torch
import torch.nn.functional as F

from brain import Brain, SEES


@torch.inference_mode()
def anew(b, X):
    """The sticks at every moment, from all moments (n, T, SEES) at once, without any cache; each sees itself and the mem - 1 before it"""
    n, T = X.shape[:2]
    i = torch.arange(T, device="cuda")
    see = (i[:, None] >= i) & (i[:, None] - i < b.mem)
    a = (i[:, None] * b.freq)[None, None]
    turn = lambda z: torch.cat([(p := z.chunk(2, -1))[0] * a.cos() - p[1] * a.sin(), p[0] * a.sin() + p[1] * a.cos()], -1)
    f = lambda z, m: z.view(n, T, m, b.d).transpose(1, 2)
    h = b.eye(X.clamp(-1000, 1000) * 0.01)
    for l in range(len(b.q)):
        y = b.n1[l](h)
        q, k, v = turn(f(b.q[l](y), b.h)), turn(f(b.k[l](y), b.kv)).repeat_interleave(b.h // b.kv, 1), f(b.v[l](y), b.kv).repeat_interleave(b.h // b.kv, 1)
        w = ((q @ k.transpose(-1, -2)) / b.d**0.5).masked_fill(~see, -torch.inf).softmax(-1)
        h = h + b.o[l]((w @ v).transpose(1, 2).reshape(n, T, b.w))
        h = h + b.down[l](F.gelu(b.up[l](b.n2[l](h))))
    return b.hand(h)[..., :4].tanh()


for kv in (6, 1):
    X = torch.randn(3, 45, SEES, device="cuda") * 30
    b = Brain(3, kv=kv, mem=16, dtype=torch.float32)
    ring = torch.stack([b.step(X[:, t])[:, :4].clone() for t in range(45)], 1)
    off = (ring - anew(b, X)).abs().max().item()
    print(f"kv {kv}: ring of 16 against everything anew, 45 moments: largest difference {off:.1e}")
    assert off < 1e-4
    a, b = (Brain(3, kv=kv, mem=16, dtype=torch.float32) for _ in range(2))
    d = 0
    for t in range(45):
        if t == 21:
            b.full()  # from here on without a mask: the same must come out
        d = max(d, (a.step(X[:, t]) - b.step(X[:, t])).abs().max().item())
    print(f"kv {kv}: with a mask against without, once full: {d:.1e}")
    assert d < 1e-4
    # one layer, 1,500 moments: what lay 1,499 back still counts, 1,500 back no more; what came before a new beginning does not count
    b = Brain(4, kv=kv, layers=1, dtype=torch.float32)
    X = (torch.randn(1, 1520, SEES, device="cuda") * 30).repeat(4, 1, 1)
    X[1, 1519 - 1499] += 500
    X[2, 1519 - 1500] += 500
    X[3, 1000] += 500
    for t in range(1520):
        y = b.step(X[:, t], torch.tensor([0, 0, 0, t == 1510], device="cuda").bool()).clone()
    y2 = Brain(4, kv=kv, layers=1, dtype=torch.float32)
    for t in range(1510, 1520):
        z = y2.step(X[:, t]).clone()
    d = [(y[i, :4] - y[0, :4]).abs().max().item() for i in (1, 2)] + [(y[3, :4] - z[0, :4]).abs().max().item()]
    print(f"kv {kv}: changed 1,499 back {d[0]:.1e}, changed 1,500 back {d[1]:.1e}, begun anew against a fresh one {d[2]:.1e}")
    assert d[0] > 20 * max(d[1], 1e-7) and d[1] < 1e-5 and d[2] < 1e-4
print("all right")
