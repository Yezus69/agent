"""Eyes with a memory. From pictures and what was pressed they say, now: where each marked thing is, how the body moves, whether it stands on something.

What a picture shows gets a distance along its own ray; how the camera moved is felt tick by tick; what was pointed at is carried along by plain geometry.
The net learns the distances, the motion and what geometry gets wrong: things that move, errors that add up, places seen again.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

GRID, REG, AGO, PIX = (15, 20), 8, 10, 256
ASINH = lambda x, s=0.5: torch.asinh(x / s)
SINH = lambda y, s=0.5: torch.sinh(y.clamp(-8, 8)) * s


# ---- the pretrained part, never trained here
class Retina(nn.Module):
    """A pretrained picture net; its layers are squeezed to `keep` numbers per patch by a fixed turn found on the first pictures."""

    def __init__(self, kind, device, keep=768):
        super().__init__()
        self.kind, self.keep = kind, keep
        if kind.startswith("da3"):
            from yard.pretrained import load_da3

            self.net = load_da3(device, dict(da3s="DA3-SMALL", da3b="DA3-BASE", da3l="DA3-LARGE")[kind])
            self.grid, self.hw = (17, 23), (238, 322)
        else:
            from transformers import AutoModel

            self.net = AutoModel.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m", dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
            self.grid, self.hw = (15, 20), (240, 320)
        self.net.requires_grad_(False)
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1), persistent=False)
        self.turns = self._pieces = None

    @torch.inference_mode()
    def layers(self, rgb):
        x = rgb.permute(0, 3, 1, 2).float() / 255
        if x.shape[-2:] != self.hw:
            x = F.interpolate(x, self.hw, mode="bilinear", antialias=True, align_corners=False)
        x = (x - self.mean) / self.std
        with torch.autocast("cuda", torch.bfloat16):
            if self.kind.startswith("da3"):
                return [a[0][:, 0] for a in self.net.backbone(x[:, None])[0]]
            o = self.net(x.to(torch.bfloat16), output_hidden_states=True).hidden_states
            skip = o[0].shape[1] - self.grid[0] * self.grid[1]
            return [o[i][:, skip:] for i in (3, 6, 9, 12)]

    def straight(self, rgb):
        """layers() without the model's own wrapping, so that it can become one piece with what comes after it"""
        if self.kind.startswith("da3"):
            return self.layers(rgb)
        x = ((rgb.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std).to(torch.bfloat16)
        out, at = [], self.net.rope_embeddings(x)
        x = self.net.embeddings(x)
        skip = x.shape[1] - self.grid[0] * self.grid[1]
        for i, layer in enumerate(self.net.model.layer):
            x = layer(x, position_embeddings=at)
            if i % 3 == 2:
                out.append(x[:, skip:])
        return out

    def compile(self):
        """Quicker, for one fixed number of pictures at a time."""
        self._pieces = torch.compile(lambda rgb: self.pack(self.straight(rgb), rgb), dynamic=False)

    @torch.inference_mode()
    def fit(self, rgb):
        """Find the turns: the directions in which each layer varies most over these pictures."""
        out = []
        for z in self.layers(rgb):
            z = z.float().flatten(0, 1)
            z = z[torch.randperm(len(z), device=z.device)[:60000]]
            m, s = z.mean(0), z.std(0).clamp_min(1e-4)
            z = (z - m) / s
            _, v = torch.linalg.eigh((z.T @ z / len(z)).double())
            v = v.flip(-1)[:, : self.keep // 4].float()
            out.append((m, s, v, (z @ v).std().clamp_min(1e-4)))
        self.turns = out

    @torch.inference_mode()
    def forward(self, rgb):
        """(n,240,320,3) uint8 -> (n, patches, keep + PIX) half precision: what each patch is, then its grey pixels, for fine motion"""
        return self._pieces(rgb) if self._pieces else self.pack(self.layers(rgb), rgb)

    def pack(self, z, rgb):
        grey = rgb.float().mean(-1)[:, None]
        grey = (grey - grey.mean((-1, -2), keepdim=True)) / (grey.std((-1, -2), keepdim=True) + 8)
        if grey.shape[-2:] != (size := (self.grid[0] * 16, self.grid[1] * 16)):
            grey = F.interpolate(grey, size, mode="bilinear", align_corners=False)
        return torch.cat([*((((a.float() - m) / s) @ v / q).clamp(-12, 12) for a, (m, s, v, q) in zip(z, self.turns)), F.pixel_unshuffle(grey, 16).flatten(2).transpose(1, 2)], -1).half()


# ---- plain geometry. A heading frame: right, forward (where the camera looks, laid flat), up.
def ray_of(uv, tilt):
    """The way a spot of the picture lies, length one, in the heading frame. tilt: pitch, roll, how wide the picture is from top to bottom (radians)."""
    p, r, t = tilt[..., 0], tilt[..., 1], (tilt[..., 2].clamp(0.2, 2.6) / 2).tan()
    a, b = (uv[..., 0] - 0.5) * 2 * t * 4 / 3, (0.5 - uv[..., 1]) * 2 * t
    x, y = r.cos() * a - r.sin() * b, r.sin() * a + r.cos() * b
    return F.normalize(torch.stack([x, p.cos() - p.sin() * y, p.sin() + p.cos() * y], -1), dim=-1)


def uv_of(place, tilt):
    """The other way: where a place seen from the camera falls on the picture."""
    p, r, t = tilt[..., 0], tilt[..., 1], (tilt[..., 2].clamp(0.2, 2.6) / 2).tan()
    x, f, u = place.unbind(-1)
    z, y = f * p.cos() + u * p.sin(), -f * p.sin() + u * p.cos()
    a, b = r.cos() * x + r.sin() * y, -r.sin() * x + r.cos() * y
    z = z.clamp_min(0.05)
    return torch.stack([0.5 + a / z / (2 * t * 4 / 3), 0.5 - b / z / (2 * t)], -1)


def swing(v, a):
    """How a way looks after the camera has turned left by a."""
    c, s = a.cos(), a.sin()
    return torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1], v[..., 2]], -1)


def inverse(a):
    """Of three by three numbers, straight from the formula."""
    x, y, z = a.unbind(-2)
    c = torch.stack([torch.linalg.cross(y, z), torch.linalg.cross(z, x), torch.linalg.cross(x, y)], -1)
    return c / ((x * c[..., 0]).sum(-1)[..., None, None] + 1e-12)


def rotation(w):
    """The turn about the line w by its length."""
    a, o = w.norm(dim=-1).clamp_min(1e-6)[..., None, None], torch.zeros_like(w[..., 0])
    k = torch.stack([o, -w[..., 2], w[..., 1], w[..., 2], o, -w[..., 0], -w[..., 1], w[..., 0], o], -1).unflatten(-1, (3, 3)) / a
    return torch.eye(3, device=w.device) + a.sin() * k + (1 - a.cos()) * k @ k


@torch.no_grad()
def pixels(now, was, hint, half=6, reach=6):
    """Each patch laid over the picture before and moved about within `reach` pixels until it fits best. Grey pictures (n, h, w), hint (n, patches, 2): where to begin.
    -> where it fits, [how well, how much better than elsewhere, how much there is to see], how firmly its pixels hold it across, both ways, down (an edge slides along itself)"""
    n, h, w = now.shape
    P, s, size = hint.shape[1], 2 * half, hint.new_tensor([w, h])
    a = F.unfold(now[:, None], s, stride=8, padding=half - 4).transpose(1, 2)
    a = a - a.mean(-1, keepdim=True)
    seen, q = a.pow(2).mean(-1).sqrt(), a.unflatten(-1, (s, s))
    gx, gy = (q[..., 1:-1, 2:] - q[..., 1:-1, :-2]) / 2, (q[..., 2:, 1:-1] - q[..., :-2, 1:-1]) / 2
    hold = torch.stack([(gx * gx).mean((-1, -2)), (gx * gy).mean((-1, -2)), (gy * gy).mean((-1, -2))], -1)
    hold = hold / ((hold[..., 0] + hold[..., 2]) / 2 + (((hold[..., 0] - hold[..., 2]) / 2) ** 2 + hold[..., 1] ** 2).sqrt() + 0.002)[..., None]
    a = a / (a.norm(dim=-1, keepdim=True) + 1e-6)
    at = (hint * size - half - reach).round().long()
    k = torch.arange(s + 2 * reach, device=now.device)
    x, y = ((at[..., i, None] + k).clamp(0, m - 1) for i, m in ((0, w), (1, h)))
    b = was.flatten(1).gather(1, (y[..., :, None] * w + x[..., None, :]).flatten(1)).view(1, n * P, len(k), len(k))
    fit = F.conv2d(b, a.reshape(n * P, 1, s, s), groups=n * P)
    mean, power = F.avg_pool2d(b, s, 1), F.avg_pool2d(b * b, s, 1)
    fit = (fit / ((power - mean**2).clamp_min(0) * s * s + 0.3).sqrt())[0].flatten(1)
    top, i = fit.max(-1)
    r = 2 * reach + 1
    y, x = torch.arange(r, device=now.device).repeat_interleave(r), torch.arange(r, device=now.device).repeat(r)
    by = ((y - y[i][:, None]).abs() < 2) & ((x - x[i][:, None]).abs() < 2)
    p = (40 * fit).masked_fill(~by, -1e4).softmax(-1)
    spot = torch.stack([p @ x.float(), p @ y.float()], -1).view(n, P, 2) + at + half
    return spot / size, torch.stack([top, top - fit.masked_fill(by, -1).amax(-1), seen.flatten().clamp_max(2)], -1).view(n, P, 3), hold


# ---- the learned part
def wave(x, n):
    f = 2.0 ** torch.arange(n, device=x.device, dtype=torch.float32) * math.pi
    a = x[..., None].float() * f
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


def spin(x, t):
    """Rotary time: x (..., T, d), t (..., T)."""
    d = x.shape[-1] // 2
    f = 1.0 / (200.0 ** (torch.arange(d, device=x.device, dtype=torch.float64) / d))
    a = t[..., None].double() * f
    c, s = a.cos().to(x.dtype), a.sin().to(x.dtype)
    u, v = x[..., :d], x[..., d:]
    return torch.cat([u * c - v * s, u * s + v * c], -1)


def again(f, *a, piece=256):
    """While learning, work it out a second time rather than remember it, some pictures at a time: they are many."""
    if not torch.is_grad_enabled():
        return f(*a)
    out = [checkpoint(f, *b, use_reentrant=False) for b in zip(*(x.split(piece) for x in a))]
    return torch.cat(out) if torch.is_tensor(out[0]) else tuple(torch.cat(x) for x in zip(*out))


class Norm(nn.Module):
    """Same length for every arrow; stays in the short numbers it is given."""

    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * (x.float().pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt().to(x.dtype) * self.weight.to(x.dtype)


class Heads(nn.Module):
    def __init__(self, d, h, own=True):
        """own=False: it only asks, the keys are those of somebody else"""
        super().__init__()
        self.h, self.q, self.kv, self.o = h, nn.Linear(d, d, bias=False), nn.Linear(d, 2 * d, bias=False) if own else None, nn.Linear(d, d, bias=False)
        self.nq, self.nk = Norm(d // h), Norm(d // h) if own else None
        nn.init.zeros_(self.o.weight)

    def cut(self, x):
        return x.unflatten(-1, (self.h, -1)).transpose(-2, -3)

    def keys(self, c):
        k, v = self.kv(c).chunk(2, -1)
        return self.nk(self.cut(k)), self.cut(v)

    def forward(self, x, kv, mask=None, tq=None):
        q, (k, v) = self.nq(self.cut(self.q(x))), kv
        if tq is not None:
            q = spin(q, tq)
        k, v, lead = k.to(q.dtype), v.to(q.dtype), q.shape[:-3]
        if q.shape[-2] * k.shape[-2] <= 4096:  # few ask few, but thousands of times over: straight on is quicker than the ways made for long lists
            a = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
            a = (a if mask is None else a.masked_fill(~mask, -1e4)).softmax(-1, dtype=torch.float32).to(v.dtype)
            return self.o((a @ v).transpose(-2, -3).flatten(-2))
        if len(lead) == 2:  # the fast ways know four sides only
            mask = mask.expand(*lead, 1, q.shape[-2], k.shape[-2]).flatten(0, 1)
            q, k, v = q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).unflatten(0, lead)
        return self.o(o.transpose(-2, -3).flatten(-2))


def mlp(d, m=4):
    a = nn.Sequential(nn.Linear(d, m * d), nn.GELU(), nn.Linear(m * d, d))
    nn.init.zeros_(a[2].weight), nn.init.zeros_(a[2].bias)
    return a


class Block(nn.Module):
    """Look at the picture, listen, remember, think."""

    def __init__(self, d, h, see):
        super().__init__()
        self.n = nn.ModuleList([Norm(d) for _ in range(4)])
        self.see, self.talk, self.past, self.mix = Heads(d, h) if see else None, Heads(d, h), Heads(d, h), mlp(d)


def small(m, s=0.01):
    nn.init.normal_(m.weight, std=s), nn.init.zeros_(m.bias)
    return m


class Core(nn.Module):
    def __init__(self, c=768, d=384, h=6, near=2, grid=GRID, own=(1, 1, 1, 0, 1), marks=(1, 1, 0, 1)):
        """own, marks: the layers for the body itself and for the marks; 1 where they look at the picture."""
        super().__init__()
        self.cfg = dict(c=c, d=d, h=h, near=near, grid=grid, own=own, marks=marks)
        self.grid, self.d, self.thrifty = grid, d, True  # thrifty: less memory and more time while learning
        y, x = torch.meshgrid((torch.arange(grid[0]) + 0.5) / grid[0], (torch.arange(grid[1]) + 0.5) / grid[1], indexing="ij")
        self.register_buffer("spots", torch.stack([x, y], -1).flatten(0, 1), persistent=False)
        self.inp, self.pos = nn.Linear(c, d), nn.Linear(24, d)
        self.near = nn.ModuleList([nn.ModuleList([Norm(d), Heads(d, h), Norm(d), mlp(d, 3)]) for _ in range(near)])
        self.far, self.lens, self.geo = small(nn.Linear(d, 1)), nn.Sequential(Norm(d), nn.Linear(d, d), nn.GELU(), small(nn.Linear(d, 3))), nn.Linear(4, d)
        self.match, self.sharp, self.trust = nn.Linear(c, 64, bias=False), nn.Parameter(torch.tensor(3.0)), small(nn.Linear(d, 1))
        self.rho = nn.Parameter(torch.tensor(-4.0))
        self.sign, self.still = small(nn.Linear(4, 1)), small(nn.Linear(d, 1))
        self.flow = nn.Sequential(nn.Linear(13, d), nn.GELU(), nn.Linear(d, d))
        i, j = torch.arange(grid[0]).repeat_interleave(grid[1]), torch.arange(grid[1]).repeat(grid[0])
        self.register_buffer("by", ((i[:, None] - i[None]).abs() < 2) & ((j[:, None] - j[None]).abs() < 2), persistent=False)
        self.reg, self.pad = nn.Parameter(torch.randn(REG, d) * 0.02), nn.Linear(5 + 7, d)
        self.own, self.end, self.me = nn.ModuleList([Block(d, h, s) for s in own]), Norm(d), small(nn.Linear(REG * d, 3 + 3 + 1 + 4 + 1 + 3 + 1))
        self.name, self.keen, self.hunch, self.gain = nn.Linear(d, 64, bias=False), nn.Parameter(torch.tensor(2.5)), nn.Parameter(torch.tensor(1.0)), nn.Sequential(nn.Linear(9, d), nn.GELU(), nn.Linear(d, d))
        self.slot, self.none, self.old = nn.Parameter(torch.randn(d) * 0.02), nn.Parameter(torch.zeros(d)), nn.Linear(3, d)
        self.pt, self.base = nn.Sequential(nn.Linear(d + 24 + 1, d), nn.GELU(), nn.Linear(d, d)), nn.Sequential(nn.Linear(3 + 3 + 24 + 1, d), nn.GELU(), nn.Linear(d, d))
        self.marks, self.fin, self.it = nn.ModuleList([Block(d, h, s) for s in marks]), Norm(d), small(nn.Linear(d, 3 + 3 + 1 + 2 + 1 + 1))

    # ---- one picture by itself
    def view(self, z):
        """(..., patches, c + PIX) -> what each patch is, its name to be found again by; its look and the fine looks of the picture, to feel motion; how far (log), how the camera is tilted, as this one picture tells"""
        lead, (z, pix) = z.shape[:-2], z.flatten(0, -3).split([self.cfg["c"], PIX], -1)
        x, look = self.inp(z), F.normalize(self.match(z).float(), dim=-1)
        fine = F.avg_pool2d(F.pixel_shuffle(pix.transpose(1, 2).unflatten(-1, self.grid), 16).float(), 2)[:, 0]
        x = x + self.pos(wave(self.spots, 6)).to(x.dtype)
        for layer in self.near:
            x = again(lambda y, layer=layer: self._near(layer, y), x) if self.thrifty else self._near(layer, x)
        with torch.autocast("cuda", enabled=False):
            y = x.float()
            far = self.far(y)[..., 0] + 1.5
            lens = self.lens(y.mean(-2)) + torch.tensor([-0.3, 0.0, 1.0], device=y.device)
            there = ray_of(self.spots, lens[..., None, :]) * far.clamp(-4, 6).exp()[..., None]
            x = x + self.geo(torch.cat([ASINH(there), far[..., None]], -1)).to(x.dtype)
            name = F.normalize(self.name(x.float()), dim=-1)
        return tuple(a.unflatten(0, lead) for a in (x, name, look, fine, far, lens))

    @staticmethod
    def _near(layer, x):
        a, s, b, m = layer
        y = a(x)
        x = x + s(y, s.keys(y))
        return x + m(b(x))

    def moved(self, x, look, fine, far, lens, look0, fine0, far0, lens0, fit=None, flow=None):
        """Every patch is found again on the picture before. From where they all were and are follows how the camera moved; what does not fit moves by itself.
        -> the patches, knowing their motion; [step (3), turn, how well it fits, what the tilts got wrong (2)] of the camera, in short numbers. flow (n, patches, 3): where on the picture before each patch truly was, and whether that is known. fit: what `pixels` found, when that is known already"""
        with torch.autocast("cuda", enabled=False):
            a = look @ look0.transpose(1, 2) * self.sharp.exp()
            best = a.max(-1)
            w = a.masked_fill(~self.by[best.indices], -1e4).softmax(-1)
            fit = torch.cat(pixels(fine, fine0, w.detach() @ self.spots), -1) if fit is None else fit.float()  # nearly there; the last bit from the pixels
            uv, crisp, hold = fit.split([2, 3, 3], -1)
            there, was = (ray_of(p, l[:, None]) * q.clamp(-4, 6).exp()[..., None] for p, l, q in ((self.spots, lens, far), (uv, lens0, self.under(far0[..., None], uv)[..., 0])))
            uv = self.spots - uv
            like, size = best.values / self.sharp.exp(), there.norm(dim=-1).clamp_min(1e-3)
            ray, sure = there / size[..., None], torch.sigmoid(self.trust(x.float())[..., 0]) * torch.sigmoid(self.still(x.float())[..., 0]).detach() * torch.sigmoid(1 + self.sign(torch.cat([like[..., None], crisp], -1))[..., 0]) * crisp[..., 0].clamp_min(0.02) ** 4
            n, one, rho = len(x), torch.eye(3, device=x.device), self.rho.exp()
            R, step = one.expand(n, 3, 3), torch.zeros(n, 3, device=x.device)
            across, down = (F.normalize(ray_of(self.spots + self.spots.new_tensor(k), lens[:, None]) - ray, dim=-1) for k in ((0.01, 0.0), (0.0, 0.01)))
            W = hold[..., 0, None, None] * across[..., None] * across[..., None, :] + hold[..., 2, None, None] * down[..., None] * down[..., None, :] + hold[..., 1, None, None] * (across[..., None] * down[..., None, :] + down[..., None] * across[..., None, :])
            W = W + rho * ray[..., None] * ray[..., None, :]
            for loose in (0.3, 0.1, 0.04, 0.02, 0.01, 0.01):  # find the turn and the step that make every place appear where it is seen; what fits badly counts less each time
                R, step = R.detach(), step.detach()
                turned = was @ R.transpose(1, 2)
                now = turned - step[:, None]
                d, along = now.norm(dim=-1).clamp_min(0.1), (now * ray).sum(-1)
                e = (now - size[..., None] * ray) / d[..., None]
                off = (torch.einsum("npi,npij,npj->np", e, W, e).clamp_min(0) + (along <= 0)).sqrt()
                m = sure * (1 / (1 + (off / loose) ** 2)).detach()
                x0, y0, z0, o = *turned.unbind(-1), torch.zeros_like(d)
                J = torch.stack([o, z0, -y0, -o - 1, o, o, -z0, o, x0, o, -o - 1, o, y0, -x0, o, o, o, -o - 1], -1).unflatten(-1, (3, 6))
                WJ = (m / d**2)[..., None, None] * (W @ J)
                A = torch.einsum("npij,npik->njk", J, WJ) + torch.diag_embed(1e-3 * m.sum(-1, keepdim=True) * x.new_tensor([1, 1, 1, 0.1, 0.1, 0.1], dtype=torch.float32) + 1e-6)
                e = -torch.einsum("npij,npi->nj", WJ, now - size[..., None] * ray)[..., None]
                half = A[:, :3, 3:] @ inverse(A[:, 3:, 3:])
                w = inverse(A[:, :3, :3] - half @ A[:, 3:, :3]) @ (e[:, :3] - half @ e[:, 3:])
                step = step + (inverse(A[:, 3:, 3:]) @ (e[:, 3:] - A[:, 3:, :3] @ w))[..., 0]
                R = rotation(w[..., 0].clamp(-1, 1)) @ R
            turn, odd, well = torch.atan2(R[:, 0, 1], R[:, 0, 0]), there - was @ R.transpose(1, 2) + step[:, None], (m.sum(-1) / (sure.sum(-1) + 1e-9))[:, None]
            f = torch.cat([10 * uv, ASINH(odd, 0.1), ASINH(there - was, 0.1), like[..., None], crisp, torch.log(m / (m.mean(-1, keepdim=True) + 1e-9) + 1e-3)[..., None] / 4], -1)
            way = torch.cat([ASINH(step, 0.1), ASINH(turn, 0.02)[:, None], well, ASINH(R[:, 2, :2], 0.02)], -1)
            out = x + self.flow(f).to(x.dtype), way
            if flow is None:
                return *out, fit
            known, off = flow[..., 2], ((self.spots - uv - flow[..., :2]) * uv.new_tensor([320, 240])).norm(dim=-1)
            return *out, (self.choice(a, flow[..., :2]) * known).sum(-1) / known.sum(-1).clamp_min(1), ((off < 2) * known * sure.detach()).sum(-1) / ((known * sure.detach()).sum(-1) + 1e-9)

    def choice(self, a, uv, grid=None):
        """How surprising it is, by the scores a (..., cells of a picture), that the spot is uv: shared by the four cells round it."""
        h, w = grid or self.grid
        size = uv.new_tensor([w, h])
        q = (uv * size - 0.5).clamp(torch.zeros_like(size), size - 1.001)
        k, p = q.floor(), q - q.floor()
        i = k[..., 1].long() * w + k[..., 0].long()
        i, p = torch.stack([i, i + 1, i + w, i + w + 1], -1), torch.stack([(1 - p[..., 0]) * (1 - p[..., 1]), p[..., 0] * (1 - p[..., 1]), (1 - p[..., 0]) * p[..., 1], p[..., 0] * p[..., 1]], -1)
        return -(a.log_softmax(-1).gather(-1, i) * p).sum(-1)

    def find(self, name, names, far, tilt, uv):
        """A marked thing looked for all over the picture, a little sooner near where it should be. name (m, k, 64), names (m, patches, 64), far (m, patches), tilt (m, 4), uv (m, k, 2)
        -> where on the picture, where from the camera, [how alike, by how much more than anywhere else], the scores"""
        like = torch.einsum("mkc,mpc->mkp", name, names)
        a = like * self.keen.exp() - ((uv[:, :, None].clamp(-0.5, 1.5) - self.spots) ** 2).sum(-1) * self.hunch.exp()
        at = a.argmax(-1)
        near = self.by[at]
        w = a.masked_fill(~near, -1e4).softmax(-1)
        spot, best = w @ self.spots, like.gather(-1, at[..., None])
        return spot, ray_of(spot, tilt[:, None]) * torch.einsum("mkp,mp->mk", w, far)[..., None].clamp(-4, 6).exp(), torch.cat([best, best - like.masked_fill(near, -1).amax(-1, keepdim=True)], -1), a

    def under(self, x, uv):
        """What lies under spots of a picture. x (n, patches, m), uv (n, k, 2) -> (n, k, m)"""
        return F.grid_sample(x.float().transpose(1, 2).unflatten(-1, self.grid), uv.float()[:, :, None] * 2 - 1, mode="bilinear", padding_mode="border", align_corners=False)[..., 0].transpose(1, 2)

    # ---- layers through time
    def through(self, blocks, x, ctx, others, tq, tk, mask, take):
        """x (n, T, s, d). They look at ctx, listen to `others` or, without, to each other, and to their own past."""
        n, T = x.shape[:2]
        for i, b in enumerate(blocks):
            if b.see is not None:
                x = x + again(lambda y, c, b=b: b.see(y, b.see.keys(c)), b.n[0](x).flatten(0, 1), ctx).unflatten(0, (n, T))
            y = b.n[1](x).flatten(0, 1)
            x = x + b.talk(y, b.talk.keys(y if others is None else others)).unflatten(0, (n, T))
            y = b.n[2](x).transpose(1, 2)  # n, s, T, d
            k, v = b.past.keys(y)
            k = spin(k, tk)
            if take is not None:
                k, v = take(i, k, v)
            x = x + b.past(y, (k, v), mask, tq).transpose(1, 2)
            x = x + b.mix(b.n[3](x))
        return x

    def feel(self, pad, ctx, lens, way, tq, tk, mask, take=None):
        """The body itself: -> its tokens and what they say. way: how the camera moved, as the patches tell."""
        x = self.reg.expand(*pad.shape[:-1], REG, self.d) + self.pad(torch.cat([pad.float(), way.detach()], -1))[..., None, :]
        x = self.end(self.through(self.own, x, ctx, None, tq, tk, mask, take))
        with torch.autocast("cuda", enabled=False):
            a = self.me(x.float().flatten(-2))
            tilt = torch.cat([a[..., 7:10] + lens, a[..., 10:11]], -1)
            return x, dict(feet=a[..., :3], speed=a[..., 3:6], ground=a[..., 6], tilt=tilt, scale=a[..., 11], step=a[..., 12:15] + way[..., :3].detach(), turn=a[..., 15] + way[..., 3].detach())

    def follow(self, held, name, age, base, yaw, me, tilt, feet, ctx, names, far, tq, tk, mask, take=None):
        """The marks. base (n, T, k, 3): where plain geometry has carried them, from the camera; yaw (n, T, k): how far the camera has turned since. What is corrected is kept in the frame of that moment, which does not turn."""
        n, T, k = age.shape
        with torch.autocast("cuda", enabled=False):
            a, uv, still = age.float()[..., None], uv_of(base, tilt[..., None, :]), -yaw
            spot, found, like, scores = (x.unflatten(0, (n, T)) for x in self.find(name.flatten(0, 1), names, far, tilt.flatten(0, 1), uv.flatten(0, 1)))
            ahead = (F.normalize(base, dim=-1) * ray_of(torch.full_like(uv, 0.5), tilt[..., None, :])).sum(-1, keepdim=True)
            g = self.base(torch.cat([ASINH(base), ASINH(base - feet[..., None, :]), wave(uv.clamp(-1, 2) / 2, 6), ahead], -1))
            g = g + self.gain(torch.cat([ASINH(swing(found - base, still)), 3 * (spot - uv).clamp(-1, 1), 4 * like, (uv - uv.clamp(0, 1)).abs().clamp_max(1)], -1))
            m = held + g + self.old(torch.cat([torch.log1p(a.clamp_min(0)) / 4, torch.exp(-a.clamp_min(0) / 3), (a == 0).float()], -1))
            x = self.slot + torch.where(a < 0, self.none, m)
        x = self.fin(self.through(self.marks, x, ctx, me.flatten(0, 1), tq, tk, mask, take))
        with torch.autocast("cuda", enabled=False):
            m = self.it(x.float())
            eye = base + torch.sigmoid(m[..., 10:] - 2) * (found - base) + swing(SINH(m[..., :3]), -still)
            uv = uv_of(eye.detach(), tilt[..., None, :]).clamp(-1, 2)
            return dict(eye=ASINH(eye), mark=ASINH(eye - feet[..., None, :]) + m[..., 3:6], seen=m[..., 6], uv=uv + m[..., 7:9], unsure=m[..., 9], scores=scores)

    def finger(self, tokens, names, far, tilt, scale, p):
        """What lies under the finger, its name, and where it is from the camera, all of the picture it points into: tokens (m, patches, d), names, far, tilt (m, 4), scale (m); p (m, k, 4): 0 none / 1 new / 2 again, across, down, ticks ago."""
        uv = p[..., 1:3].float()
        got = self.under(torch.cat([names.float(), tokens.float(), far[..., None].float()], -1), uv)
        with torch.autocast("cuda", enabled=False):
            look = self.pt(torch.cat([got[..., 64:-1], wave(uv, 6), (p[..., :1] == 2).float()], -1).float())
            return look, F.normalize(got[..., :64], dim=-1), ray_of(uv, tilt[:, None]) * (got[..., -1:] + scale[:, None, None]).clamp(-4, 6).exp()

    def forward(self, z, pad, point, life, span=128, fit=None, flow=None):
        """A stretch of T ticks at once. z (n,T,patches,c), pad (n,T,5), point (n,T,k,4), life (n,T): a number that changes when a new life begins. fit, flow: see moved."""
        n, T, k, dev = *point.shape[:3], z.device
        v, names, look, fine, far, lens = self.view(z)
        t = torch.arange(T, device=dev)
        first = torch.cat([torch.ones_like(life[:, :1], dtype=torch.bool), life[:, 1:] != life[:, :-1]], 1)
        born = torch.where(first, t, 0).cummax(1).values
        now = look, fine, far, lens
        was = [torch.where(first.view(n, T, *[1] * (x.ndim - 2)), x, torch.cat([x[:, :1], x[:, :-1]], 1)) for x in now]
        if flow is None:
            ctx, way, _ = again(self.moved, *(x.flatten(0, 1) for x in (v, *now, *was)))
        else:
            ctx, way, *lost = again(self.moved, *(x.flatten(0, 1) for x in (v, *now, *was, fit, flow)))
        way = way.unflatten(0, (n, T))
        near = (t[:, None] >= t[None]) & (t[:, None] - t[None] < span)
        mask = (near[None] & (life[:, :, None] == life[:, None, :]))[:, None, None]
        me, o = self.feel(pad, ctx, lens, way, t, t, mask)
        with torch.autocast("cuda", enabled=False), torch.no_grad():  # the way the camera has come, by its own feeling
            turn, step = SINH(o["turn"], 0.02) * ~first, SINH(o["step"], 0.1) * ~first[..., None]
            A = turn.cumsum(1)
            P = swing(step, -A).cumsum(1)
        b, s = (point[..., 0] > 0).any(-1).nonzero(as_tuple=True)
        q = torch.maximum(s - point[b, s, :, 3].amax(-1).long(), born[b, s])
        look, name, at = self.finger(v[b, q], names[b, q], far[b, q], o["tilt"][b, q].detach(), o["scale"][b, q].detach(), point[b, s])
        last = torch.where(point[..., 0] > 0, t[None, :, None], -1).cummax(1).values
        age, pick = torch.where(last >= born[..., None], t[None, :, None] - last, -1), last.clamp_min(0)[..., None]
        held, name = (torch.zeros(n, T, k, x.shape[-1], device=dev).index_put((b, s), x).gather(1, pick.expand(-1, -1, -1, x.shape[-1])) for x in (look, name))
        world = torch.zeros(n, T, k, 3, device=dev).index_put((b, s), P[b, q][:, None] + swing(at.detach(), -A[b, q][:, None])).gather(1, pick.expand(-1, -1, -1, 3))
        yaw = A[..., None] - torch.zeros(n, T, k, device=dev).index_put((b, s), A[b, q][:, None].expand(-1, k)).gather(1, pick[..., 0])
        base = swing(world - P[:, :, None], A[..., None])
        base = torch.where(age[..., None] < 0, torch.ones_like(base), base)
        out = self.follow(held, name, age, base, yaw, me, o["tilt"].detach(), SINH(o["feet"]).detach(), ctx, names.flatten(0, 1), (far + o["scale"][..., None]).detach().flatten(0, 1), t, t, mask)
        return dict(o, **out, far=far, lens=lens, still=self.still(v.float())[..., 0], base=base, way=way, lost=None if flow is None else lost)


class Sight:
    """The eyes at work, tick by tick, for n bodies side by side."""

    def __init__(self, path, n, device, k=1, span=128, core=None, retina=None, fast=False):
        """fast: the thousand small steps of a look go to the card as one piece (takes a minute to prepare)"""
        self.dev, self.n, self.k, self.span, self.fast = torch.device(device), n, k, span, fast
        if core is None:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            core = Core(**ck["cfg"])
            core.load_state_dict(ck["core"])
            retina = Retina(ck["retina"], self.dev, ck["keep"])
            retina.turns = [tuple(a.to(self.dev) for a in q) for q in ck["turns"]]
        self.core, self.retina, d, h, P = core.to(self.dev).eval(), retina, core.d, core.cfg["h"], core.grid[0] * core.grid[1]
        f = lambda *s, t=torch.float32: torch.zeros(*s, device=self.dev, dtype=t)
        self.rings = [[[f(n, s, h, span, d // h, t=torch.bfloat16) for _ in b] for _ in range(2)] for b, s in ((core.own, REG), (core.marks, k))]  # one for every layer: what is written into a part of one is copied as a whole
        R = AGO + 1
        self.was = f(n, P, 64), f(n, 120, 160), f(n, P), f(n, 3)  # look, fine look, how far, tilt of the picture before
        self.whole = torch.compile(self._whole, mode="reduce-overhead", dynamic=False) if fast else self._whole
        if fast:
            [torch._dynamo.mark_static_address(x) for ring in self.rings[0] for x in ring]
        self.views, self.names, self.fars, self.tilts, self.scales, self.ways, self.yaws = f(R, n, P, d, t=torch.bfloat16), f(R, n, P, 64), f(R, n, P), f(R, n, 4), f(R, n), f(R, n, 3), f(R, n)
        self.birth, self.t, self.new = f(n, t=torch.long), -1, torch.ones(n, dtype=torch.bool, device=self.dev)
        self.todo, self.last = np.zeros((n, k, 4), np.float32), None
        self.held, self.name, self.world, self.aim, self.since = f(n, k, d), f(n, k, 64), f(n, k, 3), f(n, k), torch.full((n, k), -1, dtype=torch.long, device=self.dev)

    def forget(self, i):
        self.new[i] = True

    def point(self, i, uv, ago=0, k=0, same=False):
        self.todo[i, k] = 2.0 if same else 1.0, uv[0], uv[1], ago

    def look(self, rgb, pads=None):
        """Take in the next picture. Pointing that belongs to it is given afterwards, so where the marks are is worked out when asked for."""
        self.see(torch.as_tensor(np.ascontiguousarray(rgb) if isinstance(rgb, np.ndarray) else rgb).to(self.dev), pads)

    def _glance(self, z, first, *was):
        """The new picture by itself, and against the one before it (in a new life there is none: then against itself)"""
        v, names, *now = self.core.view(z)
        return v, names, *now, *self.core.moved(v, *now, *(torch.where(first.view(-1, *[1] * (a.ndim - 1)), a, b) for a, b in zip(now, was)))

    def _take(self, ring, at):
        return lambda i, k, v: (ring[0][i].index_copy_(3, at, k), ring[1][i].index_copy_(3, at, v))

    def _whole(self, rgb, first, pads, at, when, mask, *was):
        """A look in one piece: what the picture shows, by itself and against the one before, and what the body feels of it"""
        z = self.retina.pack(self.retina.straight(rgb), rgb)
        v, names, *now, ctx, way, fit = self._glance(z, first, *was)
        return z, v, names, now, ctx, fit, *self.core.feel(pads[:, None], ctx, now[3][:, None], way[:, None], when, when, mask, self._take(self.rings[0], at))

    @torch.inference_mode()
    def see(self, rgb, pads=None):
        """The next picture (n,240,320,3) and what was pressed while it came about -> what each of its patches is"""
        self.t += 1
        t, R = self.t, AGO + 1
        self.birth = torch.where(self.new, t, self.birth)
        self.since[self.new] = -1
        first = self.new.clone()
        self.new[:] = False
        pads = torch.zeros(self.n, 5, device=self.dev) if pads is None else torch.as_tensor(pads, dtype=torch.float32).to(self.dev)
        when = torch.full((1,), t, device=self.dev)
        self.at = when % self.span
        ticks = t - (self.at - torch.arange(self.span, device=self.dev)) % self.span  # which tick each place of the ring holds
        self.times = when, when, (ticks[None] >= self.birth[:, None])[:, None, None, None]
        with torch.autocast("cuda", torch.bfloat16):
            out = self.whole(rgb, first, pads, self.at, when, self.times[2], *self.was)
        z, v, names, self.was, self.ctx, self.fit, self.me, o = torch.utils._pytree.tree_map(torch.clone, out) if self.fast else out  # what was compiled writes over it the next time
        self.views[t % R], self.names[t % R], self.fars[t % R] = v, names, self.was[2]
        self.own = {k: a[:, 0].float() for k, a in o.items()}
        turn, step = SINH(self.own["turn"], 0.02) * ~first, SINH(self.own["step"], 0.1) * ~first[:, None]
        yaw = self.yaws[(t - 1) % R] * ~first + turn
        self.yaws[t % R], self.ways[t % R] = yaw, self.ways[(t - 1) % R] * ~first[:, None] + swing(step, -yaw)
        self.tilts[t % R], self.scales[t % R] = self.own["tilt"], self.own["scale"]
        self.todo[:], self.last = 0, None
        return z

    @torch.inference_mode()
    def think(self):
        if self.last is not None:
            return self.last
        t, R, a = self.t, AGO + 1, torch.arange(self.n, device=self.dev)
        with torch.autocast("cuda", torch.bfloat16):
            if self.todo[..., 0].any():
                p = torch.from_numpy(self.todo).to(self.dev)
                now, q = p[..., 0] > 0, torch.maximum(t - p[..., 3].amax(-1).long(), self.birth) % R
                look, name, at = self.core.finger(self.views[q, a], self.names[q, a], self.fars[q, a], self.tilts[q, a], self.scales[q, a], p)
                self.held, self.name = torch.where(now[..., None], look, self.held), torch.where(now[..., None], name, self.name)
                self.world = torch.where(now[..., None], self.ways[q, a][:, None] + swing(at, -self.yaws[q, a][:, None]), self.world)
                self.aim, self.since = torch.where(now, self.yaws[q, a][:, None], self.aim), torch.where(now, t, self.since)
            age = torch.where(self.since >= 0, t - self.since, -1)
            base = swing(self.world - self.ways[t % R][:, None], self.yaws[t % R][:, None])
            base = torch.where(age[..., None] < 0, torch.ones_like(base), base)
            o = self.core.follow(self.held[:, None], self.name[:, None], age[:, None], base[:, None], (self.yaws[t % R][:, None] - self.aim)[:, None], self.me, self.own["tilt"][:, None], SINH(self.own["feet"])[:, None], self.ctx, self.names[t % R],
                                 self.fars[t % R] + self.own["scale"][:, None], *self.times, self._take(self.rings[1], self.at))
        self.last = dict(self.own, base=base, **{k: v[:, 0].float() for k, v in o.items() if k != "scores"})
        return self.last

    def belief(self):
        o = self.think()
        return dict(mark=SINH(o["mark"]).cpu().numpy(), eye=SINH(o["eye"]).cpu().numpy(), speed=SINH(o["speed"], 1.0).cpu().numpy(), ground=o["ground"].sigmoid().cpu().numpy(), sure=o["unsure"].exp().cpu().numpy(),
                    seen=o["seen"].sigmoid().cpu().numpy())
