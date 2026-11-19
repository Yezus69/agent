import argparse
import math
import os
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import EFF, NB, STICK, episode_history, expand_buttons, load_net, trunk_hash


def familiarity(old, current):
    h = torch.cat([old, current]).flatten(0, 1).float()
    mean = h.mean(0)
    centered = h - mean
    values, vectors = torch.linalg.eigh(centered.T @ centered / len(h))
    axes = vectors[:, -64:] / values[-64:].clamp_min(.01).sqrt()
    x = F.pad((centered @ axes).double(), (0, 1), value=1.)
    target = (torch.arange(len(h)) < len(h) // 2).double()
    beta = x.new_zeros(x.shape[1])
    penalty = torch.full_like(beta, .01)
    penalty[-1] = 0
    for _ in range(20):
        p = (x @ beta).sigmoid()
        gradient = x.T @ (p - target) / len(x) + penalty * beta
        curvature = x.T @ (x * (p * (1 - p))[:, None]) / len(x) + penalty.diag()
        step = torch.linalg.solve(curvature, gradient)
        beta -= step
        if step.abs().max() < 1e-8:
            break
    w = axes @ beta[:-1].float()
    return w, float(beta[-1]) - float(mean @ w)


@torch.no_grad()
def apply(net, data):
    old, current, cal = (data[k] for k in ('legacy', 'current', 'legacy_cal'))
    h, ef, rs = (data[k].float() for k in ('decision_h', 'decision_ef', 'decision_rs'))
    first = data['old_buttons']
    if old.ndim != 3 or old.shape != current.shape or old.shape[-1] != net.d or not old.numel() or type(first) is not int or not 0 <= first < NB:
        raise ValueError('need balanced body-by-sample hidden states and a smaller legacy button vocabulary')
    if cal.ndim != 2 or cal.shape[1] != net.d or not len(cal) or h.ndim != 2 or h.shape[1] != net.d or not len(h):
        raise ValueError('invalid legacy or current calibration states')
    if ef.shape not in ((len(h), EFF * NB), (len(h), EFF, NB)) or rs.shape != (len(h), 2) or not all(t.isfinite().all() for t in (old, current, cal, h, ef, rs)):
        raise ValueError('invalid calibration history, reach input, or nonfinite state')
    ef = ef.flatten(1)
    bank = F.normalize(old.flatten(0, 1).float(), dim=1)

    def support(states):
        maxima = []
        for batch in states.split(1024):
            q = F.normalize(batch.float(), dim=1)
            maxima.append(torch.stack([(q @ part.T).amax(1) for part in bank.split(4096)]).amax(0))
        return torch.cat(maxima)

    unfamiliar = support(h) < torch.quantile(support(cal), .05)
    if not unfamiliar.any():
        raise ValueError('no current calibration decisions outside historical support')
    w, b = familiarity(old, current)
    score = h @ w + b
    cutoff = float(torch.quantile(score[unfamiliar], .9) + math.log(99.))
    effect = -8 * (score - cutoff).sigmoid()
    weak = effect >= -.1
    if not weak.any():
        raise ValueError('no weak-context decisions for bias calibration')
    rows = slice(STICK + first, STICK + NB)

    def logits():
        return torch.cat([net.act(x, e, r)[:, rows] for x, e, r in zip(h.split(512), ef.split(512), rs.split(512))])[weak]

    desired = logits() + effect[weak, None]
    target = desired.sigmoid().mean(0)
    net.fast_w[rows] -= 2 * w
    net.fast_b[rows] -= 2 * (b - cutoff)
    net.pi[2].bias[rows] -= 4
    carried = logits()
    lo, hi = torch.full_like(target, -2), torch.full_like(target, 2)
    difference = desired - carried
    lo = torch.where((carried + lo).sigmoid().mean(0) > target, difference.amin(0), lo)
    hi = torch.where((carried + hi).sigmoid().mean(0) < target, difference.amax(0), hi)
    for _ in range(40):
        mid = (lo + hi) / 2
        below = (carried + mid).sigmoid().mean(0) < target
        lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
    shift = torch.where(carried.sigmoid().mean(0) == target, 0., (lo + hi) / 2)
    if not torch.allclose((carried + shift).sigmoid().mean(0), target, atol=1e-6, rtol=0):
        raise ValueError('weak-context press rates did not calibrate')
    net.pi[2].bias[rows] += shift


def save_new(state, ckpt, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    if state.get('vault') and ckpt.resolve().parent != out.resolve().parent:
        reference = Path(state['vault'])
        sibling = ckpt.parent / reference.name
        if not reference.is_file() and sibling.is_file():
            state['vault'] = str(sibling.resolve())
    with tempfile.NamedTemporaryFile(dir=out.parent) as tmp:
        torch.save(state, tmp)
        tmp.flush()
        os.link(tmp.name, out)


def main():
    parser = argparse.ArgumentParser(description="One-time training adjustment for appended controls known to have stayed neutral in legacy play.")
    parser.add_argument('--ckpt', required=True, type=Path)
    parser.add_argument('--samples', required=True, type=Path, help='torch dict with trunk hash, old_buttons (legacy prefix length), legacy and current [bodies,samples,d] balanced hidden states, legacy_cal [n,d] from separate old bodies, decision_h [m,d], decision_ef [m,8,buttons] or [m,8*buttons] previous button bits oldest first and decision_rs [m,2] from valid current fresh draws')
    parser.add_argument('--out', required=True, type=Path, help='new checkpoint path')
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f'output already exists: {args.out}')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    net, state, _ = load_net(args.ckpt, 'cpu')
    data = torch.load(args.samples, map_location='cpu', weights_only=True)
    if trunk_hash(net) != data['trunk']:
        parser.error('sample and checkpoint trunks differ')
    if 'episode_credit' in state:
        state['episode_credit'] = episode_history(state)
    apply(net, data)
    edited = net.state_dict()
    rows = slice(STICK + data['old_buttons'], STICK + NB)
    for key in ('fast_w', 'fast_b', 'pi.2.bias'):
        original = expand_buttons(key, state['net'][key], edited[key].shape, weight=True)
        replacement = original.clone()
        replacement[rows] = edited[key][rows]
        state['net'][key] = replacement
    save_new(state, args.ckpt, args.out)


if __name__ == '__main__':
    main()
