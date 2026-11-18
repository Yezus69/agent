import argparse
import json
from pathlib import Path

import numpy as np
import torch


WIDTH = 3000
INF = 1000000000
FIELDS = ('depth', 'walk', 'exact', 'mid', 'walk_src', 'exact_src', 'mid_src', 'exact_writer', 'mid_writer', 'nearest_src')


def inputs(capture, masks, actor, end, n):
    view = np.zeros((end, n, 768), np.float16)
    present = np.zeros(end, bool)
    lit = np.zeros((end, n), bool)
    lid = np.full((end, n), -1, np.int32)
    generation, = masks.glob(actor.name + '-*')
    for f in sorted(generation.glob('s*-*.npz')):
        s, e = map(int, f.stem[1:].split('-'))
        if s >= end:
            break
        e = min(end, e)
        with np.load(f) as z:
            lit[s:e] = z['lit'][:e-s, :n]
            lid[s:e] = z['lid'][:e-s, :n]
    if (lid < 0).any():
        raise ValueError('incomplete independent life tape')
    first = np.zeros_like(lit)
    first[0] = True
    for line in (actor / 'lives.jsonl').read_text().splitlines():
        rec = json.loads(line)
        if rec['why'] == 'restart' and rec['end'] < end and rec['body'] < n:
            first[rec['end'], rec['body']] = True
    for f in sorted((capture / actor.name).glob('*.npz')):
        s, e = map(int, f.stem.split('-'))
        if s >= end:
            break
        e = min(end, e)
        with np.load(f) as z:
            if not np.array_equal(lid[s:e], z['lid'][:e-s, :n]) or not np.array_equal(lit[s:e], z['lit'][:e-s, :n]):
                raise ValueError(f'mask mismatch {f}')
            view[s:e] = z['v'][:e-s, :n]
        if present[s:e].any():
            raise ValueError(f'duplicate views {f}')
        present[s:e] = True
    return view, lit & ~first, lid, first, present


class Matches:
    def __init__(self, views, valid, device):
        _, self.n, d = views.shape
        self.views = torch.from_numpy(views).to(device, torch.bfloat16)
        self.valid = torch.from_numpy(valid).to(device)
        self.ring = torch.zeros(WIDTH, self.n, d, dtype=torch.bfloat16, device=device)
        self.ok = torch.zeros(WIDTH, self.n, dtype=torch.bool, device=device)
        self.depth = torch.full((WIDTH * self.n,), INF, dtype=torch.int32, device=device)
        self.cols = torch.arange(self.n, device=device)
        self.age = torch.arange(300, device=device)

    def read(self, t):
        n = self.n
        k = t % WIDTH
        self.ring[k] = self.views[t]
        self.ok[k] = self.valid[t]
        self.depth.view(WIDTH, n)[k] = INF
        a = (self.views[t] @ self.ring.flatten(0, 1).T).float().masked_fill_(~self.ok.flatten(), -1.)
        a.view(n, WIDTH, n)[self.cols[:, None], (t - self.age) % WIDTH, self.cols[:, None]] = -1.
        exact, slot = torch.where(a >= .904, self.depth[None], INF).min(1)
        a.view(n, WIDTH, n)[self.cols, :, self.cols] = -1.
        vals, ids = a.topk(8, dim=1)
        return torch.cat((exact[:, None], slot[:, None], ids.masked_fill(vals < .80, -1)), 1).cpu().numpy()

    def write(self, slots, values):
        target = self.depth.device
        self.depth[torch.from_numpy(slots).to(target)] = torch.from_numpy(values).to(target)


def absolute(slot, t, n):
    return (t - (t - slot // n) % WIDTH) * n + slot % n


@torch.inference_mode()
def replay(views, lit, lid, first, present, device, literal=False):
    end, n = lit.shape
    valid = lit & present[:, None]
    matching = Matches(views, valid, device)
    depth = np.full(WIDTH * n, -1, np.int32)
    writer = depth.copy()
    prior = np.zeros(n, np.int32)
    last = np.full(n, -1, np.int32)
    can_walk = np.ones(n, bool)
    prev_lid = np.full(n, -1, np.int32)
    cols = np.arange(n)
    out = {k: np.full((end, n), -1, np.int32) for k in FIELDS}
    seen = np.zeros_like(lit)
    backfilled_by = np.full((end,n), -1, np.int32)
    if literal:
        reference = Literal(n, device)
    for t in range(end):
        slot = (t % WIDTH) * n + cols
        depth[slot] = writer[slot] = -1
        q = matching.read(t)
        exact = q[:, 0].astype(np.int32)
        strict = q[:, 1]
        top = q[:, 2:]
        seen[t] = top[:, 0] >= 0
        out['nearest_src'][t] = np.where(seen[t], absolute(top[:,0],t,n), -1)
        ranked = np.where((top >= 0) & (depth[top] >= 0), depth[top], INF)
        count = (ranked < INF).sum(1)
        median = np.sort(ranked, axis=1)[cols, np.maximum(count-1, 0)//2]
        median_slot = top[cols, (ranked == median[:, None]).argmax(1)]
        reset = first[t]
        can_walk = reset | ((prev_lid == lid[t]) & can_walk)
        prior[reset] = 0
        last[reset | (prev_lid != lid[t])] = -1
        walk = np.where(can_walk, prior + 1, INF)
        value = np.minimum(np.minimum(exact, median), walk)
        solid = valid[t] & seen[t] & (value < INF)
        out['depth'][t] = np.where(solid, value, -1)
        out['walk'][t] = np.where(walk < INF, walk, -1)
        out['exact'][t] = np.where(exact < INF, exact, -1)
        out['mid'][t] = np.where(median < INF, median, -1)
        out['walk_src'][t] = last
        out['exact_src'][t] = np.where(exact < INF, absolute(strict,t,n), -1)
        out['mid_src'][t] = np.where(median < INF, absolute(median_slot,t,n), -1)
        out['exact_writer'][t] = np.where(exact < INF, writer[strict], -1)
        out['mid_writer'][t] = np.where(median < INF, writer[median_slot], -1)
        last[solid] = t*n + cols[solid]
        prior[solid] = value[solid]
        can_walk |= solid
        prev_lid = lid[t]
        confirmed = slot[solid]
        depth[confirmed] = value[solid]
        writer[confirmed] = last[solid]
        offer = (top >= 0) & solid[:, None] & (depth[top] < 0)
        donors, rank = np.unique(top[offer], return_index=True)
        setters = np.nonzero(offer)[0][rank]
        backfilled_by.ravel()[absolute(donors,t,n)] = last[setters]
        depth[donors] = value[setters]
        writer[donors] = last[setters]
        changed = np.concatenate((confirmed, donors))
        matching.write(changed, depth[changed])
        if literal:
            reference.check(t, matching, valid[t], first[t], lid[t], solid, value, depth)
    return {**out, 'backfilled_by': backfilled_by, 'seen': seen, 'lit': lit, 'lid': lid, 'present': present, 'first': first}


class Literal:
    def __init__(self, n, device):
        self.deep = np.zeros(n, np.float32)
        self.ok = np.ones(n, bool)
        self.lid = np.full(n, -1)
        self.ring = torch.full((WIDTH,n), 1e9, device=device)

    def check(self, t, matches, valid, first, lid, solid, value, depths):
        n = matches.n
        k = t % WIDTH
        self.ring[k] = 1e9
        flat = self.ring.flatten()
        match = (matches.views[t] @ matches.ring.flatten(0,1).T).float().masked_fill(~matches.ok.flatten(), -1.)
        match.view(n,WIDTH,n)[matches.cols[:,None], (t-matches.age)%WIDTH, matches.cols[:,None]] = -1.
        others = match.view(n,WIDTH,n).clone()
        others[matches.cols,:,matches.cols] = -1.
        top = others.view(n,-1).topk(8, dim=1)
        seen, td = top.values >= .80, flat[top.indices]
        exact = torch.where(match >= .904, flat[None], torch.full_like(match, 1e9)).min(-1).values.cpu().numpy()
        mid = torch.where(seen & (td < 1e8), td, torch.full_like(td, float('nan'))).nanmedian(dim=1).values.nan_to_num(1e9).cpu().numpy()
        self.ok = np.where(first, True, np.where(lid != self.lid, False, self.ok))
        self.deep, self.lid = np.where(first, 0., self.deep), lid.copy()
        cand = np.minimum(np.where(self.ok,self.deep+1.,1e9), np.minimum(exact,mid))
        yes = valid & seen[:,0].cpu().numpy() & (cand < 1e8)
        self.deep = np.where(yes,cand,self.deep).astype(np.float32)
        self.ok |= yes
        self.ring[k] = torch.as_tensor(np.where(yes,self.deep,1e9), device=flat.device)
        for i in np.flatnonzero(yes):
            donors = top.indices[i][seen[i]]
            flat[donors[flat[donors]>=1e8]] = float(self.deep[i])
        np.testing.assert_array_equal(yes, solid)
        np.testing.assert_array_equal(cand[yes], value[solid])
        np.testing.assert_array_equal(flat.cpu().numpy(), np.where(depths >= 0,depths,1e9))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--capture', required=True, type=Path)
    p.add_argument('--masks', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--actors', nargs='+', default=('A0','A1','A2'))
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--limit', type=int)
    p.add_argument('--bodies', type=int)
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.actors:
        actor = a.run/name
        end = json.loads((actor/'meta.json').read_text())['ticks']
        n = json.loads((actor/'config.json').read_text())['envs']
        if a.limit:
            end = min(end, a.limit)
        bodies = n if a.bodies is None else a.bodies
        if not 1 <= bodies <= n or end < 1:
            raise ValueError((bodies, end))
        data = inputs(a.capture, a.masks, actor, end, bodies)
        out = replay(*data, a.device, a.check)
        file = a.out/(name+'.npz')
        tmp = file.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.savez(f, **out)
        tmp.replace(file)
        print(name, end, 'scored', int((out['depth']>=0).sum()), flush=True)


if __name__ == '__main__':
    main()
