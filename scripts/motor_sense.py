import argparse
import hashlib
import io
import json
import textwrap
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from couch.agent import body, point


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def view(root, name, dtype, shape, n):
    path = root / f'{name}.bin'
    size = n * np.dtype(dtype).itemsize * int(np.prod(shape))
    if path.stat().st_size % size:
        raise ValueError(f'partial {name} evidence')
    return np.memmap(path, dtype, 'r', shape=(path.stat().st_size // size, n, *shape))


def exact_frames(run, requested):
    found = {}
    for b in sorted({b for b, _ in requested}):
        wants = {t for bb, t in requested if bb == b}
        for path in sorted((run / 'episodes').glob(f'e{b:02d}_*.npz')):
            with np.load(path) as z:
                for prefix in ('film_', ''):
                    key = prefix + 'tick'
                    if key not in z or not len(z[key]):
                        continue
                    ticks = z[key]
                    wanted = [(j, int(t)) for j, t in enumerate(ticks) if int(t) in wants and (b, int(t)) not in found]
                    if not wanted:
                        continue
                    offsets, blob = z[prefix + 'off'], z[prefix + 'jpg']
                    for j, t in wanted:
                        raw = blob[offsets[j]:offsets[j + 1]].tobytes()
                        found[b, t] = Image.open(io.BytesIO(raw)).convert('RGB')
            if all((b, t) in found for t in wants):
                break
    return found


def tile(image, info, at, g, foot, confidence, exact_kind, horizon):
    scale, w, h, top = 1.5, 480, 360, 78
    out = Image.new('RGB', (w, h + top + 32), (20, 20, 20))
    out.paste(image.resize((w, h), Image.Resampling.NEAREST if exact_kind == 'thumb72x96' else Image.Resampling.BICUBIC), (0, top))
    draw = ImageDraw.Draw(out)
    lines = [f"b{info['body']} t{at} (+{horizon}) step{info['step']} {exact_kind}"] + textwrap.wrap(info['target'], 68)[:2]
    lines += [f'pointer mass {confidence:.3f}; yellow target / green sensed foot']
    for j, line in enumerate(lines):
        draw.text((5, 3 + 16 * j), line, fill='white')
    for xy, color, radius in ((g, 'yellow', 10), (foot[:2], '#35ff78', 7)):
        x, y = float(xy[0]) * scale, float(xy[1]) * scale + top
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=3)
    draw.text((5, top + h + 5), f"step ends {info['end']}; sampled {info['selection']}", fill='white')
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=20261027)
    parser.add_argument('--batch', type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run, out = args.run.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = run / 'body'
    sd = torch.load(source / 'final.pt', map_location='cpu', weights_only=False)
    cfg = sd['resume']['config']
    factors, n = cfg['factors'], cfg['n']
    dtype = body.dec_dtype(len(factors))
    path = source / 'decisions.bin'
    if path.stat().st_size % dtype.itemsize:
        raise ValueError('partial decision evidence')
    decisions = np.memmap(path, dtype, 'r')
    steps = {r['id']: r for r in map(json.loads, (source / 'steps.jsonl').read_text().splitlines())}
    store = run / 'store'
    meta = json.loads((store / 'meta.json').read_text())
    if meta != {'n': n, 'factors': factors, 'stride': 1}:
        raise ValueError('unexpected store layout')
    tok, tick = view(store, 'tok', np.int8, (15, 20, 64), n), view(store, 'tick', np.int64, (), n)
    foot, flag = view(store, 'foot', np.float16, (5,), n), view(store, 'flag', np.uint8, (), n)
    thumb = view(store, 'thumb', np.int64, (2,), n)
    total = min(map(len, (tok, tick, foot, flag, thumb)))
    horizons = np.array([0, 4, 10], np.int64)
    ids = []
    for j in np.flatnonzero(decisions['held'] & decisions['xp']):
        d = decisions[j]
        s = steps.get(int(d['step']))
        t, b = int(d['t']), int(d['body'])
        if s is None or s.get('tc', -1) < 0 or not s.get('target') or t < 2 or t + 10 >= total:
            continue
        if not s['start'] <= t < s['end']:
            raise ValueError('decision is outside its assigned target step')
        if not np.array_equal(tick[t + horizons, b], t + horizons):
            raise ValueError('store row is not the requested observation tick')
        ids.append(int(j))
    rows = decisions[ids].copy()
    if not len(rows):
        raise ValueError('no held randomized target decisions')
    tc = np.array([steps[int(s)]['tc'] for s in rows['step']], np.int64)
    table = sd['resume']['words']['table']
    if tc.min() < 0 or tc.max() >= len(table):
        raise ValueError('unknown target phrase')
    pointer = point.Ground().to(args.device).eval()
    pointer.load_state_dict(sd['resume']['point']['net'])
    xy, confidence = [], []
    with torch.no_grad():
        for start in range(0, len(rows), args.batch):
            r = rows[start:start + args.batch]
            at = r['t'].astype(np.int64)[:, None] + horizons
            b = r['body'].astype(np.int64)[:, None]
            x = torch.from_numpy(np.asarray(tok[at, b]).copy()).reshape(-1, 15, 20, 64).to(args.device)
            c = table[tc[start:start + len(r)]].to(args.device).repeat_interleave(len(horizons), 0)
            g, mass = point.locate(pointer(point.tokens(x), c).softmax(1))
            xy.append(g.reshape(-1, 3, 2).cpu().numpy())
            confidence.append(mass.reshape(-1, 3).cpu().numpy())
    xy, confidence = np.concatenate(xy), np.concatenate(confidence)
    at = rows['t'].astype(np.int64)[:, None] + horizons
    b = rows['body'].astype(np.int64)[:, None]
    feet, flags = np.asarray(foot[at, b], np.float32), np.asarray(flag[at, b])
    end = np.array([steps[int(s)]['end'] for s in rows['step']], np.int64)
    names = np.array([steps[int(s)]['target'] for s in rows['step']])
    motion = np.linalg.norm(xy[:, 1:] - xy[:, :1], axis=-1).max(1)
    rng = np.random.default_rng(args.seed)
    random_ids = []
    for bb in np.unique(rows['body']):
        pool = np.flatnonzero(rows['body'] == bb)
        random_ids.extend(rng.choice(pool, size=min(6, len(pool)), replace=False).tolist())
    stress_ids = [int(j) for j in np.argsort(-motion, kind='stable') if int(j) not in random_ids][:12]
    groups = {'random': random_ids, 'motion_stress': stress_ids}
    selected = []
    for group, indexes in groups.items():
        for j in indexes:
            selected.append({'row': j, 'decision_row': ids[j], 'body': int(rows[j]['body']), 't': int(rows[j]['t']), 'step': int(rows[j]['step']),
                             'target': str(names[j]), 'tc': int(tc[j]), 'end': int(end[j]), 'selection': group,
                             'xy': xy[j].tolist(), 'mass': confidence[j].tolist(), 'foot': feet[j].tolist(),
                             'flags': flags[j].tolist(), 'pointer_motion': float(motion[j])})
    requested = {(r['body'], r['t'] + int(h)) for r in selected for h in horizons}
    full = exact_frames(run, requested)
    images = {}
    with (store / 'thumb.dat').open('rb') as stream:
        for bb, tt in requested:
            if (bb, tt) in full:
                images[bb, tt] = full[bb, tt], 'full320x240'
            else:
                offset, length = map(int, thumb[tt, bb])
                if offset < 0 or length <= 0:
                    raise ValueError(f'missing exact image b{bb} t{tt}')
                stream.seek(offset)
                images[bb, tt] = Image.open(io.BytesIO(stream.read(length))).convert('RGB'), 'thumb72x96'
    for group in groups:
        group_rows = [r for r in selected if r['selection'] == group]
        for page in range(0, len(group_rows), 4):
            canvas = Image.new('RGB', (1440, min(4, len(group_rows) - page) * 470))
            for yy, r in enumerate(group_rows[page:page + 4]):
                for hh, horizon in enumerate(horizons):
                    image, kind = images[r['body'], r['t'] + int(horizon)]
                    pane = tile(image, r, r['t'] + int(horizon), r['xy'][hh], r['foot'][hh], r['mass'][hh], kind, int(horizon))
                    canvas.paste(pane, (hh * 480, yy * 470))
            canvas.save(out / f'{group}_{page // 4 + 1}.png')
    np.savez_compressed(out / 'sensor.npz', row=np.asarray(ids), t=rows['t'], body=rows['body'], step=rows['step'], tc=tc, target=names,
                        horizons=horizons, xy=xy, mass=confidence, foot=feet, flags=flags, end=end, pick=rows['pick'], h0=rows['h0'],
                        planned=rows['futs'], submitted=rows['exe'])
    report = {'run': str(run), 'checkpoint_sha256': sha(source / 'final.pt'), 'decisions_sha256': sha(path), 'script_sha256': sha(Path(__file__)),
              'sensor': 'resume.point.net frozen published pointer; persisted words table; no EMA, learner update, threshold filtering or telemetry',
              'n': len(rows), 'by_body': {str(int(bb)): int((rows['body'] == bb).sum()) for bb in np.unique(rows['body'])},
              'threshold': float(sd['resume']['point']['thr']), 'same_step_through_h10': int((rows['t'] + 10 < end).sum()),
              'motion_quantiles': np.quantile(motion, [0, .1, .5, .9, 1]).tolist(), 'selected': selected,
              'image_kinds': {kind: sum(v[1] == kind for v in images.values()) for kind in {v[1] for v in images.values()}},
              'limits': ['Confidence was calibrated on visible named things, not absent targets.', 'Full-resolution frames used only at the exact requested tick; exact stored thumbnails otherwise.',
                         'Random rows assess typical sensor behavior; motion-stress rows are purposive, not an unbiased accuracy estimate.',
                         'The frozen final pointer uses later own experience and must not be described as the historical online sensor.',
                         'No missing-target label is fabricated from confidence. Human inspection still required before motor training.']}
    (out / 'sensor.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ('n', 'by_body', 'same_step_through_h10', 'threshold', 'motion_quantiles', 'image_kinds')}, indent=2))


if __name__ == '__main__':
    main()
