import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from couch.agent.one import EFF, NB, POLICY, Tape, episode_history, kl_probs, load_net, probs, trunk_hash, weights_hash
from scripts.one_controls import save_new


def read(path):
    return json.loads(path.read_text())


def identity(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def trial(run, trunk):
    config, final = read(run / 'config.json'), read(run / 'meta.json')
    ticks, bodies = final['ticks'], config['envs']
    if ticks <= 0 or bodies <= 0 or not math.isclose(final['body_hours'], ticks * bodies / 36000, abs_tol=.000051):
        raise ValueError(f'{run}: inconsistent measured exposure')
    if config['pool'] or config.get('goal_p', 0) or config['trunk'] != trunk:
        raise ValueError(f'{run}: need a completed fixed policy with the same trunk and no external goal')
    receipt = final.get('screen_returns')
    checkpoint = Path((receipt or {}).get('checkpoint', config['ckpt']))
    if not checkpoint.is_file():
        checkpoint = ROOT / checkpoint
    net, state, missing = load_net(checkpoint, 'cpu')
    if trunk_hash(net) != trunk or any(k.startswith(POLICY + ('reach.',)) for k in missing) or state.get('rl_updates', 0) != config['start_rl_updates']:
        raise ValueError(f'{run}: checkpoint does not match the recorded controller')
    signature = weights_hash(net.state_dict(), POLICY + ('reach.',))
    if receipt is not None:
        capture = receipt.get('id')
        if not isinstance(capture, str) or not capture or receipt['policy'] != signature or capture != config.get('trial_id'):
            raise ValueError(f'{run}: capture identity or fixed policy fingerprint mismatch')
        counts = np.column_stack((receipt['progress'], receipt['objectives']))
    else:
        if not final.get('tape'):
            raise ValueError(f'{run}: no per-body return receipt or complete screen tape')
        path = run / 'tapes' / Path(final['tape']).name
        tape = Tape(str(path if path.is_dir() else ROOT / final['tape']))
        if tape.t != ticks or tape.c < ticks or tape.n != bodies or tape.screen is None or not tape.marked or not tape.meta.get('fixed_weights'):
            raise ValueError(f'{run}: no complete per-body screen returns are available')
        capture = tape.meta.get('id')
        progress = tape.screen[:ticks, :, tape.meta['screen_fields'].index('progress_gained')].sum(0)
        counts = np.column_stack((progress, (tape.won[:ticks] != 0).sum(0)))
    price = np.array([config['coin_pay'], config['star_pay']])
    paid = [final['pay'].get(k, 0.) for k in ('coin_pay', 'star_pay')]
    if counts.shape != (bodies, 2) or counts.dtype.kind not in 'iu' or (counts < 0).any() or not np.allclose(counts.sum(0) * price, paid, rtol=0, atol=abs(price) / 2):
        raise ValueError(f'{run}: invalid or unreconciled screen returns')
    match = {k: config.get(k) for k in ('seed', 'envs', 'rt', 'legacy_boot', 'stuck', 'restart_every', 'reach_tau', 'reach_gap', 'reach_rare', 'reach_sub')}
    match.update(ticks_per_body=ticks, body_hours=ticks * bodies / 36000, saved_start=bool(config.get('lineage')), reach=weights_hash(net.state_dict(), ('reach.',)))
    row = dict(id=capture or identity([match, trunk, signature, counts.tolist()]), run=str(run.resolve()), checkpoint=str(checkpoint), policy=signature,
               progress=counts[:, 0].tolist(), objectives=counts[:, 1].tolist(), reader=config.get('reader'), sensors=(receipt or {}).get('sensors'),
               capture_policy_verified=receipt is not None, pending_objectives=len(final.get('unconfirmed_objectives', [])),
               wall_seconds=final['wall_seconds'], controller_intervals=final.get('rt', {}).get('controller_intervals'))
    return row, match, {k: v for k, v in net.state_dict().items() if k.startswith(POLICY)}


def panel(path, trunk, lag):
    tp = Tape(str(path))
    if tp.meta.get('trunk') != trunk:
        raise ValueError('calibration tape belongs to a different trunk')
    rng = np.random.default_rng(38713)
    body = rng.integers(tp.n, size=2048)
    if len(tp.head) == 1 and (lag is None or lag <= 0):
        raise ValueError('this calibration tape has no settled watermark; specify a positive --lag')
    oldest = max(0, tp.t - tp.c + 1)
    first, end = oldest + EFF, tp.ready(lag or 0)[body]
    t = rng.integers(first, np.maximum(first + 1, end))
    t[:512] = rng.integers(first, max(first + 1, oldest + (tp.t - oldest) // 10), 512)
    idx = t % tp.c
    keep = (t < end) & tp.ok[idx, body] & tp.lit[idx, body]
    if not keep.any():
        raise ValueError('no settled, visible calibration states')
    t, idx, body = t[keep], idx[keep], body[keep]
    prev = tp.pad[(t[:, None] + np.arange(-EFF, 0)) % tp.c, body[:, None], 1:]
    bits = np.pad((prev > 0) & (prev != 255), ((0, 0), (0, 0), (0, NB - prev.shape[-1])))
    panel = tuple(torch.as_tensor(a, dtype=torch.float32) for a in (tp.h[idx, body], bits.reshape(len(body), -1), tp.rs[idx, body]))
    if t.min() - EFF < max(0, tp.t - tp.c + 1):
        raise ValueError('calibration rows were overwritten during sampling; retry')
    return panel, identity([hashlib.sha256(a.contiguous().numpy()).hexdigest() for a in panel])


@torch.no_grad()
def update(ckpt, trials, calibration, out, shuffle=False, lag=None):
    if out.exists():
        raise FileExistsError(out)
    net, state, missing = load_net(ckpt, 'cpu')
    if lag is not None and lag < 0:
        raise ValueError('calibration lag must be nonnegative')
    if 'learn_opt' not in state or any(k.startswith(POLICY) for k in missing):
        raise ValueError('need a resumable shared policy checkpoint')
    trunk = trunk_hash(net)
    rows, exposures, policies = zip(*(trial(run, trunk) for run in trials), strict=True)
    ids = [row['id'] for row in rows]
    if len(set(ids)) != len(ids) or any(x != exposures[0] for x in exposures):
        raise ValueError('need distinct trials matched by seed, body count, start convention and measured ticks')
    known = {identity(r['sensors']) for r in rows if r['sensors'] is not None}
    if len(known) > 1 or (any(r['sensors'] is None for r in rows) and len({r['reader'] for r in rows}) > 1):
        raise ValueError('matched trials need compatible sensor identities')
    feedback = identity(sorted(ids))
    history = episode_history(state)
    used = {r['id'] for x in history if 'feedback' in x for r in x['trials']}
    new, reused = [i for i in ids if i not in used], [i for i in ids if i in used]
    if not new:
        raise ValueError('these trial returns have already been applied')
    ctx, panel_hash = panel(calibration, trunk, lag)
    recipe = state['recipe']
    price = np.array([recipe['coin'], recipe['star']], dtype=float)
    if not np.isfinite(price).all() or (price < 0).any():
        raise ValueError('invalid progress or objective reward price')
    price /= price[0] or price[1] or 1.
    scores = np.array([price[0] * np.asarray(r['progress']) + price[1] * np.asarray(r['objectives']) for r in rows])
    def coefficients(values):
        centered = (values - values.mean(0)).mean(1)
        return np.zeros_like(centered) if np.ptp(values.sum(1)) == 0 else centered / max(abs(centered).sum(), 1e-9)

    rng = np.random.default_rng(671901)
    null = np.stack([rng.permutation(column) for column in scores.T], axis=1)
    weights = coefficients(null if shuffle else scores)
    base = {k: v.clone() for k, v in net.state_dict().items() if k.startswith(POLICY)}
    ref = policies[0]
    delta = {k: torch.stack([p[k] - ref[k] for p in policies]) for k in base}
    def mix(w):
        return {k: torch.tensordot(torch.as_tensor(w, dtype=v.dtype), v, dims=1) for k, v in delta.items()}

    for prior in history:
        if 'feedback' in prior or any(r['capture_policy_verified'] for r in rows) or len(prior.get('candidate_weights', [])) != len(rows):
            continue
        w, ix = prior['candidate_weights'], prior.get('indices', [])
        if not ix or min(ix) < 0 or max(ix) >= scores.shape[1] or not any(np.allclose(w, coefficients(z[:, ix]), atol=1e-12, rtol=1e-12) for z in (scores, null)):
            continue
        parent_path = ROOT / prior.get('parent', '')
        if parent_path.is_file():
            old = torch.load(parent_path, map_location='cpu', weights_only=False)['net']
            if any(k not in old or old[k].shape != v.shape[1:] for k, v in delta.items()):
                continue
            recovered = {k: old[k] + prior['functional_scale'] * v for k, v in mix(w).items()}
            if weights_hash(recovered, POLICY) == prior.get('result_policy'):
                raise ValueError('these trial returns reproduce the previously applied historical update')
    direction = mix(weights)

    def evaluate(head, prior=None):
        net.load_state_dict(head, strict=False)
        logits = net.act(*ctx)
        return probs(logits) if prior is None else float(kl_probs(prior, logits).mean())

    prior = evaluate(ref)
    doses = [evaluate({k: ref[k] + v[i] for k, v in delta.items()}, prior) for i in range(1, len(rows))]
    if not np.isfinite(doses).all():
        raise ValueError('nonfinite candidate policy divergence')
    target = max(0., float(np.median(doses))) if doses else 0.
    prior = evaluate(base)

    def proposal(scale):
        return {k: v + scale * direction[k] for k, v in base.items()}

    scale = measured = 0.
    if target and any(v.count_nonzero() for v in direction.values()):
        lo, hi = 0., 1.
        while hi < 256 and evaluate(proposal(hi), prior) < target:
            hi *= 2
        reached = evaluate(proposal(hi), prior)
        if not math.isfinite(reached) or reached < target:
            raise ValueError('unable to bracket the calibration dose')
        for _ in range(16):
            mid = (lo + hi) / 2
            if evaluate(proposal(mid), prior) < target:
                lo = mid
            else:
                hi = mid
        scale = (lo + hi) / 2
        updated = proposal(scale)
        measured = evaluate(updated, prior)
        if not math.isclose(measured, target, rel_tol=1e-3, abs_tol=1e-6):
            raise ValueError('calibration dose not reproduced')
        state['net'].update(updated)
    status = 'applied' if scale else 'no direction or dose'
    record = dict(feedback=feedback, parent=str(ckpt.resolve()), parent_policy=weights_hash(base, POLICY), calibration=str(calibration.resolve()), trials=rows, matched_exposure=exposures[0],
                  new_trials=new, reused_trials=reused, new_body_hours=len(new) * exposures[0]['body_hours'], shuffle=shuffle, price=price.tolist(),
                  candidate_weights=weights.tolist(), candidate_kl=doses, target_kl=target, functional_scale=scale, fitting_kl=measured, calibration_rows=len(ctx[0]), calibration_hash=panel_hash, lag=lag,
                  auxiliary_updates=int(bool(scale)), status=status)
    state['episode_credit'] = [*history, record]
    save_new(state, ckpt, out)
    print(json.dumps(dict(output=str(out), status=status, scale=scale, kl=measured)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Update One from matched per-body screen returns. The first trial is the policy reference.',
                                 epilog='Older tapes certify returns but lack capture-time policy and sensor fingerprints. Unkeyed prototype receipts identify only reproducible steps from legacy recordings in the recorded policy order.')
    ap.add_argument('--ckpt', type=Path, required=True, help='current resumable checkpoint to update')
    ap.add_argument('--trials', type=Path, nargs='+', required=True, help='ordered, closed fixed-policy trial directories on matched starts and exposure')
    ap.add_argument('--calibration', type=Path, required=True, help='trunk-compatible actor tape directory for the KL dose')
    ap.add_argument('--out', type=Path, required=True, help='new checkpoint path, never overwritten')
    ap.add_argument('--shuffle', action='store_true', help='permute the measured returns among policies independently within each paired body')
    ap.add_argument('--lag', type=int, help='additional calibration settlement lag; required when the tape lacks per-body watermarks')
    args = ap.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    update(args.ckpt, args.trials, args.calibration, args.out, args.shuffle, args.lag)
