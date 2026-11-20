import argparse
import hashlib
import json
import math
import re
import tempfile
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from couch.agent.one import BRAIN, EFF, EYES, NB, POLICY, Tape, TwoHot, brain, eff_of, episode_history, goal_context, kl_probs, load_net, parts, probs, tape_windows, trunk_hash, weights_hash
from couch.adapter.fleet import SAVE, merge_saves
from scripts.one_controls import save_new


def read(path):
    return json.loads(path.read_text())


def identity(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def native_start(path):
    if not path.is_file():
        return None
    with tempfile.TemporaryDirectory() as directory:
        merged = Path(directory) / SAVE
        merge_saves([path], merged)
        return hashlib.sha256(merged.read_bytes()).hexdigest() if merged.is_file() else None


def starting_saves(run, config, receipt):
    n = config['envs']
    starts = config.get('starting_saves', receipt.get('starting_saves'))
    if 'starting_saves' in config or 'starting_saves' in receipt:
        if (not isinstance(starts, list) or len(starts) != n or starts != receipt.get('starting_saves', starts)
                or any(x is not None and (not isinstance(x, str) or not re.fullmatch('[0-9a-f]{64}', x)) for x in starts)):
            raise ValueError(f'{run}: inconsistent captured native starting saves')
        return starts
    sidecar = run / 'starting-save.sha256'
    if sidecar.is_file():
        rows = [line.split(maxsplit=1) for line in sidecar.read_text().splitlines() if line.strip()]
        digests = {r[0] for r in rows}
        if len(digests) != 1 or not re.fullmatch('[0-9a-f]{64}', rows[0][0]):
            raise ValueError(f'{run}: inconsistent starting-save receipt')
        digest = rows[0][0]
        names = [Path(r[1].lstrip('*')) for r in rows if len(r) == 2]
        if len(names) > 1 and config.get('lineage'):
            lineage = Path(config['lineage']).resolve()
            if not any(lineage in (p.resolve(), (run / p).resolve()) for p in names):
                raise ValueError(f'{run}: starting-save receipt names a different lineage')
        for r in rows:
            if len(r) == 2:
                path = Path(r[1].lstrip('*'))
                for source in (path, run / path):
                    if source.is_file() and hashlib.sha256(source.read_bytes()).hexdigest() == digest:
                        return [native_start(source)] * n
        return [digest] * n
    row = run.parent.parent
    command = run / 'actor-command.json'
    if command.is_file() and re.fullmatch(r'round-\d+', row.name) and re.fullmatch(r'attempt-\d+', run.name):
        argv = read(command)
        flags = dict(zip(argv, argv[1:]))
        if config.get('lineage') and flags.get('--lineage') == config['lineage'] and flags.get('--run') == config.get('run'):
            source = row / 'starting.sav'
            if source.is_file() or (int(row.name[6:]) == 0 and (row.parent / 'settings.json').is_file() and not read(row.parent / 'settings.json').get('save')):
                return [native_start(source)] * n
    if not config.get('lineage') and all((run / 'sims' / f'sim{i}').is_dir() and not (run / 'sims' / f'sim{i}' / SAVE).exists() for i in range(n)):
        return [None] * n
    raise ValueError(f'{run}: missing evidence of the native starting saves')


def recorded_mode(run, config, receipt):
    mode = config.get('frozen', receipt.get('frozen'))
    if mode is None and (run / 'actor-command.json').is_file():
        argv = read(run / 'actor-command.json')
        mode = {'0': 0, '1': 1}.get(str(dict(zip(argv, argv[1:])).get('--frozen')))
    return mode if mode in (0, 1) and receipt.get('frozen', mode) == mode else None


def trial(run, eyes, cfg):
    config, final = read(run / 'config.json'), read(run / 'meta.json')
    ticks, bodies = final['ticks'], config['envs']
    if ticks <= 0 or bodies <= 0 or not math.isclose(final['body_hours'], ticks * bodies / 36000, abs_tol=.000051):
        raise ValueError(f'{run}: inconsistent measured exposure')
    receipt = final.get('screen_returns')
    if (recorded_mode(run, config, receipt or {}) != 1 or config['pool'] or config.get('goal_p')
            or config.get('coach') or config.get('coach_proposal') or final.get('training_proposals')):
        raise ValueError(f'{run}: need a frozen trial without exploration or external guidance')
    starts = starting_saves(run, config, receipt or {})
    checkpoint = Path((receipt or {}).get('checkpoint', config['ckpt']))
    if not checkpoint.is_file():
        checkpoint = ROOT / checkpoint
    net, state, missing = load_net(checkpoint, 'cpu')
    trunk = trunk_hash(net)
    if net.cfg != cfg or weights_hash(net.state_dict(), EYES)[:12] != eyes:
        raise ValueError(f'{run}: incompatible controller architecture or frozen eyes')
    if trunk != config['trunk'] or any(k.startswith(POLICY + ('reach.',)) for k in missing) or state.get('rl_updates', 0) != config['start_rl_updates']:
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
    raw_objectives = counts[:, 1].copy()
    if raw_objectives.any() and not config.get('record_high_objectives'):
        if final.get('tape'):
            path = run / 'tapes' / Path(final['tape']).name
            tape = Tape(str(path if path.is_dir() else ROOT / final['tape']))
            if tape.t == ticks and tape.c >= ticks and tape.n == bodies and tape.meta.get('brain'):
                rows = np.arange(ticks)
                if not np.array_equal((tape.won[:ticks] != 0).sum(0), raw_objectives):
                    raise ValueError(f'{run}: raw objective receipt does not match the recorded markers')
                counts[:, 1] = [np.count_nonzero(tape.objective_marks(rows, b)) for b in range(bodies)]
            elif cfg.get('objective_prices'):
                raise ValueError(f'{run}: incomplete objective counter history for this legacy receipt')
        elif cfg.get('objective_prices'):
            raise ValueError(f'{run}: the original objective counter history is missing')
    match = {k: config.get(k) for k in ('seed', 'envs', 'rt', 'legacy_boot', 'stuck', 'restart_every', 'reach_tau', 'reach_gap', 'reach_rare', 'reach_sub')}
    match.update(ticks_per_body=ticks, body_hours=ticks * bodies / 36000, saved_start=bool(config.get('lineage')), reach=weights_hash(net.state_dict(), ('reach.',)))
    capture = capture or identity([match, trunk, signature, counts.tolist()])
    match.update(saved_start=any(s is not None for s in starts), starting_saves=starts)
    row = dict(id=capture, run=str(run.resolve()), checkpoint=str(checkpoint), policy=signature, trunk=trunk,
               progress=counts[:, 0].tolist(), objectives=counts[:, 1].tolist(), reader=config.get('reader'), sensors=(receipt or {}).get('sensors'),
               capture_policy_verified=receipt is not None, pending_objectives=len(final.get('unconfirmed_objectives', [])),
               wall_seconds=final['wall_seconds'], controller_intervals=final.get('rt', {}).get('controller_intervals'))
    if not np.array_equal(counts[:, 1], raw_objectives):
        row['raw_objectives'] = raw_objectives.tolist()
    return row, match, {k: v for k, v in net.state_dict().items() if k.startswith(BRAIN + POLICY)}


def skill_readout(net, bt, P, keep, th):
    q = parts(net, th, bt, P, 1.)
    goals = net.goals
    h = q['h'][:, P:-1]
    intent = bt['intent'][:, P:-1]
    redraw = keep & (intent > goals.choices) & (bt['age'][:, P:-1] == 0)
    pick = goals.skill_value.choose(h[redraw], goals.skills)
    trace = bt.get('goal_trace')
    choices = [pick]
    if trace is not None:
        trace = trace[:, P:-1].float().nan_to_num()
        if goals.dynamics is not None and goals.patch_query is None:
            choices[0] = (pick.clamp_min(1e-12).log() + trace[redraw][:, :pick.shape[-1]]).softmax(-1)
        if goals.aim is not None:
            drawn = redraw & (trace[..., 26] == 1)
            pair = trace[..., 28:48][drawn].unflatten(-1, (2, 10))
            task = None if 'task' not in bt else bt['task'][:, P:-1][drawn]
            comparison = None if 'comparison' not in bt else bt['comparison'][:, P:-1][drawn]
            choices.append(goals.patch_policy(h[drawn], pair, task, comparison))
        if goals.revision is not None:
            for version in range(1, goals.revision.version + 1):
                decided = keep & (trace[..., 57] == version) & (trace[..., 59] < 0)
                if decided.any():
                    rows = trace[decided]
                    direction = goals.revision.contrast(rows[..., 28:48].unflatten(-1, (2, 10)), rows[..., 27].long()) if version == 2 else None
                    changed = goals.revision.prob(h[decided], rows[..., 60:65], version=version, contrast=direction)
                    choices.append(torch.stack((1-changed, changed), -1))
    categorical = torch.cat([F.pad(x, (0, pick.shape[-1] - x.shape[-1])) for x in choices])
    return q['lg'][keep], None, categorical


def panel(path, trunks, eyes, lag, goal_net=None):
    tp = Tape(str(path))
    rng = np.random.default_rng(38713)
    if len(tp.head) == 1 and (lag is None or lag <= 0):
        raise ValueError('this calibration tape has no settled watermark; specify a positive --lag')
    oldest = max(0, tp.t - tp.c + 1)
    burn = tp.replay_burn(trunks, eyes)
    if goal_net is not None and not tp.meta.get('goals'):
        raise ValueError('closed-loop goal calibration requires a tape with the controller’s recorded choices')
    if burn or goal_net is not None:
        P = max(EFF if goal_net is None or goal_net.goals.far is None else goal_net.goals.far_span, burn)
        sample = tape_windows([tp], rng, 8, 128, P, lag or 0)
        if sample is None or max(0, tp.t - tp.c + 1) != oldest:
            raise ValueError(f'need settled replay windows with {P} ticks of intact history')
        bt = {k: torch.from_numpy(v) for k, v in sample.items()}
        scored = slice(P, -1)
        keep = torch.from_numpy((sample['ok'] & sample['lit'])[:, scored])
        skills = goal_net is not None and goal_net.goals.skills is not None
        th = TwoHot() if skills else None
        if skills:
            keep &= parts(goal_net, th, bt, P, 1.)['valid']
        elif goal_net is not None:
            ctx = goal_context(goal_net, bt, bt['h'].float(), P)
            if ctx is None:
                raise ValueError('no captured goal choices in the calibration windows')
            keep &= ctx['valid'][:, :-1] & ctx['pick_mu'][:, :-1].isfinite()
        if goal_net is not None and not (keep & (bt['intent'][:, scored] != 0) & (bt['age'][:, scored] == 0)).any():
            raise ValueError('no eligible goal redraw in the calibration windows')
        if not keep.any():
            raise ValueError('no settled, visible calibration states')
        rs = torch.from_numpy(sample['rs'][:, scored])[keep].float()
        ef = eff_of(bt['pad'])[:, P - 1:-2][keep]
        digest = identity([hashlib.sha256(a.contiguous().numpy()).hexdigest() for a in (*bt.values(), keep, rs)])

        def readout(net):
            h = brain(net, bt) if burn else bt['h'].float()
            if skills:
                return skill_readout(net, bt | {'h': h}, P, keep, th)
            state = h[:, scored][keep]
            base = net.act(state, ef, rs)
            if goal_net is None:
                return base, None, None
            ctx = goal_context(net, bt, h, P)
            draw = (bt['age'][:, scored][keep] == 0) & (bt['intent'][:, scored][keep] != 0)
            held = (base + ctx['effect'][:, :-1][keep])[~draw]
            e = net.goals.goal(bt['e'][:, scored][keep][draw])
            hd = state[draw]
            options = net.goals.candidates(hd, e)
            all_draws = base[draw, None] + net.goals.effect(hd[:, None], e[:, None], options)
            return held, all_draws, net.goals.choose(hd)

        return readout, int(keep.sum()), digest
    body = rng.integers(tp.n, size=2048)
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
    return lambda net: (net.act(*panel), None, None), len(body), identity([hashlib.sha256(a.contiguous().numpy()).hexdigest() for a in panel])


@torch.no_grad()
def update(ckpt, trials, calibration, out, shuffle=False, lag=None):
    if out.exists():
        raise FileExistsError(out)
    net, state, missing = load_net(ckpt, 'cpu')
    if lag is not None and lag < 0:
        raise ValueError('calibration lag must be nonnegative')
    if 'learn_opt' not in state or any(k.startswith(POLICY) for k in missing):
        raise ValueError('need a resumable shared policy checkpoint')
    eyes = weights_hash(net.state_dict(), EYES)[:12]
    rows, exposures, policies = zip(*(trial(run, eyes, net.cfg) for run in trials), strict=True)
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
    trunks = {trunk_hash(net), *(row['trunk'] for row in rows)}
    logits, calibration_rows, panel_hash = panel(calibration, trunks, eyes, lag, net if net.goals is not None else None)
    recipe = state['recipe']
    price = np.array([recipe['coin'], recipe['star']], dtype=float)
    if not np.isfinite(price).all() or (price < 0).any():
        raise ValueError('invalid progress or objective reward price')
    price /= price[0] or price[1] or 1.
    progress = np.array([r['progress'] for r in rows])
    if net.objective_first:
        progress = progress > 0
    scores = price[0] * progress + price[1] * np.array([r['objectives'] for r in rows])
    def coefficients(values):
        centered = (values - values.mean(0)).mean(1)
        return np.zeros_like(centered) if np.ptp(values.sum(1)) == 0 else centered / max(abs(centered).sum(), 1e-9)

    rng = np.random.default_rng(671901)
    null = np.stack([rng.permutation(column) for column in scores.T], axis=1)
    weights = coefficients(null if shuffle else scores)
    trained = BRAIN + POLICY if len(trunks) > 1 else POLICY
    original = {k: v.clone() for k, v in net.state_dict().items() if k.startswith(trained)}
    base = {k: original[k] for k, p in net.named_parameters() if k in original and p.requires_grad and p.is_floating_point()}
    ref = {k: policies[0][k] for k in base}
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
            recovered = old | {k: old[k] + prior['functional_scale'] * v for k, v in mix(w).items()}
            if weights_hash(recovered, POLICY) == prior.get('result_policy'):
                raise ValueError('these trial returns reproduce the previously applied historical update')
    direction = mix(weights)

    def evaluate(head, prior=None):
        net.load_state_dict(head, strict=False)
        held, draws, pick = logits(net)
        if prior is None:
            return probs(held), None if draws is None else probs(draws), pick
        total = kl_probs(prior[0], held).sum()
        if pick is not None:
            choice_kl = prior[2].clamp_min(1e-12).log() - pick.clamp_min(1e-12).log()
            if draws is not None:
                choice_kl = choice_kl + kl_probs(prior[1], draws)
            total += (prior[2] * choice_kl).sum()
        return float(total / calibration_rows)

    prior = evaluate(policies[0])
    doses = [evaluate(p, prior) for p in policies[1:]]
    if not np.isfinite(doses).all():
        raise ValueError('nonfinite candidate policy divergence')
    target = max(0., float(np.median(doses))) if doses else 0.
    prior = evaluate(original)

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
    record = dict(feedback=feedback, parent=str(ckpt.resolve()), parent_policy=weights_hash(original, POLICY), calibration=str(calibration.resolve()), trials=rows, matched_exposure=exposures[0],
                  new_trials=new, reused_trials=reused, new_body_hours=len(new) * exposures[0]['body_hours'], shuffle=shuffle, price=price.tolist(),
                  candidate_weights=weights.tolist(), candidate_kl=doses, target_kl=target, functional_scale=scale, fitting_kl=measured, calibration_rows=calibration_rows, calibration_hash=panel_hash, lag=lag,
                  auxiliary_updates=int(bool(scale)), status=status)
    state['episode_credit'] = [*history, record]
    save_new(state, ckpt, out)
    print(json.dumps(dict(output=str(out), status=status, scale=scale, kl=measured)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Update One from matched per-body screen returns. The first trial is the policy reference.',
                                 epilog='Older tapes certify returns but lack capture-time policy and sensor fingerprints. Unkeyed prototype receipts identify only reproducible steps from legacy recordings in the recorded policy order.')
    ap.add_argument('--ckpt', type=Path, required=True, help='current resumable checkpoint to update')
    ap.add_argument('--trials', type=Path, nargs='+', required=True, help='ordered, closed fixed-policy trial directories on matched starts and exposure')
    ap.add_argument('--calibration', type=Path, required=True, help='actor tape for the KL dose; differing brains require replay inputs from the same frozen eyes')
    ap.add_argument('--out', type=Path, required=True, help='new checkpoint path, never overwritten')
    ap.add_argument('--shuffle', action='store_true', help='permute the measured returns among policies independently within each paired body')
    ap.add_argument('--lag', type=int, help='additional calibration settlement lag; required when the tape lacks per-body watermarks')
    args = ap.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    update(args.ckpt, args.trials, args.calibration, args.out, args.shuffle, args.lag)
