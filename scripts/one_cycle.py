import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from couch.adapter.fleet import SAVE, merge_saves
from scripts.one import args as one_args
from scripts.one_returns import identity, native_start, recorded_mode, starting_saves


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=1) + '\n')
    temporary.replace(path)


def invoke(folder, name, program, args):
    cmd = [sys.executable, str(ROOT / 'scripts' / program), *map(str, args)]
    write(folder / f'{name}-command.json', cmd)
    with (folder / f'{name}.log').open('w') as log:
        child = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            status = child.wait()
        except BaseException:
            child.terminate()
            child.wait()
            raise
    if status:
        raise subprocess.CalledProcessError(status, cmd)


def attempt(folder, complete):
    folder.mkdir(parents=True, exist_ok=True)
    previous = sorted(p for p in folder.glob('attempt-*') if p.is_dir() and p.name[8:].isdigit())
    for p in reversed(previous):
        if complete(p):
            return p, True
    path = folder / ('attempt-' + str(1 + max((int(p.name[8:]) for p in previous), default=0)).zfill(2))
    path.mkdir()
    return path, False


def shared_lease():
    lease = (Path(tempfile.gettempdir()) / f'one-actors-{os.getuid()}.lock').open('a')
    fcntl.flock(lease, fcntl.LOCK_SH)
    return lease


def receipt_tape(run):
    final = read(run / 'meta.json')
    return run / 'tapes' / Path(final['tape']).name


def horizon_multiplier(round_number):
    end = (1 << round_number.bit_length()) - 1
    while round_number != end:
        round_number -= end // 2
        end = (1 << round_number.bit_length()) - 1
    return (end + 1) // 2


def collect(folder, checkpoint, starting_save, seed, hours, a, reward, frozen=True):
    ticks = int(np.ceil(hours * 36000 / a.envs))
    starts = [native_start(starting_save)] * a.envs

    def complete(p):
        if not (p / 'meta.json').is_file() or not (p / 'config.json').is_file():
            return False
        cfg, final = read(p / 'config.json'), read(p / 'meta.json')
        receipt = final.get('screen_returns') or {}
        if (final['ticks'] != ticks or cfg['seed'] != seed or recorded_mode(p, cfg, receipt) != int(frozen)
                or cfg['pool'] or cfg['envs'] != a.envs or cfg['rt'] != a.rt or Path(cfg['ckpt']).resolve() != checkpoint
                or not final.get('tape') or not (receipt_tape(p) / 'meta.json').is_file()):
            return False
        try:
            return starts == starting_saves(p, cfg, receipt)
        except ValueError:
            return False

    run, existing = attempt(folder, complete)
    if not existing:
        save = run / 'lineage.sav'
        if starting_save.is_file():
            shutil.copyfile(starting_save, save)
        invoke(run, 'actor', 'one.py', ['--run', run, '--ckpt', checkpoint, '--lineage', save, '--envs', a.envs,
               '--body-hours', hours, '--device', a.actor_device, '--gpus', a.gpus, '--rt', a.rt, '--seed', seed,
               '--frozen', int(frozen), '--record-tape', '--tape-cap', ticks + 100, '--archive-stride', 10, '--keep-ticks', 1200, *reward])
        if not complete(run):
            raise RuntimeError(f'incomplete trial in {run}')
    return run


def replay_pool(round_dir, runs, checkpoint, seed, history):
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    new, old = [], []
    for run in runs:
        tape = receipt_tape(run)
        key = read(tape / 'meta.json')['meta']['id']
        cursor = state.get('tape_progress', {}).get(key)
        head = np.load(tape / 'head.npy')
        (new if cursor is None or (cursor[3] < head[1:]).any() else old).append(tape)
    rng = np.random.default_rng(seed)
    selected = new + [old[i] for i in sorted(rng.choice(len(old), min(len(old), history), replace=False))]
    pool = round_dir / 'training-pool'
    pool.mkdir(exist_ok=True)
    for tape in selected:
        link = pool / tape.name
        if not link.exists():
            link.symlink_to(tape)
        elif link.resolve() != tape:
            raise ValueError(f'conflicting tape name {tape.name}')
    return pool


def surgery(run, parent, result, tape, device):
    if not (run / 'surgery.json').is_file():
        invoke(run, 'surgery', 'one_surgery.py', ['--start', parent, '--end', result, '--tapes', tape, '--device', device, '--out', run / 'surgery.json'])


def propose(folder, parent, pool, tape, seed, a, reward, training, exploration=None):
    def complete(p):
        if not (p / 'net.pt').is_file() or not (p / 'config.json').is_file():
            return False
        cfg = read(p / 'config.json')
        if not cfg['resumed'] or cfg['seed'] != seed or Path(cfg['ckpt']).resolve() != parent:
            return False
        state = torch.load(p / 'net.pt', map_location='cpu', weights_only=False)
        if exploration is not None:
            key = read(exploration / 'meta.json')['meta']['id']
            cursor = state.get('tape_progress', {}).get(key)
            if cursor is None or not np.all(cursor[3] >= np.load(exploration / 'head.npy')[1:]):
                return False
        return state.get('drained', False)

    run, existing = attempt(folder, complete)
    result = run / 'net.pt'
    with shared_lease():
        if not existing:
            invoke(run, 'learner', 'one.py', ['--drain', '--learn', 1, '--no-pub', 1, '--run', run, '--ckpt', parent,
                   '--pool', pool, '--seed', seed, '--device', a.learn_device, '--lag', 0, '--adaptive-bootstrap', 1, *reward, *training])
            if not complete(run):
                raise RuntimeError(f'learner did not resume its inherited optimizer in {run}')
        surgery(run, parent, result, tape, a.learn_device)
    return result


def parameters(checkpoint, requested_meter, state=None):
    if state is None:
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    recipe = state.get('recipe')
    if 'learn_opt' not in state or not recipe or recipe.get('deep'):
        raise ValueError('this cycle needs a resumable learner and a self-contained screen/coverage reward')
    mapping = {'coin': 'coin-pay', 'star': 'star-pay', 'death': 'death-cost', 'pain': 'pain-cost', 'reach': 'reach-pay',
               'tau': 'reach-tau', 'rare': 'reach-rare', 'sub': 'reach-sub', 'gap': 'reach-gap'}
    reward = [e for k, flag in mapping.items() for e in (f'--{flag}', recipe[k])]
    curiosity = recipe.get('visual_surprise_v2', recipe.get('surprise', 0.))
    if curiosity:
        reward.extend(['--cur-pay', curiosity])
    if recipe.get('pain_reader'):
        import hashlib
        meter = requested_meter or checkpoint.parent / 'pain-reader.npz'
        if not meter.is_file() or hashlib.sha256(meter.read_bytes()).hexdigest() != recipe['pain_reader']:
            raise ValueError('supply the learned --pain-reader matching the reward recipe')
        reward.extend(['--pain-reader', meter.resolve()])
    elif requested_meter:
        raise ValueError('the starting learner uses the original screen damage reader')
    defaults = vars(one_args(['--run', '.', '--ckpt', str(checkpoint)]))
    config = checkpoint.parent / 'config.json'
    assets = checkpoint.parent / 'assets.json'
    if config.is_file() and read(config).get('learn'):
        defaults.update(read(config))
    elif assets.is_file():
        defaults.update(vars(one_args(['--run', '.', '--ckpt', str(checkpoint), *read(assets)['learner_args']])))
    groups = state['learn_opt']['param_groups']
    rate_keys = ('lr', 'vlr', 'reach_lr', 'brain_lr', 'novelty_lr')[:len(groups)]
    for key, group in zip(rate_keys, groups, strict=True):
        defaults[key] = group['lr']
    keys = ('lr', 'vlr', 'reach_lr', 'bs', 'T', 'ratio', 'gamma', 'lam', 'kl', 'ent', 'sil', 'clip', 'vault')
    if defaults['brain_lr'] or curiosity or state['cfg'].get('goals') or state['cfg'].get('objective_prices'):
        defaults['adaptive_bootstrap'] = int('policy_bootstrap' in state and not state['cfg'].get('objective_prices'))
        keys += ('brain_lr', 'wm', 'anchor', 'burn', 'adaptive_bootstrap')
    training = [e for k in keys for e in ('--' + k.replace('_', '-'), defaults[k])]
    if state['cfg'].get('goals'):
        training.extend(['--goals', 'learn'])
    if state.get('novelty', {}).get('w', 0):
        training.extend(['--novelty', state['novelty']['w'], '--novelty-lr', defaults['novelty_lr'],
                         '--novelty-gamma', state['novelty'].get('gamma', defaults['novelty_gamma'])])
    return list(map(str, reward)), list(map(str, training))


def cycle(a):
    root = a.run.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.cycle.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rounds(a, root)


def rounds(a, root):
    checkpoint, save = a.ckpt.resolve(), a.lineage.resolve() if a.lineage else None
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    revision = state['cfg'].get('revision', False)
    reward, training = parameters(checkpoint, a.pain_reader, state)
    del state
    settings = {'checkpoint': str(checkpoint), 'save': str(save) if save else None, 'seed': a.seed, 'hours_per_trial': a.hours,
                'envs': a.envs, 'rt': a.rt, 'history': a.history, 'reward': reward, 'training': training}
    config = root / 'settings.json'
    if config.is_file():
        if settings != read(config):
            raise ValueError('existing cycle settings differ from the requested run')
    else:
        write(config, settings)
    previous, i = [], 0
    while (a.rounds == 0 or i < a.rounds) and not (root / 'STOP').exists():
        row = root / f'round-{i:04}'
        row.mkdir(exist_ok=True)
        final = row / 'finished.json'
        if not final.is_file():
            seed = a.seed + 3 * i
            hours = a.hours * horizon_multiplier(i + 1)
            start = row / 'starting.sav'
            if not start.is_file() and save is not None and save.is_file():
                temporary = start.with_suffix('.tmp')
                shutil.copyfile(save, temporary)
                temporary.replace(start)
            reference = collect(row / 'reference', checkpoint, start, seed, hours, a, reward)
            training_runs = [reference]
            exploration = None
            if revision:
                exploration = collect(row / 'exploration', checkpoint, start, seed, hours, a, reward, frozen=False)
                training_runs.append(exploration)
            tape = receipt_tape(exploration or reference)
            pool = replay_pool(row, [*previous, *training_runs], checkpoint, seed, a.history)
            proposals = [propose(row / f'proposal-{j}', checkpoint, pool, tape, seed + j, a, reward, training,
                                 tape if exploration else None) for j in (1, 2)]
            trials = [reference] + [collect(row / f'trial-{j}', c, start, seed, hours, a, reward) for j, c in enumerate(proposals, 1)]
            receipts = [read(p / 'meta.json') for p in trials]
            panel_id = identity(sorted(r['screen_returns']['id'] for r in receipts))
            outputs = {}
            for name in ('outcome', 'permuted'):
                run = row / name
                if (run / 'net.pt').is_file():
                    credit = torch.load(run / 'net.pt', map_location='cpu', weights_only=False).get('episode_credit', [])
                    if not isinstance(credit, list) or not credit or credit[-1].get('feedback') != panel_id:
                        run = run / panel_id
                run.mkdir(exist_ok=True)
                dest = run / 'net.pt'
                outputs[name] = dest
                with shared_lease():
                    if not dest.is_file():
                        extra = ['--shuffle'] if name == 'permuted' else []
                        invoke(run, 'feedback', 'one_returns.py', ['--ckpt', proposals[0], '--trials', *trials, '--calibration', tape, '--out', dest, *extra])
                    surgery(run, proposals[0], dest, tape, a.learn_device)
            earned = row / 'earned.sav'
            merge_saves([start, *sorted(row.glob('*/attempt-*/lineage.sav')), *sorted(row.glob(f'*/attempt-*/sims/*/{SAVE}'))], earned)
            exploration_hours = read(exploration / 'meta.json')['body_hours'] if exploration else 0.
            write(final, {'checkpoint': str(outputs['outcome']), 'save': str(earned), 'trials': list(map(str, trials)), 'hours_per_trial': hours,
                          'reference_checkpoint': str(checkpoint), 'first_proposal': str(proposals[0]), 'alternative_proposal': str(proposals[1]),
                          'permuted': str(outputs['permuted']), 'calibration': str(tape), 'exploration': str(exploration) if exploration else None,
                          'exploration_body_hours': exploration_hours, 'new_play_body_hours': exploration_hours + sum(r['body_hours'] for r in receipts),
                          'screen_progress': [sum(r['screen_returns']['progress']) for r in receipts],
                          'confirmed_objectives': [sum(r['screen_returns']['objectives']) for r in receipts]})
        result = read(final)
        checkpoint, save = Path(result['checkpoint']), Path(result['save'])
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        previous.extend(map(Path, result['trials']))
        if result.get('exploration'):
            previous.append(Path(result['exploration']))
        i += 1
        latest = root / 'latest.json'
        if not latest.is_file() or read(latest)['rounds'] < i:
            write(latest, {'rounds': i, 'checkpoint': str(checkpoint), 'save': str(save)})
            print(json.dumps({'round': i, 'body_hours': result['new_play_body_hours'], 'checkpoint': str(checkpoint)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Continue one shared learner with settled replay and observed whole-policy returns')
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--ckpt', type=Path, help='starting shared checkpoint; inferred from an existing run')
    parser.add_argument('--lineage', type=Path, help='earned native save for the first round; omit for a new game')
    parser.add_argument('--pain-reader', type=Path)
    parser.add_argument('--body-hours', '--hours', dest='hours', type=float, help='base body-hours per matched trial (default 8); round lengths use multiples 1, 1, 2, 1, 1, 2, 4, ...')
    parser.add_argument('--envs', type=int, help='bodies per trial (default 48)')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--rounds', type=int, default=1, help='total rounds including completed rounds; zero repeats. A STOP file ends the loop between rounds.')
    parser.add_argument('--history', type=int, help='number of past, already budgeted tapes additionally available for rehearsal (default 8)')
    parser.add_argument('--rt', type=int, choices=(0, 1))
    parser.add_argument('--gpus', default='2')
    parser.add_argument('--actor-device', default='cuda:0')
    parser.add_argument('--learn-device', default='cuda:1')
    options = parser.parse_args()
    config = options.run / 'settings.json'
    saved = read(config) if config.is_file() else {}
    for key, field, default in (('hours', 'hours_per_trial', 8.), ('envs', 'envs', 48), ('seed', 'seed', 0), ('history', 'history', 8), ('rt', 'rt', 0)):
        if getattr(options, key) is None:
            setattr(options, key, saved.get(field, default))
    if saved:
        options.ckpt = options.ckpt or Path(saved['checkpoint'])
        if options.lineage is None and saved['save']:
            options.lineage = Path(saved['save'])
        if options.pain_reader is None and '--pain-reader' in saved['reward']:
            options.pain_reader = Path(saved['reward'][saved['reward'].index('--pain-reader') + 1])
    if options.ckpt is None:
        parser.error('a new run requires --ckpt')
    if not np.isfinite(options.hours) or options.hours <= 0 or options.envs <= 0 or min(options.seed, options.rounds, options.history) < 0:
        parser.error('hours and envs must be positive, seed, rounds and history nonnegative')
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    torch.set_num_threads(2)
    cycle(options)
