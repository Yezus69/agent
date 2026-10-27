import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from couch.agent.goals import Selector
from motion_control_read import bootstrap, camera, gameplay, latency, rows


def goals(run):
    choices = rows(run / 'body' / 'goal_choices.jsonl')
    outcomes = rows(run / 'body' / 'goal_outcomes.jsonl')
    graded = [r for r in outcomes if 'progress' in r]
    ids = [r['id'] for r in choices]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate goal choices')
    all_ids = set(ids)
    if any(r['id'] not in all_ids for r in outcomes):
        raise ValueError('outcome has no issued goal')
    return {'choices': len(choices), 'alternatives': dict(collections.Counter(len(r['choices']) for r in choices)),
            'nonprior_picks': sum(r['pick'] != 0 for r in choices),
            'graded': len(graded), 'progress': dict(collections.Counter(r['progress'] for r in graded)),
            'usable_sensed_outcomes': sum(r.get('outcome') is not None for r in graded),
            'censored': dict(collections.Counter(r['censored'] for r in outcomes if isinstance(r.get('censored'), str))),
            'objective_event_claims': sum(bool(r.get('objective_event')) for r in graded)}


def checkpoint(path):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    s = Selector(learn=False)
    if 'goal_control' in saved:
        s.restore(saved['goal_control']['selector'])
    changed, shuffled, matched = [], [], []
    for r in s.rows:
        a = s.choose(r['context'], r['goals'])
        z = s.choose(r['context'], r['goals'], 'shuffled')
        if a['pick'] != 0:
            changed.append(r['id'])
        if z['pick'] != 0:
            shuffled.append(r['id'])
        if a['pick'] != z['pick']:
            matched.append(r['id'])
    return {'path': str(path), 'tick': saved['t'], 'rows': len(s.rows), 'seen': s.seen, 'pending': len(s.pending),
            'outcomes': dict(collections.Counter(r['outcome'] for r in s.rows)),
            'same_context_greedy_changed_from_prior': changed, 'shuffled_changed_from_prior': shuffled,
            'real_shuffled_different': matched, 'legacy_steps': saved['steps'], 'point_steps': saved.get('resume', {}).get('point', {}).get('steps')}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path)
    p.add_argument('--checkpoint', type=Path, action='append', default=[])
    p.add_argument('--arm', action='append', default=[])
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    result = {'checkpoints': [checkpoint(f) for f in a.checkpoint]}
    if a.run:
        result['goal_trace'] = goals(a.run)
    arms = {}
    for item in a.arm:
        name, source = item.split('=', 1)
        run = Path(source)
        if name in arms or not (run / 'meta.json').exists():
            raise ValueError('missing, duplicate, or incomplete evaluation arm')
        proof = rows(run / 'body' / 'frozen_state.jsonl')
        starts = [r for r in proof if r['phase'] == 'start']
        ends = [r for r in proof if r['phase'] == 'end']
        if len(starts) != 1 or len(ends) != 1 or not ends[0].get('unchanged') or starts[0]['sha256'] != ends[0]['sha256']:
            raise ValueError('missing or changed frozen learned-state proof')
        g = gameplay(run)
        if not g['available']:
            raise ValueError('missing gameplay evaluation')
        arms[name] = {'run': str(run.resolve()), 'frozen_state': proof, 'goal_trace': goals(run), 'gameplay': g, 'latency': latency(run), 'camera': camera(run), 'motion': {'bodies': []}}
    if arms:
        result['arms'] = arms
        result['bootstrap'] = bootstrap(arms, 10000, 41377)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result if not arms else {k: v['gameplay']['summary'] for k, v in arms.items()}))


if __name__ == '__main__':
    main()
