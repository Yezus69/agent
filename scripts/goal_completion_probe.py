import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.goals import Selector


def auc(y, p):
    positive, negative = p[y == 1], p[y == 0]
    return float(((positive[:, None] > negative).astype(float) + .5 * (positive[:, None] == negative)).mean()) if len(positive) and len(negative) else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    paths = [args.run / 'body' / f'goal_{name}.jsonl' for name in ('choices', 'outcomes')]
    inputs = [path.read_bytes() for path in paths]
    source = args.out / 'source' / 'body'
    source.mkdir(parents=True, exist_ok=True)
    for path, data in zip(paths, inputs):
        (source / path.name).write_bytes(data)
    choices, outcomes = [[json.loads(line) for line in data.splitlines()] for data in inputs]
    lookup = {r['id']: r for r in choices}
    if len(lookup) != len(choices):
        raise ValueError('duplicate choice ids')
    rows = []
    for outcome in outcomes:
        if outcome.get('worked') not in ('yes', 'no') or outcome.get('censored'):
            continue
        choice = lookup[outcome['id']]
        if any(choice[k] != outcome[k] for k in choice.keys() & outcome.keys()):
            raise ValueError('choice/outcome identity mismatch')
        rows.append(choice | outcome)
    rows.sort(key=lambda r: (r['end'], r['id']))
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('duplicate completion labels')
    selector = Selector(learn=False)
    x = np.stack([selector.features(r['context'], r['goals'])[r['pick']] for r in rows])
    y = np.array([r['worked'] == 'yes' for r in rows], float)
    bodies = np.array([r['body'] for r in rows])
    unique = np.unique(bodies)
    if len(unique) < 4:
        raise ValueError('too few independent bodies')
    rng = np.random.default_rng(47261)
    draws = rng.integers(0, len(unique), (10000, len(unique)))
    reports, weights, records, permutations, body_errors = {}, {}, [], [], {}
    for fraction in (.5, 1.):
        predictions = np.full((len(rows), 8), np.nan)
        fold_counts = []
        for body in unique:
            held = np.flatnonzero(bodies == body)
            available = np.flatnonzero(bodies != body)
            train = available[:int(len(available) * fraction)]
            if np.intersect1d(train, held).size or not len(train):
                raise ValueError('invalid body split')
            xt, yt = x[train], y[train] * 2 - 1
            gram = xt.T @ xt + 2 * np.eye(x.shape[1])
            fit = [np.linalg.solve(gram, xt.T @ yt)]
            context = np.zeros(x.shape[1])
            context[:33] = np.linalg.solve(xt[:, :33].T @ xt[:, :33] + 2 * np.eye(33), xt[:, :33].T @ yt)
            fit.append(context)
            for repeat in range(5):
                order = np.random.default_rng(72317 + int(body) * 100 + repeat).permutation(len(train))
                fit.append(np.linalg.solve(gram, xt.T @ yt[order]))
                permutations.append({'fraction': fraction, 'held_body': int(body), 'repeat': repeat, 'train_ids': [rows[i]['id'] for i in train], 'shuffle': order.tolist()})
            w = np.stack(fit, axis=1)
            weights[f'f{fraction}_b{body}'] = w
            predictions[held, :7] = np.clip((x[held] @ w + 1) / 2, 0, 1)
            predictions[held, 7] = y[train].mean()
            fold_counts.append({'held_body': int(body), 'train': len(train), 'test': len(held), 'test_positive': int(y[held].sum()), 'latest_training_end': int(rows[train[-1]]['end'])})
        if not np.isfinite(predictions).all():
            raise ValueError('unpredicted held observations')
        loss = np.square(predictions - y[:, None])
        per_body = np.stack([loss[bodies == body].mean(0) for body in unique])
        body_errors[fraction] = per_body
        comparisons = {}
        for name, reference in [('context_only', per_body[:, 1]), ('shuffled_mean', per_body[:, 2:7].mean(1)), ('constant', per_body[:, 7])]:
            difference = per_body[:, 0] - reference
            comparisons[name] = {'brier_difference': float(difference.mean()), 'relative_reduction': float(1 - per_body[:, 0].mean() / reference.mean()), 'ci95': np.quantile(difference[draws].mean(1), [.025, .975]).tolist()}
        reports[str(fraction)] = {'folds': fold_counts, 'brier_equal_body': dict(zip(['real', 'context_only', 'shuffle0', 'shuffle1', 'shuffle2', 'shuffle3', 'shuffle4', 'constant'], per_body.mean(0).tolist())), 'auc_pooled': [auc(y, predictions[:, k]) for k in range(8)], 'comparisons': comparisons}
        reports[str(fraction)]['per_body_brier'] = [{'body': int(body), 'errors': per_body[j].tolist()} for j, body in enumerate(unique)]
        records += [{'fraction': fraction, 'id': r['id'], 'body': r['body'], 'completion': int(y[i]), 'prediction': predictions[i].tolist()} for i, r in enumerate(rows)]
    later = body_errors[1.][:, 0] - body_errors[.5][:, 0]
    report = {'scope': 'Own completion-label predictability only; no gameplay or objective-value claim. Prefix fits use retrospectively graded outcomes, not live checkpoint times. These diagnostic weights are not promoted.', 'sources': {str(p.resolve()): hashlib.sha256(data).hexdigest() for p, data in zip(paths, inputs)}, 'retained_source': str(source.parent.resolve()), 'rows': len(rows), 'worked': dict(collections.Counter(r['worked'] for r in rows)), 'body_clusters': unique.tolist(), 'outcome': 'worked yes=1, no=0; partly and censored excluded', 'features': 'Executed goal in its original64Dcontext and256Dgoal embedding,97fixed features. Context-only uses first33.', 'fit': 'Ridge2, leave-one-body-out; five outcome permutations perfold; no evaluator inputs.', 'uncertainty': 'Paired body bootstrap10000draws seed47261; Brier is mean of body means, AUC pooled.', 'prefixes': reports, 'full_minus_half': {'brier_difference': float(later.mean()), 'ci95': np.quantile(later[draws].mean(1), [.025, .975]).tolist()}}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    (args.out / 'predictions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    (args.out / 'permutations.json').write_text(json.dumps(permutations))
    np.savez(args.out / 'weights.npz', **weights)
    print(json.dumps({'rows': len(rows), 'prefixes': reports}), flush=True)


if __name__ == '__main__':
    main()
