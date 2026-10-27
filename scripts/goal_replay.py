import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.goals import Selector
from couch.agent.s2 import Local

PROMPT = '''You are reconsidering one attempt from your own play. The three images are its exact START, MIDDLE and END, in order. You attempted: {goal}.
Your game brief:\n{brief}
Your own notebook before these attempts:\n{notebook}
Compare the START and END observations. Did this attempt improve or worsen your ability to pursue the objective in the brief? progress is forward, backward, unchanged, or unknown. Forward can be a visible enabling step toward that objective; it does NOT require completing the whole objective in this short attempt. Explain the link using the brief or your own notebook and concrete before/after visual evidence. Do not call movement, a new camera view, survival or completion of an arbitrary easy subgoal progress by themselves. Backward is a visible loss of useful access or ability. Unchanged means the visible attempt made no useful change. Unknown means the images do not establish what changed; it does not simply mean the ultimate objective has not yet been completed.
Keep objective_event separate: true ONLY if a new game objective visibly completed between these images; otherwise false. Do not infer a collection or victory from merely approaching something. Describe only what these images establish. Answer JSON with progress, evidence and objective_event.'''
SCHEMA = {'type': 'object', 'properties': {'progress': {'type': 'string', 'enum': ['forward', 'backward', 'unchanged', 'unknown']},
          'evidence': {'type': 'string'}, 'objective_event': {'type': 'boolean'}}, 'required': ['progress', 'evidence', 'objective_event'], 'additionalProperties': False}


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def atomic(path, state):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--notebook', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--url', default='http://127.0.0.1:8100/v1/chat/completions')
    p.add_argument('--model', default='qwen3.8-27b-fp8')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--fit', type=int, default=0)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    endpoint = a.url.rsplit('/chat/completions', 1)[0] + '/models'
    until = time.monotonic() + 600
    while True:
        try:
            response = json.loads(urllib.request.urlopen(endpoint, timeout=5).read())
            assert a.model in [r['id'] for r in response['data']]
            break
        except Exception:
            if time.monotonic() >= until:
                raise RuntimeError('local model did not become ready')
            time.sleep(2)
    saved = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    selector = Selector(learn=bool(a.fit))
    selector.restore(saved['goal_control']['selector'])
    choices = {r['id']: r for r in rows(a.run / 'body' / 'goal_choices.jsonl')}
    attempts = [r for r in rows(a.run / 'body' / 'goal_outcomes.jsonl') if r.get('progress') == 'unknown' and not r.get('censored') and r['id'] not in selector.ids]
    if a.limit:
        attempts = attempts[:a.limit]
    brief = yaml.safe_load(Path('couch/configs/sm64.yaml').read_text())['brief']
    notebook = (a.notebook / 'notebook.md').read_text() if (a.notebook / 'notebook.md').exists() else ''
    client = Local(url=a.url, model=a.model, max_tokens=1200, temperature=0., workers=4, timeout=180,
                   log=str(a.out / 'model_raw.jsonl'))
    signature = hashlib.sha256((PROMPT + json.dumps(SCHEMA, sort_keys=True)).encode()).hexdigest()
    (a.out / 'prompt.txt').write_text(PROMPT)
    (a.out / 'manifest.json').write_text(json.dumps({'checkpoint': str(a.checkpoint.resolve()), 'model': a.model,
       'prompt_sha256': signature, 'attempts': [r['id'] for r in attempts], 'fit': bool(a.fit), 'brief_sha256': hashlib.sha256(brief.encode()).hexdigest()}, indent=2))
    def reflect(r):
        choice = choices[r['id']]
        text = PROMPT.format(goal=choice['choices'][choice['pick']], brief=brief, notebook=notebook)
        answer = client.ask(text, r['paths'], schema=SCHEMA, key=str(r['id']), scale=1).result(190)
        return r, choice, answer
    admitted, counts = 0, {}
    with ThreadPoolExecutor(4) as pool, (a.out / 'reflections.jsonl').open('a') as log:
        for k, (r, choice, answer) in enumerate(pool.map(reflect, attempts)):
            progress = answer.get('progress', 'unknown') if isinstance(answer, dict) else 'error'
            counts[progress] = counts.get(progress, 0) + 1
            value = {'forward': 1., 'backward': -1., 'unchanged': 0.}.get(progress)
            if not isinstance(answer, dict) or not str(answer.get('evidence', '')).strip():
                value = None
            row = choice | {'outcome': value, 'progress': progress, 'answer': answer, 'paths': r['paths'],
                            'frame_ticks': r['frame_ticks'], 'source': {'model': a.model, 'prompt': signature}}
            log.write(json.dumps(row) + '\n'); log.flush()
            if value is not None:
                admitted += int(selector.add(row))
                selector.update()
            if a.fit and k + 1 == len(attempts) // 2:
                saved['goal_control']['selector'] = selector.state()
                atomic(a.out / 'middle.pt', saved)
    client.close()
    if a.fit:
        selector.update(force=True)
        saved['goal_control']['selector'] = selector.state()
        atomic(a.out / 'final.pt', saved)
    report = {'attempts': len(attempts), 'answers': counts, 'newly_admitted': admitted, 'total_rows': len(selector.rows),
              'fitted': selector.seen, 'pending': len(selector.pending), 'model': a.model, 'prompt_sha256': signature}
    (a.out / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
