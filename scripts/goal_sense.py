import argparse
import base64
import collections
import hashlib
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.s2 import S2, QUIET, parse

PROMPT = '''These are two observations from your own game. You are deciding which state you would prefer to continue from to achieve the objective in the brief. The observations may be identical, reversed in time, or show different camera views of the same situation. You are not told the attempted goal or any earlier judgement.
Brief:\n{brief}
Choose first, last, equal, or unknown. Compare only visible access, capability, resources or completed objectives relevant to the brief. Do not treat movement or novelty alone as progress. Do not invent unseen terrain, routes, collection, death or victory. If camera/occlusion prevents comparison, say unknown. Equal means neither visible state offers a meaningful advantage. Explain the concrete evidence briefly. objective_event is true only if the LAST image visibly establishes a new completed game objective compared with the FIRST; otherwise false. Return preference, evidence and objective_event as JSON.'''
SCHEMA = {'type': 'object', 'properties': {'preference': {'type': 'string', 'enum': ['first', 'last', 'equal', 'unknown']}, 'evidence': {'type': 'string'}, 'objective_event': {'type': 'boolean'}}, 'required': ['preference', 'evidence', 'objective_event'], 'additionalProperties': False}


def claude(text, paths, model):
    content = [{'type': 'text', 'text': text}] + [{'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': base64.b64encode(Path(p).read_bytes()).decode()}} for p in paths]
    message = {'type': 'user', 'message': {'role': 'user', 'content': content}}
    with tempfile.TemporaryDirectory(prefix='agent-goal-sense-') as directory:
        command = [str(Path.home() / '.local/bin/claude'), '--print', '--model', model, '--input-format', 'stream-json', '--output-format', 'stream-json', '--verbose', '--tools', '', '--strict-mcp-config', '--mcp-config', '{"mcpServers":{}}', '--setting-sources', '', '--system-prompt', QUIET, '--no-session-persistence', '--permission-mode', 'dontAsk', '--json-schema', json.dumps(SCHEMA)]
        result = subprocess.run(command, input=json.dumps(message) + '\n', capture_output=True, text=True, cwd=directory, timeout=150)
    events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{')]
    raw = next((event for event in reversed(events) if event.get('type') == 'result'), {'error': result.stderr[-1000:]})
    answer = raw.get('structured_output') or parse(raw.get('result', ''))
    return answer, {k: raw.get(k) for k in ('is_error', 'modelUsage', 'usage', 'total_cost_usd', 'error')}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--provider', choices=('claude', 'codex'), required=True)
    p.add_argument('--model', default='haiku')
    p.add_argument('--limit', type=int, default=8)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in (a.run / 'body' / 'goal_outcomes.jsonl').read_text().splitlines()]
    examples = [r for r in rows if r.get('progress') == 'unknown' and not r.get('censored')][:a.limit]
    brief = yaml.safe_load(Path('couch/configs/sm64.yaml').read_text())['brief']
    text = PROMPT.format(brief=brief)
    items = [(r['id'], variant, paths) for r in examples for variant, paths in
             [('forward', [r['paths'][0], r['paths'][-1]]), ('reverse', [r['paths'][-1], r['paths'][0]]), ('same', [r['paths'][0], r['paths'][0]])]]
    (a.out / 'manifest.json').write_text(json.dumps({'provider': a.provider, 'model': a.model, 'prompt_sha256': hashlib.sha256(text.encode()).hexdigest(), 'items': items}, indent=2))
    (a.out / 'prompt.txt').write_text(text)
    client = S2(model=a.model, effort='medium', max_weekly=80, workers=4) if a.provider == 'codex' else None
    def ask(item):
        key, variant, paths = item
        if client:
            answer = client.ask(text, paths, schema=SCHEMA, model=a.model, cap=80, key=f'{key}:{variant}', scale=1).result(150)
            meta = {'weekly': client.weekly}
        else:
            answer, meta = claude(text, paths, a.model)
        return {'id': key, 'variant': variant, 'paths': paths, 'answer': answer, 'meta': meta}
    with ThreadPoolExecutor(4) as pool, (a.out / 'answers.jsonl').open('a') as out:
        for row in pool.map(ask, items):
            out.write(json.dumps(row) + '\n'); out.flush()
    if client:
        client.close()
    print(json.dumps({'queries': len(items), 'provider': a.provider}), flush=True)


if __name__ == '__main__':
    main()
