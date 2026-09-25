import base64
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

from couch.configs import load

URL = os.environ.get("COUCH_THINK_URL", "http://127.0.0.1:8091")


class Pointer:
    def __init__(self, game, role, schema, slots=4, think=False):
        self.brief, self.role, self.schema, self.think = load(game)["brief"], role, schema, think
        self.pool = ThreadPoolExecutor(slots)
        self.pending = {}

    def _ask(self, jpg, prompt):
        body = {"messages": [{"role": "system", "content": "GAME BRIEF\n" + self.brief + "\n\n" + self.role},
                             {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpg).decode()}},
                                                          {"type": "text", "text": prompt}]}],
                "temperature": 0.3, "max_tokens": 400, "chat_template_kwargs": {"enable_thinking": self.think},
                "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": self.schema}}}
        with urlopen(Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=30) as r:
            txt = json.load(r)["choices"][0]["message"]["content"]
        m = list(re.finditer(r"\{.*\}", txt, re.S))
        return json.loads(m[-1].group()) if m else None

    def ask(self, i, jpg, prompt):
        if i not in self.pending:
            self.pending[i] = self.pool.submit(self._ask, jpg, prompt)

    def ready(self, i):
        f = self.pending.get(i)
        if f is None or not f.done():
            return None
        del self.pending[i]
        try:
            return f.result() or {}
        except Exception:
            return {}
