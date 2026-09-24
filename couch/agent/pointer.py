import base64
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

from couch.configs import load

URL = os.environ.get("COUCH_THINK_URL", "http://127.0.0.1:8091")
ROLE = ("You are System 2 of an agent playing this game from the screen. System 1 runs the avatar toward the spot you choose on the "
        "current frame, 10 times per second, and asks you again when it gets there or gets stuck. You never press buttons.")
ASK = ("This is the current frame. Choose where the avatar should go next to make progress toward the objective in the brief: a spot on "
       "walkable ground visible in this frame that leads toward the objective or toward places not yet explored. {extra}"
       "If nothing useful is visible (a wall fills the view, the way on is behind the camera), answer look=true to turn the camera. "
       "Coordinates: x from 0 (left edge) to 1000 (right edge), y from 0 (top) to 1000 (bottom). Answer in JSON.")
SCHEMA = {"type": "object", "required": ["seen", "look", "x", "y"], "properties": {"seen": {"type": "string"}, "look": {"type": "boolean"},
          "x": {"type": "integer", "minimum": 0, "maximum": 1000}, "y": {"type": "integer", "minimum": 0, "maximum": 1000}}}


class Pointer:
    def __init__(self, game, slots=4, think=False):
        self.brief, self.think = load(game)["brief"], think
        self.pool = ThreadPoolExecutor(slots)
        self.pending = {}

    def _ask(self, jpg, extra):
        body = {"messages": [{"role": "system", "content": "GAME BRIEF\n" + self.brief + "\n\n" + ROLE},
                             {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpg).decode()}},
                                                          {"type": "text", "text": ASK.format(extra=extra)}]}],
                "temperature": 0.3, "max_tokens": 400, "chat_template_kwargs": {"enable_thinking": self.think},
                "response_format": {"type": "json_schema", "json_schema": {"name": "point", "strict": True, "schema": SCHEMA}}}
        with urlopen(Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=30) as r:
            txt = json.load(r)["choices"][0]["message"]["content"]
        m = list(re.finditer(r"\{.*\}", txt, re.S))
        return json.loads(m[-1].group()) if m else None

    def ask(self, i, jpg, extra=""):
        if i not in self.pending:
            self.pending[i] = self.pool.submit(self._ask, jpg, extra)

    def ready(self, i):
        f = self.pending.get(i)
        if f is None or not f.done():
            return None
        del self.pending[i]
        try:
            return f.result() or {}
        except Exception:
            return {}
