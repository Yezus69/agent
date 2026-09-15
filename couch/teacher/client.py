import base64
import http.client
import json
import socket
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

import cv2
import numpy as np

from couch.teacher.schema import COLS, MAX_TOKENS, ROWS, SCHEMA, THINKING, valid

WIDTH = {70: 320, 140: 600, 280: 880, 560: 1280}
IDLE_S = 5.0


def decode(jpeg):
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


def encode(bgr):
    return cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def resize(bgr, w):
    h0, w0 = bgr.shape[:2]
    return cv2.resize(bgr, (w, round(h0 * w / w0)), interpolation=cv2.INTER_CUBIC if w > w0 else cv2.INTER_AREA)


def image_width(im, budget, model=None):
    if model != "qwen":
        return WIDTH[budget]
    h, w = im.shape[:2]
    cols = max(1, int((budget * w / h) ** 0.5))
    while cols > 1 and cols * max(1, int(cols * h / w + 0.5)) > budget:
        cols -= 1
    return 32 * cols


def image_part(jpeg, budget, model=None):
    im = decode(jpeg)
    width = image_width(im, budget, model)
    data = jpeg if im.shape[1] == width else encode(resize(im, width))
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(data).decode()}}


def som(jpeg, grid=(COLS, ROWS)):
    im = resize(decode(jpeg), WIDTH[280])
    h, w = im.shape[:2]
    cols, rows = grid
    for c in range(cols):
        for r in range(rows):
            x, y = round(c * w / cols), round(r * h / rows)
            cv2.rectangle(im, (x, y), (round((c + 1) * w / cols), round((r + 1) * h / rows)), (0, 0, 0), 1)
            for color, thick in (((0, 0, 0), 4), ((0, 255, 255), 1)):
                cv2.putText(im, f"{chr(65 + c)}{r + 1}", (x + 4, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thick)
    return encode(im)


def som_box(label, grid=(COLS, ROWS)):
    cols, rows = grid
    c, r = ord(label[0]) - 65, int(label[1:]) - 1
    assert 0 <= c < cols and 0 <= r < rows, label
    return [round(r * 1000 / rows), round(c * 1000 / cols), round((r + 1) * 1000 / rows), round((c + 1) * 1000 / cols)]


@dataclass
class Reply:
    text: str
    obj: object
    ok: bool
    finish: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    aborted: bool


class Client:
    def __init__(self, url="http://127.0.0.1:8090", timeout=180):
        u = urlsplit(url)
        self.host, self.port, self.timeout = u.hostname, u.port or 80, timeout
        self.conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        self.aborts, self.last = 0, 0.0

    def model(self):
        self.conn.request("GET", "/v1/models")
        name = json.loads(self.conn.getresponse().read())["data"][0]["id"]
        self.image_model = next((m for m in ("gemma", "qwen") if m in name.lower()), None)
        if self.image_model is None:
            raise ValueError(f"Unknown teacher image encoding: {name}")
        return dict(name=name, image_model=self.image_model)

    def chat(self, messages, kind, schema=None, thinking=None):
        schema = schema or SCHEMA[kind]
        body = {
            "messages": messages,
            "temperature": 0,
            "max_tokens": MAX_TOKENS[kind],
            "response_format": {"type": "json_schema", "json_schema": {"name": kind.lower(), "schema": schema}},
            "chat_template_kwargs": {"enable_thinking": kind in THINKING if thinking is None else bool(thinking)},
        }
        n, t0 = self.aborts, time.perf_counter()
        if t0 - self.last > IDLE_S:
            self.conn.close()
        for attempt in range(2):
            try:
                self.conn.request(
                    "POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"}
                )
                r = json.loads(self.conn.getresponse().read())
                break
            except (OSError, http.client.HTTPException, ValueError) as e:
                self.conn.close()
                dt = time.perf_counter() - t0
                if n != self.aborts:
                    return Reply(str(e), None, False, "aborted", 0, 0, dt, True)
                if attempt or dt > 0.5:
                    return Reply(str(e), None, False, "error", 0, 0, dt, False)
        seconds, self.last = time.perf_counter() - t0, time.perf_counter()
        if n != self.aborts:
            return Reply("", None, False, "aborted", 0, 0, seconds, True)
        if "choices" not in r:
            return Reply(json.dumps(r.get("error", r)), None, False, "error", 0, 0, seconds, False)
        c, u = r["choices"][0], r.get("usage", {})
        text, finish = c["message"].get("content") or "", c.get("finish_reason") or ""
        try:
            o = json.loads(text)
        except ValueError:
            o = None
        ok = o is not None and finish == "stop" and valid(kind, o, schema)
        return Reply(text, o, ok, finish, u.get("prompt_tokens", 0), u.get("completion_tokens", 0), seconds, False)

    def abort(self):
        self.aborts += 1
        s = self.conn.sock
        if s is not None:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def health(self):
        try:
            c = http.client.HTTPConnection(self.host, self.port, timeout=3)
            c.request("GET", "/health")
            return json.loads(c.getresponse().read()).get("status") == "ok"
        except (OSError, http.client.HTTPException, ValueError):
            return False
