"""Minimal OpenAI-compatible chat client with image support (llama.cpp server).

The coach model is any endpoint that speaks /v1/chat/completions with
image_url parts. Local Gemma/Qwen via llama-server today; an API model
for a rare deep review is the same call with a different base_url.
"""

from __future__ import annotations

import base64
import io
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np


def _png_data_uri(image, min_width: int = 480) -> str:
    from PIL import Image
    if isinstance(image, (str, Path)):
        im = Image.open(image).convert("RGB")
    else:
        im = Image.fromarray(np.asarray(image, dtype=np.uint8))
    if im.width < min_width:
        f = int(np.ceil(min_width / im.width))
        im = im.resize((im.width * f, im.height * f), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, base_url: str = "http://127.0.0.1:8090", *, model: str = "local",
                 timeout: float = 300.0, max_tokens: int = 1500, temperature: float = 0.5,
                 log=None) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = float(timeout)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.log = log
        self.calls = 0
        self.total_seconds = 0.0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def health(self) -> bool:
        try:
            with urllib.request.urlopen(self.base_url + "/health", timeout=5) as r:
                return json.loads(r.read().decode())["status"] == "ok"
        except Exception:  # noqa: BLE001
            return False

    def chat(self, messages: list[dict], images: list | None = None, *, max_tokens: int | None = None,
             temperature: float | None = None, extra: dict | None = None, suffix: str | None = None,
             attempts: int = 3, timeout: float | None = None) -> str:
        """messages: [{"role","content"}]; images attach to the last user message, after its text and before
        ``suffix`` (text that changes every call goes last, so the server's prompt cache keeps the prefix).
        ``extra`` is merged into the request (e.g. {"chat_template_kwargs": {"enable_thinking": False}} for a
        model that thinks by default and can spend its whole token budget doing so)."""
        msgs = [dict(m) for m in messages]
        if images or suffix:
            last = msgs[-1]
            assert last["role"] == "user"
            parts = [{"type": "text", "text": last["content"]}]
            for im in images or ():
                parts.append({"type": "image_url", "image_url": {"url": _png_data_uri(im)}})
            if suffix:
                parts.append({"type": "text", "text": suffix})
            last["content"] = parts
        payload = {
            "model": self.model, "messages": msgs,
            "max_tokens": self.max_tokens if max_tokens is None else int(max_tokens),
            "temperature": self.temperature if temperature is None else float(temperature),
        }
        if extra:
            payload.update(extra)
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.base_url + "/v1/chat/completions", data=data,
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        last_err: Exception | None = None
        for attempt in range(max(1, int(attempts))):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout if timeout is None else float(timeout)) as r:
                    body = json.loads(r.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:500]
                last_err = LLMError(f"HTTP {e.code}: {detail}")
                if e.code < 500 and e.code != 429:
                    raise last_err from e
            except Exception as e:  # noqa: BLE001
                last_err = e
            if attempt + 1 < attempts:
                time.sleep(2.0 * (attempt + 1))
        else:
            raise LLMError(f"chat failed after retries: {last_err}")
        dt = time.time() - t0
        self.calls += 1
        self.total_seconds += dt
        usage = body.get("usage") or {}
        self.prompt_tokens += int(usage.get("prompt_tokens", 0))
        self.completion_tokens += int(usage.get("completion_tokens", 0))
        choice = body["choices"][0]
        text = choice["message"].get("content") or ""
        self.last_finish = choice.get("finish_reason")
        if self.log:
            self.log(f"llm: {dt:.1f}s, {usage.get('prompt_tokens', '?')}+{usage.get('completion_tokens', '?')} tok")
        return text


_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_PY_BLOCK = re.compile(r"```python\s*(.*?)```", re.DOTALL)


_INT_KEY = re.compile(r'([{,]\s*)(-?\d+)(\s*:)')


def _loads(s: str):
    """JSON as local models write it: strict=False lets raw newlines inside
    strings through (programs pasted unescaped); unquoted integer keys
    ({26: 5}) are quoted; failing that, a Python literal (single quotes,
    True/False/None) is accepted. Raises json.JSONDecodeError otherwise."""
    try:
        return json.loads(s, strict=False)
    except json.JSONDecodeError as e:
        err = e
    fixed = _INT_KEY.sub(lambda m: f'{m.group(1)}"{m.group(2)}"{m.group(3)}', s)
    if fixed != s:
        try:
            return json.loads(fixed, strict=False)
        except json.JSONDecodeError:
            pass
    try:
        import ast
        py = re.sub(r"true", "True", re.sub(r"false", "False", re.sub(r"null", "None", s)))
        obj = ast.literal_eval(py.strip())
        if isinstance(obj, dict):
            return json.loads(json.dumps(obj))       # normalise keys to strings, values to JSON types
    except Exception:  # noqa: BLE001
        pass
    raise err


def extract_tool_call(text: str) -> dict | None:
    """Find the tool call in a reply: last fenced JSON block, else last
    balanced top-level object containing a "tool" key. A fenced ```python
    block in the same reply is attached as args["program"] when the call
    has no usable program of its own."""
    found: dict | None = None
    blocks = _JSON_BLOCK.findall(text)
    for b in reversed(blocks):
        try:
            obj = _loads(b)
            if isinstance(obj, dict) and "tool" in obj:
                found = obj
                break
        except json.JSONDecodeError:
            continue
    if found is None:
        # fallback: scan for balanced braces from each '{' that precedes '"tool"'
        for start in [m.start() for m in re.finditer(r"\{", text)][::-1]:
            depth = 0
            in_str = False
            esc = False
            for i in range(start, len(text)):
                ch = text[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        chunk = text[start:i + 1]
                        if '"tool"' in chunk:
                            try:
                                obj = _loads(chunk)
                                if isinstance(obj, dict) and "tool" in obj:
                                    found = obj
                            except json.JSONDecodeError:
                                pass
                        break
            if found is not None:
                break
    if found is not None:
        py = _PY_BLOCK.findall(text)
        args = found.get("args")
        if py and isinstance(args, dict):
            prog = args.get("program")
            if not isinstance(prog, str) or "def " not in prog:
                args["program"] = py[-1].strip() + "\n"
    return found


__all__ = ["LLM", "LLMError", "extract_tool_call"]
