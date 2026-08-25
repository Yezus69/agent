"""Call llama.cpp for stateless vision requests and slot-bound conversations."""

from __future__ import annotations

import base64
import io
import json
import re
import time
from pathlib import Path
from urllib import error, request

import numpy as np
from PIL import Image

_CONTROL_TOKENS = re.compile(
    r"<\|[^>]{0,24}>|<[a-z_]{1,24}\|>|</?s>|<eos>|<end_of_turn>"
)


def _encode_image(image) -> dict:
    """Convert an image path or uint8 array to llama.cpp chat content."""

    if isinstance(image, (str, Path)):
        with Image.open(image) as source:
            pil = source.convert("RGB")
    elif isinstance(image, np.ndarray):
        pil = Image.fromarray(image)
    else:
        raise TypeError(f"unsupported image type {type(image)}")

    if min(pil.size) < 224:
        scale = 224 / min(pil.size)
        pil = pil.resize(
            (round(pil.width * scale), round(pil.height * scale)),
            Image.Resampling.LANCZOS,
        )
    encoded = io.BytesIO()
    pil.save(encoded, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(
        encoded.getvalue()
    ).decode()
    return {"type": "image_url", "image_url": {"url": uri}}


def _clean_reply(reply: str | None) -> str:
    """Keep the final text and remove model-template control tokens."""

    text = reply or ""
    if "<channel|>" in text:
        text = text.rsplit("<channel|>", 1)[-1]
    return _CONTROL_TOKENS.sub("", text).strip()


def _complete(base_url: str, payload: dict, timeout: float) -> dict:
    req = request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read())


class ChatSession:
    """A slot-bound conversation whose monotone prefix retains its KV cache."""

    def __init__(self, base_url: str, slot_id: int, preamble: str,
                 budget_tokens: int = 6500, timeout: float = 25.0):
        self.base_url = base_url.rstrip("/")
        self.slot_id = int(slot_id)
        self.preamble = preamble
        self.budget = int(budget_tokens)
        self.timeout = timeout
        self.messages: list[dict] = []
        self.approx_tokens = 0
        self.turns = 0
        self.resets = 0
        self.fails = 0
        self.ctx_fails = 0
        self.last_lessons = ""
        self.last_prompt_n = -1
        self.last_ms = 0.0

    def reset(self, lessons: str = "") -> None:
        """Start a fresh prefix while carrying forward distilled lessons."""

        self.resets += 1
        self.messages = []
        self.approx_tokens = 0
        self.last_lessons = lessons
        text = self.preamble
        if lessons:
            text += "\nLessons from earlier attempts: " + lessons
        self.messages.extend([
            {"role": "user", "content": [{"type": "text", "text": text}]},
            {"role": "assistant", "content": "Understood."},
        ])
        self.approx_tokens = len(text) // 3 + 8

    def over_budget(self) -> bool:
        return self.approx_tokens >= self.budget

    def send(self, image, text: str, max_tokens: int = 48) -> str:
        if not self.messages:
            self.reset(self.last_lessons)
        content = []
        if image is not None:
            content.append(_encode_image(image))
        content.append({"type": "text", "text": text})
        self.messages.append({"role": "user", "content": content})

        payload = {
            "messages": self.messages,
            "max_tokens": max_tokens,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "cache_prompt": True,
            "id_slot": self.slot_id,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        started = time.perf_counter()
        try:
            data = _complete(self.base_url, payload, self.timeout)
        except Exception as exc:
            self.messages.pop()
            self.fails += 1
            context_failure = (
                isinstance(exc, error.HTTPError) and exc.code == 400
            )
            self.ctx_fails += int(context_failure)
            if context_failure or self.fails >= 3:
                self.messages = []
                self.approx_tokens = 0
            raise

        self.fails = 0
        self.last_ms = (time.perf_counter() - started) * 1000.0
        self.last_prompt_n = int((data.get("timings") or {}).get(
            "prompt_n", -1
        ))
        reply = _clean_reply(data["choices"][0]["message"].get("content"))
        self.messages.append({"role": "assistant", "content": reply})
        self.turns += 1
        self.approx_tokens += 300 + len(text) // 3 + len(reply) // 3
        return reply


class LlamaVLM:
    """Stateless VLM generation through a llama.cpp llama-server."""

    def __init__(self, base_url: str = "http://127.0.0.1:8090",
                 thinking: bool = False, timeout: float = 300.0,
                 slot_id: int | None = None):
        self.base_url = base_url.rstrip("/")
        self.thinking = thinking
        self.timeout = timeout
        # Pinning a slot keeps stateless calls off the drive sessions'
        # KV caches when they share one llama-server.
        self.slot_id = slot_id

    def generate(self, images, prompt: str,
                 max_new_tokens: int = 512) -> str:
        """Generate one reply without retaining conversation state."""

        if self.thinking:
            max_new_tokens = max(max_new_tokens, 3000)
        content = [_encode_image(image) for image in images]
        content.append({"type": "text", "text": prompt})
        payload = {
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_new_tokens,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "chat_template_kwargs": {"enable_thinking": self.thinking},
        }
        if self.slot_id is not None:
            payload["id_slot"] = int(self.slot_id)
        data = _complete(self.base_url, payload, self.timeout)
        return _clean_reply(data["choices"][0]["message"].get("content"))


__all__ = ["ChatSession", "LlamaVLM"]
