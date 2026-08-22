"""Minimal offline VLM service for the PORTAL-style adapter stack.

The VLM is never in the control loop. It answers batched judgment queries
(text planning, frame VQA, pairwise progress preferences) whose outputs are
compiled into RL/planner signals elsewhere. Responses are disk-cached so
repeated probes are free.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import torch

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
GEMMA_ID = "google/gemma-4-12b-it"
CACHE_DIR = Path(__file__).resolve().parents[2] / "runs" / "vlm_cache"


def _add_api_model(payload: dict) -> dict:
    """Add the model required by multi-model OpenAI-compatible servers."""
    import os

    model = os.environ.get("SM64RL_VLM_MODEL", "").strip()
    if model:
        payload["model"] = model
        template = payload.get("chat_template_kwargs") or {}
        if "enable_thinking" in template:
            payload["enable_thinking"] = bool(template["enable_thinking"])
    return payload


def _cache_read(key: Path) -> str | None:
    """Self-healing cache read: a corrupted entry is a miss."""
    try:
        return json.loads(key.read_text(encoding="utf-8"))["text"]
    except (OSError, ValueError, KeyError):
        return None


def _cache_write(key: Path, prompt: str, text: str) -> None:
    """Atomic, best-effort write; never fatal.

    Windows denies os.replace while another process holds the
    destination open for reading, so retry briefly and give up quietly
    (the reply is still returned to the caller).
    """
    import os
    import time
    import uuid

    tmp = key.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps({"prompt": prompt, "text": text}),
                   encoding="utf-8")
    for _ in range(4):
        try:
            os.replace(tmp, key)
            return
        except PermissionError:
            time.sleep(0.05)
    try:
        tmp.unlink()
    except OSError:
        pass


def pick_device(prefer_free: bool = True) -> int:
    """Select a 4090 by name, never the 2080 Ti (monitor GPU).

    PORTAL_VLM_DEVICE=<torch ordinal> overrides (still must be a 4090).
    """
    import os

    override = os.environ.get("PORTAL_VLM_DEVICE")
    if override is not None:
        i = int(override)
        if "4090" not in torch.cuda.get_device_name(i):
            raise RuntimeError(f"cuda:{i} is not a 4090")
        return i
    candidates = []
    for i in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(i)
        if "4090" in name:
            free, _ = torch.cuda.mem_get_info(i)
            candidates.append((free, i))
    if not candidates:
        raise RuntimeError("no 4090 visible")
    candidates.sort(reverse=True)
    return candidates[0][1]


class VLM:
    def __init__(self, device: int | None = None, max_new_tokens: int = 512,
                 model_id: str = MODEL_ID, quant4: bool = False,
                 thinking: bool = False):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = pick_device() if device is None else device
        self.max_new_tokens = max_new_tokens
        self.model_id = model_id
        self.thinking = thinking
        self.processor = AutoProcessor.from_pretrained(model_id)
        kwargs = {"dtype": torch.bfloat16}
        if quant4:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
            )
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            attn_implementation="sdpa",
            device_map={"": self.device},
            **kwargs,
        )
        if quant4:
            # bnb pins norms in fp32 while the forward casts pixel_values
            # to the model dtype (bf16); unify the stragglers on bf16.
            for module in self.model.modules():
                if module.__class__.__name__.endswith(
                    ("LayerNorm", "RMSNorm")
                ):
                    module.to(torch.bfloat16)
        self.model.eval()
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- caching ----------

    @staticmethod
    def _image_bytes(image) -> bytes:
        import numpy as np

        if isinstance(image, (str, Path)):
            return Path(image).read_bytes()
        if isinstance(image, np.ndarray):
            return image.tobytes()
        raise TypeError(f"unsupported image type {type(image)}")

    def _cache_key(self, images, prompt: str, max_new_tokens: int,
                   salt: str = "") -> Path:
        h = hashlib.sha256()
        h.update(self.model_id.encode())
        h.update(b"think" if self.thinking else b"nothink")
        h.update(prompt.encode())
        h.update(str(max_new_tokens).encode())
        h.update(salt.encode())      # distinct salt per repeated vote:
        # identical requests were cache hits, so majority-of-3 was ONE
        # sample repeated (Sol defect 9)
        for im in images:
            h.update(self._image_bytes(im))
        return CACHE_DIR / (h.hexdigest()[:32] + ".json")

    # ---------- core generation ----------

    def _generate(self, images, prompt: str,
                  max_new_tokens: int | None = None,
                  salt: str = "") -> str:
        from PIL import Image
        import numpy as np

        max_new_tokens = max_new_tokens or self.max_new_tokens
        key = self._cache_key(images, prompt, max_new_tokens, salt)
        cached = _cache_read(key)
        if cached is not None:
            return cached

        content = []
        pil_images = []
        for im in images:
            if isinstance(im, (str, Path)):
                pil = Image.open(im).convert("RGB")
            elif isinstance(im, np.ndarray):
                pil = Image.fromarray(im)
            else:
                raise TypeError(f"unsupported image type {type(im)}")
            # Small native frames upscale for the ViT's patch grid.
            if min(pil.size) < 224:
                scale = 224 / min(pil.size)
                pil = pil.resize(
                    (round(pil.width * scale), round(pil.height * scale)),
                    Image.LANCZOS,
                )
            pil_images.append(pil)
            content.append({"type": "image"})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=self.thinking,
        )
        if self.thinking:
            # thought channel consumes generation budget before the answer
            max_new_tokens = max(max_new_tokens, 768)
        inputs = self.processor(
            text=[text],
            images=pil_images if pil_images else None,
            return_tensors="pt",
        ).to(self.device)
        # Under bnb-4bit the patch_dense weight is uint8, so the modeling
        # code's own "cast pixels to the layer dtype" guard never fires;
        # align pixel dtype with the (bf16) norms ourselves.
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(
                self.model.dtype
            )
        with torch.inference_mode():
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
        raw = self.processor.batch_decode(
            out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=False
        )[0]
        # with thinking enabled the reply is '<|channel>thought ... <channel|>'
        # followed by the answer; keep only the answer channel.
        reply = raw.split("<channel|>")[-1]
        reply = re.sub(
            r"<\|[^>]{0,24}>|<[a-z_]{1,24}\|>|</?s>|<eos>|<end_of_turn>",
            "", reply,
        ).strip()
        _cache_write(key, prompt, reply)
        return reply

    # ---------- public judgment API ----------

    def chat(self, prompt: str, max_new_tokens: int = 1024) -> str:
        return self._generate([], prompt, max_new_tokens)

    def vqa(self, image, question: str, max_new_tokens: int = 96,
            salt: str = "") -> str:
        return self._generate([image], question, max_new_tokens,
                              salt=salt)

    def multichoice(self, image, question: str, choices: list[str]) -> tuple[str, str]:
        letters = [chr(ord("A") + i) for i in range(len(choices))]
        menu = "\n".join(f"{letter}) {c}" for letter, c in zip(letters, choices))
        prompt = (
            f"{question}\n{menu}\n"
            "Answer with the single letter of the best choice, then a short reason."
        )
        reply = self._generate([image], prompt, 64)
        m = re.search(r"\b([A-" + letters[-1] + r"])\b", reply)
        return (m.group(1) if m else "?"), reply

    def pairwise(self, image_a, image_b, question: str) -> tuple[str, str]:
        prompt = (
            "You are shown two screenshots, FIRST and SECOND, in that order.\n"
            f"{question}\n"
            "Answer with exactly FIRST or SECOND, then a short reason."
        )
        reply = self._generate([image_a, image_b], prompt, 64)
        up = reply.upper()
        first = up.find("FIRST")
        second = up.find("SECOND")
        if first >= 0 and (second < 0 or first < second):
            return "FIRST", reply
        if second >= 0:
            return "SECOND", reply
        return "?", reply

    def score(self, image, statement: str) -> tuple[float, str]:
        """0-10 agreement score for a statement about the frame."""
        prompt = (
            f"Statement about this game screenshot: \"{statement}\"\n"
            "Rate how true the statement is from 0 (definitely false) to 10 "
            "(definitely true). Answer with the number first, then a short reason."
        )
        reply = self._generate([image], prompt, 64)
        m = re.search(r"\b(10|\d)\b", reply)
        return (float(m.group(1)) if m else -1.0), reply


class ChatSession:
    """A persistent multi-turn conversation with a llama-server slot.

    THE MODEL HAS MEMORY; USE IT. Statless per-frame calls forced the
    driver to relive every second with amnesia (measured 21:47: ten
    identical pushes at one door). A session pins one env to one server
    slot, grows monotonically (pure prefix extension, so the slot's KV
    cache re-serves every prior turn for free), and resets at a token
    budget carrying forward a lessons line. The caller owns WHAT goes
    into the transcript; this class owns the transport.
    """

    def __init__(self, base_url: str, slot_id: int, preamble: str,
                 budget_tokens: int = 6500, timeout: float = 25.0):
        # timeout 25s, not 300: a lost turn costs 1.5s of steering; a
        # hung request used to stall every env's driver for 5 minutes.
        # budget 6500: THE BUDGET MUST FIT THE SLOT. The old 12000
        # default sat above llama-server's per-slot context, so every
        # session grew until the server 400'd it (152 wasted calls +
        # a hard transcript drop per ~2 min per env, measured
        # smoke-audit1) -- the client must reset, with lessons, BEFORE
        # the slot ceiling. Size the server >= ~8k/slot (-c 8192 x
        # slots); the budget stays under it with headroom.
        self.base_url = base_url.rstrip("/")
        self.slot_id = int(slot_id)
        self.preamble = preamble
        self.budget = int(budget_tokens)
        self.timeout = timeout
        self.messages: list = []
        self.approx_tokens = 0
        self.turns = 0
        self.resets = 0
        self.fails = 0              # consecutive transport failures
        self.ctx_fails = 0          # 400s: the slot rejected the size
        self.last_lessons = ""      # carried through EVERY reset path:
        # the failure-path drop used to erase the digest silently
        self.last_prompt_n = -1     # tokens actually prefilled last call
        self.last_ms = 0.0

    def _encode_image(self, im) -> dict:
        import base64
        import io

        import numpy as np
        from PIL import Image as _Image

        if isinstance(im, (str, Path)):
            pil = _Image.open(im).convert("RGB")
        elif isinstance(im, np.ndarray):
            pil = _Image.fromarray(im)
        else:
            raise TypeError(f"unsupported image type {type(im)}")
        if min(pil.size) < 224:
            scale = 224 / min(pil.size)
            pil = pil.resize((round(pil.width * scale),
                              round(pil.height * scale)), _Image.LANCZOS)
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        uri = ("data:image/png;base64,"
               + base64.b64encode(buf.getvalue()).decode())
        return {"type": "image_url", "image_url": {"url": uri}}

    def reset(self, lessons: str = "") -> None:
        self.resets += 1
        self.messages = []
        self.approx_tokens = 0
        self.last_lessons = lessons
        text = self.preamble
        if lessons:
            text += "\nLessons from earlier attempts: " + lessons
        self.messages.append(
            {"role": "user", "content": [{"type": "text", "text": text}]})
        self.messages.append(
            {"role": "assistant", "content": "Understood."})
        self.approx_tokens += len(text) // 3 + 8

    def over_budget(self) -> bool:
        return self.approx_tokens >= self.budget

    def send(self, image, text: str, max_tokens: int = 48) -> str:
        import json as _json
        import time as _time
        import urllib.request

        if not self.messages:
            self.reset(self.last_lessons)
        content = []
        if image is not None:
            content.append(self._encode_image(image))
        content.append({"type": "text", "text": text})
        self.messages.append({"role": "user", "content": content})
        payload = _add_api_model({
            "messages": self.messages,
            "max_tokens": max_tokens,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "cache_prompt": True,
            "id_slot": self.slot_id,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=_json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        started = _time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = _json.loads(resp.read())
        except urllib.error.HTTPError as err:
            # ROLL BACK the un-answered user turn: leaving it made the
            # transcript non-alternating, poisoning every later call on
            # this slot (audited 2026-08-16).
            self.messages.pop()
            self.fails += 1
            if err.code == 400 or self.fails >= 3:
                # a 400 is the slot rejecting the transcript's SIZE --
                # retrying the same transcript wastes two more calls
                # (measured: 152 wasted calls, smoke-audit1). Drop NOW;
                # the next send re-seeds preamble + carried lessons.
                self.ctx_fails += int(err.code == 400)
                self.messages = []
                self.approx_tokens = 0
            raise
        except Exception:
            # transport failure (timeout etc): three in a row means the
            # transcript itself may be the problem - drop it
            self.messages.pop()
            self.fails += 1
            if self.fails >= 3:
                self.messages = []
                self.approx_tokens = 0
            raise
        self.fails = 0
        self.last_ms = (_time.perf_counter() - started) * 1000.0
        timings = data.get("timings") or {}
        self.last_prompt_n = int(timings.get("prompt_n", -1))
        reply = ((data["choices"][0]["message"].get("content")) or "")
        reply = re.sub(
            r"<\|[^>]{0,24}>|<[a-z_]{1,24}\|>|</?s>|<eos>|<end_of_turn>",
            "", reply,
        ).strip()
        # history carries the FINAL response only (model-card rule)
        self.messages.append({"role": "assistant", "content": reply})
        self.turns += 1
        self.approx_tokens += 300 + len(text) // 3 + len(reply) // 3
        return reply


class LlamaVLM(VLM):
    """Same judgment API, served by a llama.cpp llama-server endpoint.

    Used for models the transformers loader cannot handle on this box
    (gemma-4-26b-a4b MoE). Thinking is requested via chat_template_kwargs
    and stripped from the reply if the server inlines it.
    """

    def __init__(self, base_url: str = "http://127.0.0.1:8090",
                 model_tag: str = "gemma-4-26b-a4b-gguf",
                 thinking: bool = False, timeout: float = 300.0):
        import os

        self.base_url = base_url.rstrip("/")
        self.model_id = os.environ.get("SM64RL_VLM_MODEL", "").strip() \
            or model_tag
        self.thinking = thinking
        self.timeout = timeout
        self.max_new_tokens = 512
        self.device = -1
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def _generate(self, images, prompt: str,
                  max_new_tokens: int | None = None,
                  salt: str = "", slot_id: int | None = None,
                  no_cache: bool = False) -> str:
        import base64
        import io
        import json as _json
        import urllib.request

        import numpy as np
        from PIL import Image

        max_new_tokens = max_new_tokens or self.max_new_tokens
        if self.thinking:
            # gemma-4 thought channels run long on ambiguous frames;
            # finish_reason=length inside the thought yields empty content.
            max_new_tokens = max(max_new_tokens, 3000)
        key = None
        if not no_cache:
            # nonce-salted live calls can never hit: skip the disk cache
            # entirely (182k orphan files measured before this flag)
            key = self._cache_key(images, prompt, max_new_tokens, salt)
            cached = _cache_read(key)
            if cached is not None:
                return cached

        content = []
        for im in images:
            if isinstance(im, (str, Path)):
                pil = Image.open(im).convert("RGB")
            elif isinstance(im, np.ndarray):
                pil = Image.fromarray(im)
            else:
                raise TypeError(f"unsupported image type {type(im)}")
            if min(pil.size) < 224:
                scale = 224 / min(pil.size)
                pil = pil.resize(
                    (round(pil.width * scale), round(pil.height * scale)),
                    Image.LANCZOS,
                )
            buf = io.BytesIO()
            pil.save(buf, format="PNG")
            uri = ("data:image/png;base64,"
                   + base64.b64encode(buf.getvalue()).decode())
            content.append({"type": "image_url", "image_url": {"url": uri}})
        content.append({"type": "text", "text": prompt})

        # gemma-4 degenerates under greedy decoding; use its recommended
        # sampling (temp 1.0, top-p 0.95, top-k 64).
        payload = _add_api_model({
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_new_tokens,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "chat_template_kwargs": {"enable_thinking": self.thinking},
        })
        if slot_id is not None:
            # statless side-calls pin to a dedicated slot so they never
            # evict a pinned conversation's KV cache
            payload["id_slot"] = int(slot_id)
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=_json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = _json.loads(resp.read())
        message = data["choices"][0]["message"]
        reply = (message.get("content") or "")
        if "<channel|>" in reply:
            reply = reply.split("<channel|>")[-1]
        reply = re.sub(
            r"<\|[^>]{0,24}>|<[a-z_]{1,24}\|>|</?s>|<eos>|<end_of_turn>",
            "", reply,
        ).strip()
        if key is not None:
            _cache_write(key, prompt, reply)
        return reply
