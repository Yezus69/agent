import argparse
import base64
import io
import json
import math
import os
import re
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

from couch.configs import load as load_cfg

DEFAULT_MODEL = "Qwen/Qwen3.8-27B-FP8"
DEFAULT_PORT = 8789
VLLM_PY = str(Path.home() / "venvs" / "vllm" / "bin" / "python")
OPPOSITE_BUTTONS = (("C_LEFT", "C_RIGHT"), ("C_UP", "C_DOWN"), ("D_LEFT", "D_RIGHT"), ("D_UP", "D_DOWN"))


def build_system_prompt(game: str) -> str:
    cfg = load_cfg(game)
    btns = list(cfg["action_buttons"])
    brief = cfg["brief"].strip()
    return (
        "You are a skilled player guiding an agent frame-by-frame in a 3D video game.\n"
        f"GAME MANUAL:\n{brief}\n\n"
        f"ALLOWED BUTTONS: {btns}\n\n"
        "For the current frame, choose the IMMEDIATE visual steering target (x, y), forward drive f, and buttons b.\n"
        "Rules (follow the game manual strictly):\n"
        "- s: 2 to 5 words describing ONLY what is clearly visible right now (e.g. 'open path ahead', 'wall blocking view', 'opponent on left', 'submerged in hazard', 'dialog prompt', 'empty weapon'). Never invent an opponent or object that is not clearly visible.\n"
        "- x in [0.0, 1.0]: horizontal pixel position of your immediate visual target (0.0=left edge, 0.5=center, 1.0=right edge). "
        "Steer or aim toward objective progress (open paths, entrances, items, or clearly visible opponents per the manual) and AWAY from walls, fences, dead ends, or hazards. "
        "If facing a wall, barrier, or dead end, point near 0.05 or 0.95 toward the clearer side rather than 0.50.\n"
        "- y in [0.0, 1.0]: vertical pixel position of that target (0.0=top, 1.0=bottom).\n"
        "- f in [-1.0, 1.0]: forward/back drive (+1.0=move forward toward target, 0.0=turn in place or hold distance, -1.0=back away).\n"
        f"- b: list from {btns} to press RIGHT NOW.\n"
        "  * Attack/fire button: press ONLY when a hostile opponent is clearly visible in this frame (if NO opponent is clearly visible, do NOT press attack). When engaging a visible opponent and directional strafe/dodge buttons are allowed, optionally include ONE strafe/dodge button (never opposing directions together).\n"
        "  * Recovery/confirm button: include the manual's recovery or confirm button when in a hazard, dialog/menu prompt, or obstacle.\n"
        "  * Weapon/tool-switch button: press ONLY if the player is clearly unarmed or holding an empty/ineffective weapon per the manual HUD and a better weapon is available; NEVER press switch while already holding an active loaded weapon.\n"
        "  * During normal unobstructed movement with no visible opponent, hazard, or prompt, output b=[].\n"
        'Respond ONLY with compact JSON: {"s":"...","x":0.50,"y":0.50,"f":1.0,"b":[]}'
    )


def parse_vlm_json(text: str, allowed_buttons: list[str] | tuple[str, ...]) -> dict:
    allowed = set(allowed_buttons)
    obj = None
    for m in re.finditer(r"\{[^{}]*\}", text, flags=re.S):
        try:
            cand = json.loads(m.group(0))
        except Exception:
            continue
        if isinstance(cand, dict) and ("x" in cand or "f" in cand or "b" in cand):
            obj = cand
            break
    if obj is None:
        return {"x": 0.5, "y": 0.5, "f": 1.0, "b": [], "s": "", "ok": False}
    try:
        rx = float(obj.get("x", 0.5))
        ry = float(obj.get("y", 0.5))
        rf = float(obj.get("f", 1.0))
    except Exception:
        return {"x": 0.5, "y": 0.5, "f": 1.0, "b": [], "s": "", "ok": False}
    if not (math.isfinite(rx) and math.isfinite(ry) and math.isfinite(rf)):
        return {"x": 0.5, "y": 0.5, "f": 1.0, "b": [], "s": "", "ok": False}
    x = float(np.clip(rx, 0.0, 1.0))
    y = float(np.clip(ry, 0.0, 1.0))
    f = float(np.clip(rf, -1.0, 1.0))

    raw_b = obj.get("b", [])
    if isinstance(raw_b, str):
        raw_b = [raw_b]
    if not isinstance(raw_b, list):
        raw_b = []
    b = [str(k) for k in raw_b if isinstance(k, str) and k in allowed]
    for ka, kb in OPPOSITE_BUTTONS:
        if ka in b and kb in b:
            b = [k for k in b if k != kb]
    s = str(obj.get("s", ""))[:60]
    return {"x": x, "y": y, "f": f, "b": sorted(set(b)), "s": s, "ok": True}


def encode_rgb_b64(rgb: np.ndarray, quality: int = 88) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class VlmCoachClient:
    def __init__(
        self,
        url: str = f"http://127.0.0.1:{DEFAULT_PORT}",
        gpu: int = 2,
        model: str = DEFAULT_MODEL,
        auto_start: bool = True,
        log_path: str | Path | None = None,
    ):
        self.url = url.rstrip("/")
        self.gpu = int(gpu)
        self.model = model
        self.log_path = Path(log_path) if log_path is not None else None
        self._log_fp = None
        self.proc = None
        if not self.healthy():
            if not auto_start:
                raise RuntimeError(f"VLM server not reachable at {self.url}")
            self._start_server()

    def healthy(self, timeout: float = 2.0) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/health", timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    def _start_server(self):
        port = int(self.url.rsplit(":", 1)[-1])
        env = os.environ.copy()
        env.update(
            {
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "CUDA_VISIBLE_DEVICES": str(self.gpu),
                "VLLM_USE_DEEP_GEMM": "0",
                "VLLM_USE_FLASHINFER_SAMPLER": "0",
                "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
                "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
            }
        )
        cmd = [VLLM_PY, "-m", "couch.brain.vlm_coach", "--port", str(port), "--model", self.model]
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fp = open(self.log_path, "w", encoding="utf-8")
            out_target = self._log_fp
        else:
            out_target = subprocess.DEVNULL
        self.proc = subprocess.Popen(cmd, env=env, stdout=out_target, stderr=subprocess.STDOUT)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 180.0:
            if self.proc.poll() is not None:
                rc = self.proc.returncode
                self.close()
                tail = ""
                if self.log_path is not None and self.log_path.is_file():
                    tail = self.log_path.read_text(errors="replace")[-1500:]
                raise RuntimeError(f"VLM server exited early ({rc}):\n{tail}")
            if self.healthy(timeout=1.0):
                return
            time.sleep(1.0)
        self.close()
        raise TimeoutError(f"VLM server did not become healthy at {self.url} in 180s")

    def label_batch(self, game: str, rgbs: list[np.ndarray] | np.ndarray, scale: int = 2, timeout: float = 180.0) -> tuple[list[dict], float]:
        payload = json.dumps(
            {
                "game": game,
                "scale": int(scale),
                "frames_b64": [encode_rgb_b64(im) for im in rgbs],
            }
        ).encode("utf-8")
        req = urllib.request.Request(f"{self.url}/label", data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            res = json.loads(r.read().decode("utf-8"))
        return res["labels"], float(res["dt_s"])

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self.proc = None
        if self._log_fp is not None:
            try:
                self._log_fp.close()
            except Exception:
                pass
            self._log_fp = None


def serve(port: int, model_id: str, gpu_mem: float = 0.85):
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    llm = LLM(
        model=model_id,
        enforce_eager=True,
        gpu_memory_utilization=gpu_mem,
        max_model_len=4096,
        limit_mm_per_prompt={"image": 1},
    )
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=72)
    prompts_cache: dict[str, tuple[str, list[str]]] = {}
    lock = threading.Lock()
    print(f"[vlm_coach] Loaded {model_id} in {time.perf_counter() - t0:.1f}s on port {port}", flush=True)

    def get_prompt(game: str):
        if game not in prompts_cache:
            cfg = load_cfg(game)
            sys_p = build_system_prompt(game)
            msgs = [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "JSON only."}]},
            ]
            try:
                tmpl = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                tmpl = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            prompts_cache[game] = (tmpl, list(cfg["action_buttons"]))
        return prompts_cache[game]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, obj: dict):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"ok": True, "model": model_id})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/label":
                self._send(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                game = body["game"]
                scale = int(body.get("scale", 2))
                frames_b64 = body["frames_b64"]
                tmpl, allowed = get_prompt(game)
                reqs = []
                for b64 in frames_b64:
                    im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
                    if scale > 1:
                        im = im.resize((im.width * scale, im.height * scale), Image.Resampling.BILINEAR)
                    reqs.append({"prompt": tmpl, "multi_modal_data": {"image": im}})
                t1 = time.perf_counter()
                with lock:
                    outs = llm.generate(reqs, sp, use_tqdm=False)
                dt = time.perf_counter() - t1
                labels = [parse_vlm_json(o.outputs[0].text, allowed) for o in outs]
                self._send(200, {"labels": labels, "dt_s": round(dt, 3)})
            except Exception as exc:
                self._send(400, {"error": str(exc)})

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--gpu-mem", type=float, default=0.85)
    a = p.parse_args()
    serve(a.port, a.model, a.gpu_mem)


if __name__ == "__main__":
    main()
