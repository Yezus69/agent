import argparse
import base64
import io
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image
from couch.configs import load as load_cfg

DEFAULT_MODEL = "google/gemma-4-26b-a4b-it"
DEFAULT_PORT = 8792

PAIR_RUBRIC = (
    "Judge which screenshot (A or B) is FURTHER along real progression toward completing the game's objectives. "
    "Follow these rules in strict priority order:\n"
    "1. OBJECTIVE COUNTS: STRICTLY TRUST the provided HUD text (stars/objective count, coins, in_level). "
    "NEVER misread blurry digits or lives counters in pixels as higher objective counts! Higher HUD objective count ALWAYS wins; "
    "next, in_level=yes with higher coins/progress ALWAYS wins over in_level=no.\n"
    "2. HAZARDS / DAMAGE: If one image has hurt_or_water_meter=YES (swimming/water/moat/hurt/low health) and the other is safe on dry land or indoors, "
    "the SAFE image ALWAYS wins. Never mistake water/moat swimming (in_level=no) for an active course!\n"
    "3. ZONE DEPTH (strictly ordered highest to lowest): in_level=yes (active course/level gameplay) > "
    "main_hub_interior (inside main building/hall/side portal room or directly entering main doorway) > "
    "starting_exterior (on bridge/path approaching main entrance > open grass/trees/starting area).\n"
    "4. INSIDE SAME ZONE: deeper inner room/portal/hallway > outer lobby/doorway; inside an active level, higher elevation along paths/bridges/summit/boss > starting valley. "
    "Note: jumping in place or off props in starting_exterior is NOT advancing to a higher level or building roof.\n"
    "5. If both show equivalent progress, output tie.\n"
    'Output ONLY compact JSON with NO markdown: {"a":"5 words","b":"5 words","win":"A"|"B"|"tie"}'
)


def build_sys_prompt(game: str) -> str:
    brief = load_cfg(game)["brief"].strip()
    return f"You are a strict, objective progression judge for a 3D video game.\nGAME MANUAL:\n{brief}\n"


def build_explore_prompt(game: str) -> str:
    brief = load_cfg(game)["brief"].strip()
    return (
        "You are a decisive exploration advisor in a 3D video game.\n"
        f"GAME MANUAL:\n{brief}\n\n"
        "Given ONE full-resolution screenshot, pixel-read HUD metadata, and your last 3 moves, pick the next 1.2-second move "
        "to advance FURTHER toward completing the game's objectives:\n"
        "- IMPORTANT: Use btn=none while walking/running normally on ground, bridges, hallways, or walking through doors (jumping into doors or fences blocks entry or vaults into hazards!). "
        "ONLY use btn=A when you specifically need to: (1) confirm a menu/title/star-select/dialog (dialog=yes or zone=menu_screen), (2) jump into a painting/portal on a wall, (3) jump over an obstacle/gap/ledge, or (4) swim/rise in water.\n"
        "- In starting_exterior: walk smoothly (btn=none) centered along solid bridges/paths directly into the main building doorway; stay well away from fences, cliffs, and water/moats. "
        "If in water (hurt_or_water_meter=YES), strictly follow the GAME MANUAL's swimming/surfacing controls (e.g. pull stick DOWN/B to rise and jump out onto dry land, never dive deeper!).\n"
        "- In main_hub_interior: walk (btn=none) deeper through unlocked interior doors into side rooms; once facing a course painting/portal on a wall, run and JUMP (dir=F, btn=A) straight into it! "
        "NEVER walk back out the main entrance door you came through.\n"
        "- In active_level (in_level=yes): follow open paths, wooden bridges, ramps, and slopes UPWARD toward high terrain, summits, enemies/bosses, and collectibles. "
        "Avoid falling off cliffs; against a big boss/enemy, circle behind it (L/R/FL/FR, btn=none) and press B to grab/attack/throw, or jump with A.\n"
        "- STUCK RECOVERY: If HUD says motion=STUCK_AGAINST_WALL, your previous direction is blocked by a doorframe, wall, fence, or cliff! "
        "IMMEDIATELY change direction sharply (steer sideways L/R/FL/FR toward the open doorway/path, back up B, or rotate camera C_L/C_R) — NEVER repeat the blocked direction!\n"
        "- If facing a wall or stuck repeating the same direction, rotate camera (C_L or C_R) or steer sideways (L/R/FL/FR) around the obstacle.\n"
        'Output ONLY one compact JSON object with NO markdown: '
        '{"dir":"F"|"FL"|"FR"|"L"|"R"|"BL"|"BR"|"B"|"STOP","btn":"none"|"A"|"B"|"Z"|"C_L"|"C_R","why":"5 words"}'
    )


def parse_win(text: str) -> str:
    ms = re.findall(r'"win"\s*:\s*"([AB]|tie)"', text)
    if ms:
        return ms[-1]
    t = text.strip().upper()
    if '"A"' in t and '"B"' not in t:
        return "A"
    if '"B"' in t and '"A"' not in t:
        return "B"
    return "tie"


def parse_explore(text: str) -> dict:
    d_m = re.findall(r'"dir"\s*:\s*"(STOP|FL|FR|BL|BR|F|B|L|R)"', text)
    b_m = re.findall(r'"btn"\s*:\s*"(none|A|B|Z|C_L|C_R)"', text)
    return {
        "dir": d_m[-1] if d_m else "F",
        "btn": b_m[-1] if b_m else "none",
        "raw": text.strip()[:120],
    }


def serve(port: int, model_id: str, gpu_mem: float):
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    llm = LLM(
        model=model_id,
        enforce_eager=True,
        gpu_memory_utilization=gpu_mem,
        max_model_len=4096,
        limit_mm_per_prompt={"image": 2},
    )
    tok = llm.get_tokenizer()
    sp_pair = SamplingParams(temperature=0.0, max_tokens=110)
    sp_exp = SamplingParams(temperature=0.15, max_tokens=72)
    sys_cache, exp_cache = {}, {}
    lock = threading.Lock()
    print(f"[s2_judge] Loaded {model_id} in {time.perf_counter() - t0:.1f}s on port {port}", flush=True)

    def _tmpl(msgs):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def make_pair_prompt(game: str, meta_a: str, meta_b: str) -> str:
        if game not in sys_cache:
            sys_cache[game] = build_sys_prompt(game)
        return _tmpl([
            {"role": "system", "content": sys_cache[game]},
            {"role": "user", "content": [
                {"type": "text", "text": f"Image A (HUD: {meta_a}):"},
                {"type": "image"},
                {"type": "text", "text": f"Image B (HUD: {meta_b}):"},
                {"type": "image"},
                {"type": "text", "text": PAIR_RUBRIC},
            ]},
        ])

    def make_exp_prompt(game: str, meta: str, hist: str) -> str:
        if game not in exp_cache:
            exp_cache[game] = build_explore_prompt(game)
        return _tmpl([
            {"role": "system", "content": exp_cache[game]},
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": f"HUD: {meta}\nLast moves: {hist}\nNext 1.2s move? JSON only."},
            ]},
        ])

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
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                game = body.get("game", "sm64")

                if self.path == "/judge_pairs":
                    pairs = body["pairs"]
                    reqs = []
                    for p in pairs:
                        im_a = Image.open(io.BytesIO(base64.b64decode(p["a_b64"]))).convert("RGB")
                        im_b = Image.open(io.BytesIO(base64.b64decode(p["b_b64"]))).convert("RGB")
                        ma, mb = p.get("meta_a", ""), p.get("meta_b", "")
                        reqs.append({"prompt": make_pair_prompt(game, ma, mb), "multi_modal_data": {"image": [im_a, im_b]}})
                        reqs.append({"prompt": make_pair_prompt(game, mb, ma), "multi_modal_data": {"image": [im_b, im_a]}})
                    t1 = time.perf_counter()
                    with lock:
                        outs = llm.generate(reqs, sp_pair, use_tqdm=False)
                    dt = time.perf_counter() - t1
                    results, consistent = [], 0
                    for i in range(len(pairs)):
                        txt_ab, txt_ba = outs[2 * i].outputs[0].text.strip(), outs[2 * i + 1].outputs[0].text.strip()
                        w_ab, w_ba = parse_win(txt_ab), parse_win(txt_ba)
                        verdict = 1 if (w_ab == "A" and w_ba == "B") else (-1 if (w_ab == "B" and w_ba == "A") else 0)
                        consistent += int(verdict != 0)
                        results.append({"verdict": verdict, "ab": w_ab, "ba": w_ba, "why": txt_ab[:140]})
                    self._send(200, {"results": results, "n_pairs": len(pairs), "n_consistent": consistent, "dt_s": round(dt, 3)})

                elif self.path == "/guide_explore":
                    items = body["items"]
                    reqs = []
                    for it in items:
                        im = Image.open(io.BytesIO(base64.b64decode(it["img_b64"]))).convert("RGB")
                        reqs.append({"prompt": make_exp_prompt(game, it.get("meta", ""), it.get("hist", "none")), "multi_modal_data": {"image": im}})
                    t1 = time.perf_counter()
                    with lock:
                        outs = llm.generate(reqs, sp_exp, use_tqdm=False)
                    dt = time.perf_counter() - t1
                    moves = [parse_explore(o.outputs[0].text) for o in outs]
                    self._send(200, {"moves": moves, "dt_s": round(dt, 3)})

                else:
                    self._send(404, {"error": "not found"})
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
