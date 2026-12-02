import json
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from couch.agent.s2 import S2, parse
from couch.configs import load as load_cfg


def build_node_sheet(node_ids, rgbs, stats, out_path):
    # Render a clean 4x4 numbered contact sheet of agent-discovered graph nodes
    k = len(node_ids)
    cols = min(4, max(1, k))
    rows = (k + cols - 1) // cols
    W, H, top = 160, 120, 18
    img = Image.new("RGB", (cols * W, rows * (H + top)), (16, 16, 16))
    dr = ImageDraw.Draw(img)
    for idx, (nid, rgb) in enumerate(zip(node_ids, rgbs)):
        r, c = divmod(idx, cols)
        x0, y0 = c * W, r * (H + top)
        tile = Image.fromarray(rgb).resize((W, H), Image.Resampling.BILINEAR)
        img.paste(tile, (x0, y0 + top))
        st = stats[idx]
        dr.text((x0 + 3, y0 + 2), f"#{nid} d={st['depth']} v={st['visits']} n={st['disc']}", fill=(240, 240, 120))
    img.save(out_path, quality=90)
    return out_path


class FrontierTeacher:
    """Sparse, strictly decaying LLM frontier ranker over EpisodicWaypointGraph nodes (H6/H7-strict).

    - Reads ONLY the game's manual brief from couch/configs/{game}.yaml.
    - NEVER outputs buttons, actions, or coordinates; ONLY ranks which agent-reached graph nodes
      advance toward the manual's objective and flags stuck/dead-end traps.
    - Runs asynchronously so real-time / online RL never stalls.
    - Strictly decays call cadence and stops permanently at max_calls (0 LLM at test time).
    """

    def __init__(self, game, out_dir, max_calls=5, schedule_min=(1.5, 4.0, 7.5, 11.5, 15.5), model="gpt-6.2-astra", effort="low", jitter_min=0.0):
        self.game = game
        self.out = Path(out_dir) / "teacher"
        self.out.mkdir(parents=True, exist_ok=True)
        self.max_calls = int(max_calls)
        self.schedule = [float(t) + float(jitter_min) for t in list(schedule_min)[:self.max_calls]]
        self.calls_made = 0
        self.total_tokens = 0
        self.pending: tuple[Future, list[int], int] | None = None
        cfg = load_cfg(game)
        self.brief = cfg["brief"].strip()
        self.context = cfg.get("teach", {}).get("context", "").strip()
        self.s2 = S2(model=model, effort=effort, timeout=90.0) if self.max_calls > 0 else None

    def should_call(self, elapsed_min, graph_n):
        if self.s2 is None or self.pending is not None:
            return False
        if self.calls_made >= len(self.schedule):
            return False
        return (elapsed_min >= self.schedule[self.calls_made]) and (graph_n >= 8)

    def submit(self, graph, elapsed_min, bh):
        cands = graph.teacher_candidates(k=16)
        if len(cands) < 4:
            return False
        call_id = self.calls_made + 1
        rgbs = [graph.rgb[i] for i in cands]
        stats = [
            {"id": int(i), "depth": int(graph.scene_depth[i]), "visits": int(graph.visits[i]),
             "disc": int(graph.discoveries[i]), "dead_end": round(float(graph.dead_end[i]), 2)}
            for i in cands
        ]
        sheet_path = build_node_sheet(cands, rgbs, stats, self.out / f"call_{call_id:02d}.jpg")
        prompt = (
            f"GAME BRIEF:\n{self.brief[:2400]}\n\n"
            f"CONTEXT: {self.context}\n\n"
            f"The attached image shows {len(cands)} numbered locations (#ID) that the agent itself reached during play. "
            f"Header shows #ID, d=scene transitions since start, v=visits, n=new places found nearby.\n"
            f"Node stats: {json.dumps(stats)}\n\n"
            f"TASK: Based strictly on the game's manual objective, identify:\n"
            f"1. `top`: list of 1 to 3 integer IDs (ordered best first) that represent the FARTHEST real progress "
            f"toward achieving the main objective (e.g., entering new areas/doors/paintings/courses/higher terrain/combat zones, "
            f"never staying at spawn or circling in place).\n"
            f"2. `traps`: list of integer IDs that are clearly dead ends, drowning/water traps, stuck menus/dialogs, or facing walls.\n"
            f"3. `reason`: one short sentence explaining your top pick.\n"
            f"Do NOT give controller instructions. Answer ONLY with valid JSON: "
            f'{{"top": [int, ...], "traps": [int, ...], "reason": "..."}}'
        )
        fut = self.s2.ask(prompt, frames=[sheet_path], scale=1)
        self.pending = (fut, cands, call_id, round(elapsed_min, 2), round(bh, 3), time.time())
        self.calls_made += 1
        return True

    def poll(self, graph):
        if self.pending is None:
            return None
        fut, cands, call_id, t_min, bh, t0 = self.pending
        if not fut.done():
            return None
        self.pending = None
        valid = set(cands)
        try:
            raw = fut.result()
            parsed = raw if isinstance(raw, dict) else (parse(raw) if isinstance(raw, str) else None)
        except Exception as e:
            raw, parsed = f"ERROR: {e}", None
        top, traps, reason = [], [], ""
        if isinstance(parsed, dict):
            top = [int(x) for x in (parsed.get("top") or []) if isinstance(x, (int, float)) and int(x) in valid][:3]
            traps = [int(x) for x in (parsed.get("traps") or []) if isinstance(x, (int, float)) and int(x) in valid and int(x) not in top]
            reason = str(parsed.get("reason") or "")
            if top or traps:
                graph.apply_teacher_ranks(top, traps, all_shown=cands)
        else:
            graph.apply_teacher_ranks([], [], all_shown=cands)
        self.total_tokens = int(self.s2.tokens) if self.s2 else 0
        rec = {
            "call": call_id, "min": t_min, "bh": bh, "sec": round(time.time() - t0, 2),
            "cands": cands, "top": top, "traps": traps, "reason": reason,
            "tokens": self.total_tokens, "calls_per_bh": round(self.calls_made / max(bh, 0.05), 3),
        }
        with open(self.out / "calls.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        return rec

    def close(self):
        if self.s2 is not None:
            try:
                self.s2.close()
            except Exception:
                pass
            self.s2 = None
