"""The reasoner, kept to what it is measured to do well.

Roles (each backed by a probe result): propose an objective from its own
game priors (coarse structure is real), then GROUND it by scoring the
agent's own recorded frames (binding precision is the measured strength).
It never picks actions (measured at chance), never ranks progress from
single frames (measured at chance), and never blocks the control loop.

Grounding is verified, not just retrieved: argmax alone would happily
bind a confabulated objective to a wrong frame, so admission requires an
absolute score, a margin over the field, and an inverse yes/no check.
"""

from __future__ import annotations

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "scripts" / "core") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts" / "core"))

from vlm import LlamaVLM  # noqa: E402

PORT = 8090
BASE = f"http://127.0.0.1:{PORT}"
_GGUF_ROOT = (Path.home() / ".cache" / "huggingface" / "hub"
              / "models--ggml-org--gemma-4-26b-a4b-it-GGUF" / "snapshots")
_SERVER = Path("C:/Users/Asav/tools/llamacpp/llama-server.exe")

PROPOSE_PROMPT = (
    "You are guiding a player who just switched on Super Mario 64 from a "
    "fresh boot. The attached images, numbered 1 to {n} in order, are "
    "scenes the player has actually visited. Progress notes so far:\n"
    "{ledger}\n\n"
    "Pick the ONE image that best shows where the player should head to "
    "make progress toward collecting the next star, and describe the "
    "visible landmark in that image to walk toward. The landmark must be "
    "clearly visible in the image you pick, and it must be a physical "
    "place or object in the 3D game world — never a HUD or interface "
    "element (score counters, icons, text overlays, menus). Reply with "
    "exactly three lines:\nPICK: <image number>\nTARGET: <short visual "
    "description of the visible landmark>\nWHY: <one sentence: what "
    "reaching it leads to next in the game, from your own knowledge>"
)

STRATEGY_PROMPT = (
    "These images are scenes from a video game a player is exploring. "
    "If you recognize the game and the specific area, say which. Then in "
    "at most 6 short lines describe, from your own knowledge: the "
    "player's goal in this area, the route or way to make progress "
    "toward it, and hazards to avoid. Describe only things in the 3D "
    "game world — never interface elements."
)

VERIFY_PROMPT = (
    "Does this image clearly show: {statement}? Answer with exactly YES or NO."
)

POINT_CELLS = ("TL", "TC", "TR", "ML", "MC", "MR", "BL", "BC", "BR")
POINT_PROMPT = (
    "Look at this game scene. The image is divided into a 3x3 grid: "
    "rows T (top), M (middle), B (bottom); columns L (left), C (center), "
    "R (right). If the player wanted to reach HIGHER GROUND, which cell "
    "shows the most promising visible route or terrain to head toward? "
    "Consider only the 3D game world, never interface elements. Answer "
    "with exactly one cell code, e.g. TC."
)


def ensure_server(log_path: Path, timeout: float = 240.0,
                  ctx: int = 8192) -> None:
    """Health-check llama-server; launch it from the local GGUF if
    down. ctx sets -c ONLY on a fresh launch (a running server is
    reused as-is); default unchanged from the Phase-2 operating
    point."""

    try:
        with urllib.request.urlopen(f"{BASE}/health", timeout=3):
            return
    except Exception:
        pass
    snapshots = sorted(_GGUF_ROOT.glob("*")) if _GGUF_ROOT.exists() else []
    if not snapshots:
        raise FileNotFoundError(f"no gemma GGUF snapshot under {_GGUF_ROOT}")
    snap = snapshots[-1]
    model = next(snap.glob("*Q4_0.gguf"))
    mmproj = next(snap.glob("mmproj-*.gguf"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("ab")
    subprocess.Popen(
        [str(_SERVER), "-m", str(model), "--mmproj", str(mmproj),
         "--port", str(PORT), "--jinja", "--device", "CUDA0",
         "-ngl", "999", "-c", str(int(ctx))],
        stdout=handle, stderr=subprocess.STDOUT,
    )
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{BASE}/health", timeout=3):
                print("[judge] llama-server up", flush=True)
                return
        except Exception:
            time.sleep(3)
    raise TimeoutError("llama-server did not come up; see " + str(log_path))


class Judge:
    def __init__(self, out_dir: Path) -> None:
        ensure_server(out_dir / "llama-server.log")
        self.vlm = LlamaVLM()
        self.last_why = ""

    def propose_grounded(self, keyframes: list[Path], ledger: str,
                         attempt: int = 0) -> tuple[str, Path, float] | None:
        """Pick-then-describe: the judge chooses one of the SHOWN frames
        (choice-among-shown is its measured strength) and describes that
        frame's visible landmark — so the target is groundable by
        construction. Verification: the statement must score >= 7 on the
        picked frame AND pass the inverse yes/no check there.
        """

        deck = list(keyframes[:12])
        prompt = PROPOSE_PROMPT.format(
            n=len(deck), ledger=ledger[-2600:] or "(none yet)")
        if attempt:
            prompt += f"\n(Fresh look, round {attempt + 1}.)"
        reply = self.vlm._generate(deck, prompt, max_new_tokens=260)
        pick, statement, why = None, None, ""
        for line in reply.splitlines():
            upper = line.strip().upper()
            if upper.startswith("PICK:"):
                digits = "".join(ch for ch in line.split(":", 1)[1]
                                 if ch.isdigit())
                pick = int(digits) if digits else None
            elif upper.startswith("TARGET:"):
                statement = line.split(":", 1)[1].strip().strip('."')
            elif upper.startswith("WHY:"):
                why = line.split(":", 1)[1].strip()
        if pick is None or statement is None or len(statement) < 6 \
                or not (1 <= pick <= len(deck)):
            return None
        frame = deck[pick - 1]
        score, _ = self.vlm.score(str(frame), statement)
        if score < 7.0:
            return None
        # margin over the field (audit: the header promised this but only
        # bind() checked it) — a generic statement that scores high on
        # EVERY frame binds nothing; the target must be distinctive to
        # the picked view
        others = [self.vlm.score(str(path), statement)[0]
                  for path in deck if path != frame]
        if others:
            median = sorted(others)[len(others) // 2]
            if score - median < 2.0:
                return None
        verdict, _ = _yes_no(self.vlm, frame,
                             VERIFY_PROMPT.format(statement=statement))
        if not verdict:
            return None
        self.last_why = why            # milestone context for the notes
        return statement, frame, float(score)

    def brief(self, keyframes: list[Path]) -> str:
        """One-time strategy brief from the judge's OWN priors over the
        agent's own frames — the sanctioned game-knowledge channel."""

        return self.vlm._generate(list(keyframes[:5]), STRATEGY_PROMPT,
                                  max_new_tokens=320).strip()

    def point(self, frame: Path, votes: int = 3
              ) -> tuple[str, float] | None:
        """P3 pointing primitive: pick the 3x3 cell showing the best
        visible route to higher ground (ROCKET-1: spatial pointing beats
        language as the VLM->policy channel). Majority over `votes`
        samples; returns (cell, agreement) or None. NOT yet wired into
        any live loop — probe_pointing.py measures it first (the
        standing discipline: judge abilities are probed per class before
        deployment)."""

        from collections import Counter

        seen = []
        for k in range(votes):
            reply = self.vlm.vqa(str(frame), POINT_PROMPT,
                                 max_new_tokens=8,
                                 salt=f"vote{k}").upper()
            for cell in POINT_CELLS:
                if cell in reply:
                    seen.append(cell)
                    break
        if not seen:
            return None
        cell, count = Counter(seen).most_common(1)[0]
        return cell, count / len(seen)

    def bind(self, statement: str, keyframes: list[Path],
             ) -> tuple[Path, float] | None:
        """Ground a statement to one recorded frame, with verification.

        Admission: best score >= 7, margin over the median >= 2, and the
        inverse question answers YES. Returns None when the objective is
        not yet visible in the agent's experience (caller keeps exploring).
        """

        scores = [self.vlm.score(str(path), statement)[0] for path in keyframes]
        order = sorted(range(len(scores)), key=lambda i: scores[i],
                       reverse=True)
        best = order[0]
        median = sorted(scores)[len(scores) // 2]
        if scores[best] < 7.0 or scores[best] - median < 2.0:
            return None
        verdict, _ = _yes_no(self.vlm, keyframes[best],
                             VERIFY_PROMPT.format(statement=statement))
        if not verdict:
            return None
        return keyframes[best], float(scores[best])


def _yes_no(vlm: LlamaVLM, image: Path, question: str) -> tuple[bool, str]:
    """Majority-of-3: sampling at temp 1.0 makes a single binary read
    flaky — a 10/10-scored binding lost to one noisy NO (measured).
    Each vote carries a distinct cache salt: identical requests are
    disk-cached, so unsalted votes 2 and 3 just repeated vote 1 (Sol
    defect 9 — the 'majority' was one sample)."""

    votes = []
    for k in range(3):
        reply = vlm.vqa(str(image), question, max_new_tokens=16,
                        salt=f"vote{k}")
        votes.append("YES" in reply.upper())
        if votes.count(True) == 2 or votes.count(False) == 2:
            break
    return votes.count(True) >= 2, f"votes={votes}"
