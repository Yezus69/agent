"""Async VLM bias over frontier anchors: yes/no binding, never ranking.

The one VLM operation with measured ~0.9 precision on this repo's own
frames is binding -- "is X visible / is the player doing X in THIS
image" -- so that is the only question this module asks, one anchor
frame at a time. Scores land on `Anchor.bias` in [0, 1] and multiply
selection weight; an anchor never scored keeps bias 0 and a neutral
weight, so a dead VLM degrades the explorer to its own visit counts.

The module is generic; the QUESTIONS are data (a prompts file that may
name whatever the game shows -- prompts are cheap to change per game).
"""

from __future__ import annotations

import threading
import time

from rl.bridge import VoteClient, _says_yes  # noqa: F401  (fraction voting)


class FrontierBiaser(threading.Thread):
    def __init__(self, archive, client: VoteClient, prompts: list[str],
                 votes: int = 3, batch: int = 16, period_s: float = 20.0,
                 log=print) -> None:
        super().__init__(daemon=True)
        self.archive = archive
        self.client = client
        self.prompts = list(prompts)
        self.votes = int(votes)
        self.batch = int(batch)
        self.period_s = float(period_s)
        self.log = log
        self.scored = 0
        self.failures = 0
        self.stop_flag = False

    def run(self) -> None:
        while not self.stop_flag:
            try:
                pending = [a for a in self.archive.anchors
                           if a.bias == 0.0 and not getattr(a, "_seen", False)]
                pending = pending[-self.batch:]      # newest first
                for anchor in pending:
                    if self.stop_flag:
                        return
                    frame = str(self.archive.root / anchor.frame_file)
                    total = 0.0
                    for pi, prompt in enumerate(self.prompts):
                        total += self.client.fraction(
                            frame, prompt, self.votes,
                            salt=f"bias-{anchor.anchor_id}-{pi}")
                    anchor.bias = total / max(1, len(self.prompts))
                    anchor._seen = True
                    self.scored += 1
            except Exception as error:  # keep the explorer alive
                self.failures += 1
                self.log(f"biaser: {error}")
            time.sleep(self.period_s)
