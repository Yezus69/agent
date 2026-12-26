"""What words mean, as 768 numbers (EmbeddingGemma 2), kept once worked out. The body reads goals, notes and the booklet through these."""
import os
from pathlib import Path

import torch

MODEL, KEPT = Path.home() / "models/embeddinggemma-2", Path(__file__).resolve().parents[1] / "runs/lab/reflex/words.pt"

COMMON = """go to the door|take the key|open the chest|jump|jump over the gap|roll|roll to the left|roll to the right|roll back|step aside|run away|come closer
strike|strike twice|strike three times|strike hard|raise the shield|wait|wait, another blow follows|keep away|use the lever|push the box|climb the ladder|swim up|drink|eat
put it down|throw it|pour the water|light the fire|turn left|turn right|turn round|go straight on|go up the stairs|go down|follow the path|look around|crouch|shoot|aim
beat the foe|get behind it|cross the bridge|enter the room|talk to the man|pick it up|fetch the pot|stand still|hold on|let go|ride|read the sign""".replace("\n", "|").split("|")


class Words:
    def __init__(self, device="cpu"):
        self.device, self.net = device, None
        kept = torch.load(KEPT, weights_only=True) if KEPT.exists() else {"text": [""], "mean": torch.zeros(1, 768)}
        self.text, self.mean, self.middle = kept["text"], kept["mean"].to(device), kept.get("middle")
        self.at = {t: i for i, t in enumerate(self.text)}
        if self.middle is None:
            self._learn(COMMON)
        self.middle = self.middle.to(device)

    def ids(self, texts):
        """The number of each text; self.mean[number] is what it means. Number 0 is nothing said."""
        new = sorted({t for t in texts if t not in self.at})
        if new:
            self._learn(new)
        return [self.at[t] for t in texts]

    def say(self, texts):
        """What each text means, [n, 768]"""
        rows = self.ids(texts)  # first: new words make the table longer
        return self.mean[rows]

    @torch.no_grad()
    def _learn(self, new):
        from transformers import AutoModel, AutoTokenizer
        if self.net is None:
            self.read, self.net = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL, dtype=torch.float32).eval().to(self.device)
        rows = []
        for k in range(0, len(new), 64):
            x = self.read(new[k:k + 64], padding=True, return_tensors="pt").to(self.device)
            out = self.net(**x).last_hidden_state
            w = (x["attention_mask"].bool() & ~torch.isin(x["input_ids"], torch.tensor(self.read.all_special_ids, device=self.device)))[..., None].float()
            rows.append(torch.nn.functional.normalize((out * w).sum(1) / w.sum(1).clamp(min=1), dim=-1))
        rows = torch.cat(rows).to(self.device)
        if self.middle is None:  # what all short orders have in common says nothing
            self.middle = rows.mean(0)
        for t in new:
            self.at[t] = len(self.text)
            self.text.append(t)
        self.mean = torch.cat([self.mean, torch.nn.functional.normalize(rows - self.middle, dim=-1) * 8])
        torch.save({"text": self.text, "mean": self.mean.cpu(), "middle": self.middle.cpu()}, new := KEPT.with_suffix(f".{os.getpid()}"))
        os.replace(new, KEPT)  # others may be reading it
