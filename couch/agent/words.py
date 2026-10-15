import os
import threading
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from couch.agent.replay import store

PATH = os.path.expanduser("~/models/embeddinggemma-2")
PROMPT = "task: sentence similarity | query: "


class Words:
    def __init__(self, device="cuda:0", dim=256, path=PATH, journal=None):
        self.device, self.dim, self.tok, self.lock = device, dim, AutoTokenizer.from_pretrained(path), threading.Lock()
        self.net = AutoModel.from_pretrained(path, dtype=torch.bfloat16, vision_config=None, audio_config=None).language_model.to(device).eval()
        self.texts, self.index, self.table = [], {}, torch.zeros(64, dim, dtype=torch.half, device=device)
        self.journal = Path(journal) if journal is not None else None
        if self.journal is not None and self.journal.exists():
            saved, self.journal = self.journal, None
            self.load(torch.load(saved, weights_only=False))
            self.journal = saved

    @property
    def vectors(self):
        n = len(self.texts)
        return self.table[:n]

    @torch.inference_mode()
    def embed(self, texts):
        x = self.tok([PROMPT + t for t in texts], padding=True, return_tensors="pt").to(self.device)
        h = self.net(**x).last_hidden_state * x["attention_mask"].unsqueeze(-1)
        return F.normalize(h.float().sum(1)[:, :self.dim], dim=-1)

    def ids(self, texts):
        keys = [" ".join(t.strip().removesuffix(".").lower().split()) for t in texts]
        with self.lock:
            if new := list(dict.fromkeys(k for k in keys if k not in self.index)):
                n, v = len(self.texts), self.embed(new).half()
                while n + len(new) > len(self.table):
                    self.table = torch.cat([self.table, torch.zeros_like(self.table)])
                self.table[n:n + len(new)] = v
                if self.journal is not None:
                    store({"texts": self.texts + new}, self.journal)
                self.index |= {k: n + j for j, k in enumerate(new)}
                self.texts += new
            return [self.index[k] for k in keys]

    def state(self):
        return {"texts": list(self.texts)}

    def load(self, state):
        n = min(len(self.texts), len(state["texts"]))
        if self.texts[:n] != state["texts"][:n]:
            raise ValueError("Replay vocabulary differs from checkpoint phrase IDs")
        for i in range(0, len(state["texts"]), 256):
            self.ids(state["texts"][i:i + 256])
