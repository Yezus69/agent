import os
import threading

import torch
import torch.nn.functional as F

PATH = os.path.expanduser("~/models/embeddinggemma-2")
PROMPT = "task: sentence similarity | query: "


def canon(t):
    return " ".join(str(t).strip().removesuffix(".").lower().split())


class Words:
    def __init__(self, device="cpu", dim=256, path=PATH):
        from transformers import AutoModel, AutoTokenizer
        self.device, self.dim, self.lock = torch.device(device), dim, threading.Lock()
        self.tok = AutoTokenizer.from_pretrained(path)
        self.net = AutoModel.from_pretrained(path, dtype=torch.bfloat16, vision_config=None, audio_config=None).language_model.to(self.device).eval()
        self.index, self.texts, self.table = {}, [], torch.zeros(0, dim)

    @torch.inference_mode()
    def embed(self, texts):
        x = self.tok([PROMPT + t for t in texts], padding=True, return_tensors="pt").to(self.device)
        h = self.net(**x).last_hidden_state * x["attention_mask"].unsqueeze(-1)
        return F.normalize(h.float().sum(1)[:, :self.dim], dim=-1).cpu()

    def ids(self, texts):
        keys = [canon(t) for t in texts]
        with self.lock:
            new = list(dict.fromkeys(k for k in keys if k not in self.index))
        if new:
            v = self.embed(new)
            with self.lock:
                add = [(k, x) for k, x in zip(new, v) if k not in self.index]
                if add:
                    self.index |= {k: len(self.texts) + j for j, (k, _) in enumerate(add)}
                    self.texts += [k for k, _ in add]
                    self.table = torch.cat([self.table, torch.stack([x for _, x in add])])
        with self.lock:
            return [self.index[k] for k in keys]

    def vectors(self, ids):
        return self.table[torch.as_tensor(ids, dtype=torch.long)]

    def state(self):
        with self.lock:
            return {"texts": list(self.texts), "table": self.table.clone()}

    def restore(self, state):
        texts, table = state["texts"], state["table"]
        if len(set(texts)) != len(texts) or table.shape != (len(texts), self.dim):
            raise ValueError("invalid saved word table")
        with self.lock:
            self.texts, self.table = list(texts), table.cpu().clone()
            self.index = {text: i for i, text in enumerate(texts)}
