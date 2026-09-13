from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

REPO = "unsloth/embeddinggemma-300m"


class Embedder:
    def __init__(self, device="cpu"):
        snap = Path(snapshot_download(REPO))
        self.device, dt = device, torch.float32 if device == "cpu" else torch.bfloat16
        self.tok = AutoTokenizer.from_pretrained(snap)
        self.model = AutoModel.from_pretrained(snap, dtype=dt).to(device).eval()
        dense = ("2_Dense", "3_Dense")
        self.dense = [load_file(snap / d / "model.safetensors")["linear.weight"].to(device, dt) for d in dense]
        q, _ = torch.linalg.qr(torch.randn(768, 256, generator=torch.Generator().manual_seed(0)))
        self.proj = q.to(device)

    @torch.no_grad()
    def __call__(self, texts):
        b = self.tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.device)
        h = self.model(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
        e = (h * m).sum(1) / m.sum(1)
        for w in self.dense:
            e = e @ w.T
        e = torch.nn.functional.normalize(e.float(), dim=-1) @ self.proj
        return torch.nn.functional.normalize(e, dim=-1).cpu().numpy().astype(np.float32)
