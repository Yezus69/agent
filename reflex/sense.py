"""The eyes of the judge: DINOv3, frozen, and a small head that learns to name the situation a picture shows."""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import DINOv3ViTConfig, DINOv3ViTModel

WEIGHTS = Path.home() / "models/dinov3-vits16-timm/model.safetensors"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def eyes(device):
    """DINOv3 ViT-S/16 from the timm file on this disk, in the shape transformers knows."""
    model = DINOv3ViTModel(DINOv3ViTConfig(hidden_size=384, intermediate_size=1536, num_attention_heads=6, num_hidden_layers=12, num_register_tokens=4,
                                           patch_size=16, query_bias=True, key_bias=False, value_bias=True, proj_bias=True, mlp_bias=True))
    have, want = load_file(WEIGHTS), model.state_dict()
    names = {"attn.proj": "attention.o_proj", "gamma_1": "layer_scale1.lambda1", "gamma_2": "layer_scale2.lambda1", "mlp.fc1": "mlp.up_proj",
             "mlp.fc2": "mlp.down_proj", "blocks.": "layer.", "cls_token": "embeddings.cls_token", "reg_token": "embeddings.register_tokens",
             "patch_embed.proj": "embeddings.patch_embeddings"}
    new = {}
    for k, v in have.items():
        for a, b in names.items():
            k = k.replace(a, b)
        if "attn.qkv" in k:
            for part, x in zip("qkv", v.chunk(3)):
                new[k.replace("attn.qkv", f"attention.{part}_proj")] = x
        else:
            new[k] = v
    prefix = "model." if any(k.startswith("model.") for k in want) else ""
    new = {(prefix + k if k.startswith("layer.") else k): v for k, v in new.items()}
    missing = {k for k in want if k not in new}
    assert not set(new) - set(want), sorted(set(new) - set(want))[:5]
    assert all(k.endswith(("q_proj.bias", "v_proj.bias", "mask_token")) for k in missing), sorted(missing)[:5]
    model.load_state_dict(new | {k: torch.zeros_like(want[k]) for k in missing})
    return model.eval().requires_grad_(False).to(device)


def prepare(rgb, size):
    """uint8 [n, h, w, 3] -> what DINO wants, at size (h, w)"""
    x = rgb.permute(0, 3, 1, 2).float() / 255
    if x.shape[-2:] != tuple(size):
        x = F.interpolate(x, size, mode="bilinear", antialias=x.shape[-1] > size[1], align_corners=False)
    return (x - x.new_tensor(MEAN)[:, None, None]) / x.new_tensor(STD)[:, None, None]


SEEN = (112, 160)  # the judge's picture: 7 x 10 patches


class Head(nn.Module):
    """Names the situation: a linear reading of the whole picture plus a few looks at its parts."""

    def __init__(self, names, dim=384, looks=4, wide=96):
        super().__init__()
        self.norm, self.whole = nn.LayerNorm(dim), nn.Linear(2 * dim, names)
        self.key, self.what, self.ask = nn.Linear(dim, looks), nn.Linear(dim, wide), nn.Linear(looks * wide, names)
        self.where = nn.Parameter(torch.zeros(looks, SEEN[0] // 16 * (SEEN[1] // 16)))
        nn.init.zeros_(self.ask.weight)

    def forward(self, tokens, drop=0.0):
        """tokens [n, 1 + 4 + patches, dim] as DINO gives them -> logits [n, names]"""
        x = self.norm(tokens.float())
        cls, patch = x[:, 0], x[:, 5:]
        part = torch.einsum("npk,npd->nkd", (self.key(patch) + self.where.T).softmax(1), self.what(patch)).flatten(1)
        return self.whole(F.dropout(torch.cat([cls, patch.mean(1)], -1), drop, self.training)) + self.ask(F.dropout(part, drop, self.training))


def grown(head, names):
    """The same head with room for more names: what it knows it keeps"""
    new = Head(names).to(head.whole.weight.device)
    old, now = head.state_dict(), new.state_dict()
    for k, x in now.items():
        if x.shape == old[k].shape:
            x.copy_(old[k])
        else:
            x[:len(old[k])] = old[k]
            if k.endswith("bias"):
                x[len(old[k]):] = old[k].min()  # a new name is not guessed before it is learned
    new.load_state_dict(now)
    return new


def gist(tokens, middle):
    """One unit vector for a picture: the mean of its parts, seen from the middle of all pictures."""
    return F.normalize(tokens[:, 5:].float().mean(1) - middle, dim=-1)


class Judge:
    """What the coach has taught so far, reloaded whenever the coach has written something new."""

    def __init__(self, folder, device):
        self.folder, self.device, self.when = Path(folder), device, 0
        model = eyes(device)
        self.see = torch.compile(lambda x: model(x).last_hidden_state)
        self.head, self.names, self.want = None, [], None
        self.bank, self.of, self.middle = torch.zeros(0, 384, device=device), torch.zeros(0, dtype=torch.long, device=device), 0.0

    def refresh(self):
        path = self.folder / "sense.pt"
        if not path.exists() or path.stat().st_mtime_ns == self.when:
            return False
        self.when = path.stat().st_mtime_ns
        s = torch.load(path, map_location=self.device, weights_only=True)
        self.names, self.middle, self.bank, self.of, self.near = s["names"], s["middle"], s["bank"], s["of"], s["near"]
        self.want = s["want"].cpu().numpy()
        self.head = Head(len(self.names)).to(self.device).eval().requires_grad_(False)
        self.head.load_state_dict(s["head"])
        return True

    @torch.no_grad()
    def tokens(self, rgb):
        with torch.autocast("cuda", torch.bfloat16):
            return self.see(prepare(rgb, SEEN))

    @torch.no_grad()
    def look(self, rgb, expect=None, tokens=None):
        """expect [n, k]: the names of the places where each life may be now or next, -2 for none; for them it need not be as sure as for others
        -> name (-1 when it does not know), the likeliest name all the same, how new the picture looks, its tokens"""
        tokens = self.tokens(rgb) if tokens is None else tokens
        if self.head is None:
            none = torch.full((len(rgb),), -1, device=self.device)
            return none, none, torch.ones(len(rgb), device=self.device), tokens
        chance = self.head(tokens).softmax(-1)
        sure, name = chance.max(-1)
        if expect is not None:
            there = (expect >= 0) & (expect < chance.shape[1])
            most, which = torch.where(there, chance.gather(1, expect.clamp(0, chance.shape[1] - 1)), 0.0).max(-1)
            at_home = most > 0.45
            sure, name = torch.where(at_home, 1.0, sure), torch.where(at_home, expect.gather(1, which[:, None])[:, 0], name)
        alike = gist(tokens, self.middle) @ self.bank.T
        own = alike.masked_fill(self.of[None] != name[:, None], -1).max(-1).values
        known = (sure > 0.8) & (own > self.near[name])
        alike, nearest = alike.max(-1)
        return torch.where(known, name, -1), torch.where(known, name, self.of[nearest]), 1 - alike, tokens


class Reader:
    """Knows pictures and words (SigLIP 2, frozen): how well does a picture fit a description that nobody has ever shown it?"""

    def __init__(self, device):
        from transformers import AutoModel, AutoTokenizer
        path = next((Path.home() / ".cache/huggingface/hub/models--google--siglip2-large-patch16-256/snapshots").iterdir())
        self.model, self.read, self.device = AutoModel.from_pretrained(path, dtype=torch.float16).to(device).eval(), AutoTokenizer.from_pretrained(path), device

    @torch.no_grad()
    def fits(self, rgb, texts):
        """uint8 [n, h, w, 3] -> [n, texts]"""
        out = lambda x: F.normalize(getattr(x, "pooler_output", x).float(), dim=-1)
        x = self.read([t.lower()[:300] for t in texts], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(self.device)
        words = out(self.model.get_text_features(input_ids=x["input_ids"]))
        rows = []
        for part in torch.from_numpy(rgb).split(256):
            y = F.interpolate(part.to(self.device).permute(0, 3, 1, 2).float() / 127.5 - 1, (256, 256), mode="bilinear")
            rows.append(out(self.model.get_image_features(pixel_values=y.half())) @ words.T)
        return torch.cat(rows).cpu().numpy()
