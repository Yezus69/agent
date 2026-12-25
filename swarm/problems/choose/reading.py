"""Eyes that have read the booklet. A pretrained net for pictures and words (Qwen3-VL-8B, never taught here) reads what the game says of itself, then looks at the picture of the moment;
kept is what two of its middle layers make of each of the 15 x 20 patches: what a thing is, seen with the rules in mind. The turn to fewer numbers is found on lesson games only.
python reading.py CARD FILE_look.pt...   -> FILE_read.pt beside each"""
import inspect
import io
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../foresee")
from prepare import EXAMS

BASE = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b")
LAYERS, KEEP, TURN = (16, 24), 96, "/dev/shm/swarm/choose/turn.pt"


def asked(about):
    a = json.loads(about)
    says = "; ".join(f"{k}: {v}" for k, v in a.get("buttons", {}).items() if v)
    return f"You are playing a game. {a.get('title', '')}. {a.get('manual', '')[:900]} Buttons: {says[:500]}. Look at the screen now: what brings you forward, what hurts or kills you, where do you have to go, what can you use?"


class Reader:
    def __init__(self, dev):
        from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

        self.dev, self.talk = dev, AutoTokenizer.from_pretrained(BASE, padding_side="left")
        self.net = Qwen3VLForConditionalGeneration.from_pretrained(BASE, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
        words = self.net.model.language_model
        words.layers = words.layers[: LAYERS[-1] + 1]  # nothing deeper is needed
        self.got = {}
        for n in LAYERS:
            words.layers[n].register_forward_hook(lambda m, i, o, n=n: self.got.__setitem__(n, o[0] if isinstance(o, tuple) else o))

    def more(self, at):
        """Some versions of the library want to be told which words are pieces of the picture."""
        return dict(mm_token_type_ids=at.int()) if "mm_token_type_ids" in inspect.signature(self.net.model.forward).parameters else {}

    @torch.inference_mode()
    def __call__(self, pics, abouts):
        """-> (n, 300, layers, width)"""
        x = torch.from_numpy(np.stack([np.asarray(Image.open(io.BytesIO(p)).convert("RGB")) for p in pics])).to(self.dev).permute(0, 3, 1, 2).float() / 255
        x = ((F.interpolate(x, (480, 640), mode="bicubic", antialias=True).clamp(0, 1) - 0.5) / 0.5)[:, None].expand(-1, 2, -1, -1, -1)  # one picture counts as two frames of a film
        x = x.reshape(len(pics), 2, 3, 15, 2, 16, 20, 2, 16).permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(len(pics) * 1200, -1)  # as the net was taught: patches of 16, four neighbours together
        texts = [f"<|im_start|>user\n{asked(a)}<|vision_start|>{'<|image_pad|>' * 300}<|vision_end|><|im_end|>\n" for a in abouts]
        b = self.talk(texts, return_tensors="pt", padding=True).to(self.dev)
        at = b["input_ids"] == self.net.config.image_token_id
        assert (at.sum(1) == 300).all(), at.sum(1)
        self.net.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], pixel_values=x.to(torch.bfloat16), image_grid_thw=torch.tensor([[1, 30, 40]] * len(pics), device=self.dev), **self.more(at), use_cache=False)
        return torch.stack([self.got[n][at].unflatten(0, (len(pics), 300)) for n in LAYERS], 2).float()


def turn_of(reader, d, many=480):
    """The directions in which each layer varies most over pictures of the lessons."""
    mine = [i for i, g in enumerate(d["games"]) if g not in sum(EXAMS.values(), [])]
    some, out = [mine[i] for i in torch.randperm(len(mine), generator=torch.Generator().manual_seed(0))[:many].tolist()], []
    z = torch.cat([reader([d["pics"][i] for i in some[a : a + 12]], [d["abouts"][i] for i in some[a : a + 12]])[:, ::3] for a in range(0, many, 12)]).flatten(0, 1)
    for n in range(len(LAYERS)):
        x = z[:, n]
        m, s = x.mean(0), x.std(0).clamp_min(1e-3)
        x = ((x - m) / s).clamp(-8, 8)
        v = torch.linalg.eigh((x.T @ x / len(x)).double())[1].flip(-1)[:, :KEEP].float()
        out.append((m.cpu(), s.cpu(), v.cpu(), (x @ v).std().cpu()))
    torch.save(out, TURN + f".{os.getpid()}"), os.rename(TURN + f".{os.getpid()}", TURN)


def main(card, files):
    dev = torch.device(f"cuda:{card}")
    torch.cuda.set_device(dev), torch.set_num_threads(8)
    reader = Reader(dev)
    for f in files:
        d = torch.load(f, map_location="cpu", mmap=True, weights_only=False)
        if card == 0 and not os.path.exists(TURN):
            os.makedirs(os.path.dirname(TURN), exist_ok=True), turn_of(reader, d)
        while not os.path.exists(TURN):
            time.sleep(1)
        turn, out, n, t0 = [[x.to(dev) for x in t] for t in torch.load(TURN)], [], len(d["pics"]), time.time()
        for a in range(0, n, 16):
            z = reader(d["pics"][a : a + 16], d["abouts"][a : a + 16])
            z = torch.cat([((z[:, :, k] - m) / s).clamp(-8, 8) @ v / q for k, (m, s, v, q) in enumerate(turn)], -1)  # (n, 300, 2 * KEEP), about one wide
            c = d["cell"][a : a + 16].long().to(dev)
            z = z.gather(1, c.clamp_min(0)[..., None].expand(-1, -1, z.shape[-1])) * (c >= 0)[..., None]
            out.append((z * 32).round().clamp(-127, 127).to(torch.int8).cpu())
            if a % 1600 == 0:
                print(os.path.basename(f), a, "of", n, f"{time.time() - t0:.0f} s", flush=True)
        torch.save(dict(keys=d["keys"], read=torch.cat(out)), f.replace("_look.pt", "_read.pt"))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:])
