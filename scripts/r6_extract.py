import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import r4_coach as r4

OUT = ROOT / "runs/r6"
PROBES = {
    "side": ("Where in this picture is Princess Peach's castle? Answer left, middle, right, or none. Use picture thirds; answer none when the castle is absent.", "Location:", ["left", "middle", "right", "none"]),
    "dist": ("How close is Mario to Princess Peach's castle in this picture? Answer near, far, or unknown. Answer unknown when its location cannot be determined.", "Distance:", ["near", "far", "unknown"]),
}

for _k, _noun in (("bridge", "the wooden bridge"), ("tree", "the nearest tree"), ("door", "the castle's front door"), ("painting", "the Bob-omb Battlefield painting"), ("adoor", "the nearest door"), ("ddoor", "the wooden double doors"), ("shore", "the grassy shoreline"), ("stairs", "the red-carpeted staircase"), ("ywall", "the yellowish plaster wall where the course paintings hang"), ("bobp", "the Bob-omb Battlefield painting showing three black Bob-ombs against a blue sky"), ("spath", "the stone path")):
    PROBES[f"side_{_k}"] = (PROBES["side"][0].replace("Princess Peach's castle", _noun).replace("the castle is absent", "it is absent"), "Location:", PROBES["side"][2])
    PROBES[f"dist_{_k}"] = (PROBES["dist"][0].replace("Princess Peach's castle", _noun), "Distance:", PROBES["dist"][2])

if (OUT / "ga2/probes.json").exists():
    _p = json.loads((OUT / "ga2/probes.json").read_text(encoding="utf-8"))
    for _i, _q in enumerate([x["question"] for x in _p["situations"]] + [_p["goal_question"]]):
        PROBES[f"c{_i}"] = (_q + " Answer yes or no.", "Answer:", ["yes", "no"])
    for _i, _s in enumerate(_p["situations"]):
        PROBES[f"e{_i}"] = (f"Statement: \"{_s['ends_when']}\" Is the statement true in this picture? Answer yes or no.", "Answer:", ["yes", "no"])


def main(probe, shard="0", shards="1", limit="0", root="", sub=""):
    if root:
        r4.CLIPS = ROOT / root
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    question, prefix, words = PROBES[probe]
    snaps = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots"
    model_path = next(p for p in snaps.iterdir() if p.is_dir())
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, min_pixels=80 * 28 * 28, max_pixels=110 * 28 * 28)
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to("cuda").eval()
    head = model.get_output_embeddings()
    ids = [processor.tokenizer.encode(" " + w, add_special_tokens=False) for w in words]
    assert all(len(i) == 1 for i in ids), ids
    ids = [i[0] for i in ids]
    dst_dir = OUT / sub / f"z_{probe}"
    dst_dir.mkdir(parents=True, exist_ok=True)
    (OUT / f"words_{probe}.json").write_text(json.dumps(dict(zip(words, ids))), encoding="utf-8")
    names = sorted(p.stem for p in r4.CLIPS.glob("*.npz"))
    names = np.random.default_rng(0).permutation(names).tolist()
    if int(limit):
        names = names[: int(limit)]
    names = names[int(shard)::int(shards)]
    prompt = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    text = processor.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True) + prefix
    base = getattr(model, "model", model)
    norm = getattr(getattr(base, "language_model", base), "norm", None)
    checked, apply_norm, t0 = False, False, time.time()
    for ci, name in enumerate(names):
        dst = dst_dir / f"{name}.npz"
        if dst.exists():
            continue
        clip = r4.load(name)
        images = [Image.fromarray(r4.frame(clip, min(199, 10 * w + 10))[..., ::-1]) for w in range(20)]
        inp = processor(text=[text] * 20, images=images, padding=True, return_tensors="pt")
        inp = {k: v.to("cuda") for k, v in inp.items()}
        with torch.no_grad():
            out = model(**inp, output_hidden_states=True, use_cache=False, logits_to_keep=1)
        h = out.hidden_states[-1][:, -1]
        if not checked:
            direct = (head(h).float() - out.logits[:, -1].float()).abs().max().item()
            altered = float("inf") if norm is None else (head(norm(h)).float() - out.logits[:, -1].float()).abs().max().item()
            apply_norm = altered < direct
            if min(direct, altered) > 1e-2:
                raise RuntimeError(f"lm_head verification failed: {min(direct, altered)}")
            lp = out.logits[:, -1].float().log_softmax(-1)
            for r in (0, 9, 19):
                top = lp[r].topk(6)
                print(name, r, [(processor.tokenizer.decode([int(i)]), round(float(v), 2)) for v, i in zip(top.values, top.indices)], "option mass", float(lp[r, ids].exp().sum()), flush=True)
            checked = True
        if apply_norm:
            h = norm(h)
        lp = out.logits[:, -1].float().log_softmax(-1)[:, ids]
        np.savez(dst, h=h.float().cpu().numpy().astype(np.float16), logp=lp.cpu().numpy().astype(np.float16))
        print(f"{ci + 1}/{len(names)} {20 * (ci + 1) / (time.time() - t0):.2f} frames/s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
