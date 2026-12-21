"""Local visual hypotheses from past observations and executed controls. No action generation."""

from dataclasses import dataclass
from itertools import groupby

import numpy as np

from couch.brain.task_brief import parse_manual


@dataclass(frozen=True)
class Hypothesis:
    context: str
    observed: str
    passive: str
    test: str

    @classmethod
    def parse(cls, answer):
        fields = {}
        for line in answer.splitlines():
            key, sep, text = line.strip().partition(":")
            if sep and key in ("SEE", "PASSIVE", "TEST", "MODE"):
                if key in fields:
                    return cls("uncertain", "", "", "")
                fields[key] = text.strip()
        mode = fields.get("MODE", "").lower()
        if mode not in ("scripted", "playable", "interface") or len(fields) != 4 or not all(fields.values()):
            mode = "uncertain"
        return cls(mode, fields.get("SEE", ""), fields.get("PASSIVE", ""), fields.get("TEST", ""))


def summarize(pads, neutral, buttons):
    """Include every issued pad up to, but never at or after, the last observation."""
    if pads.ndim != 2 or pads.shape[1] != len(buttons) + 1 or len(pads) == 0 or len(pads) % 3:
        raise ValueError("need three complete and equally spaced command intervals")

    def describe(pad):
        stick = "center" if pad[0] == neutral else f"position {pad[0]}"
        held = [name for name, pressed in zip(buttons, pad[1:], strict=True) if pressed]
        return "stick " + stick + ", " + ("+".join(held) or "no buttons")

    def interval(part):
        return " / ".join(f"{len(list(group))} ticks {name}" for name, group in groupby(map(describe, part)))

    return "; ".join(f"{i} to {i + 1}: " + interval(part) for i, part in enumerate(np.split(pads, 3), 1))


def prompt(manual, avatar, history):
    brief = parse_manual(manual)
    objective = brief.objectives[0].text if brief.objectives else manual
    observations = brief.for_role("observation")
    evidence = observations[0].text if observations else ""
    caution = (
        "Establish WHO is moving what before learning. Seeing a character can mean a title screen or an automatic "
        "introduction. If the view moves even with hands off, consider momentum and camera follow as well as a "
        "scripted flyover. Do not assume issuing a command caused a change."
    )
    return f"""You are an embodied player learning the rules of a game by experimentation.
{manual.splitlines()[0]}
Avatar: {avatar}. Objective: {objective}
Manual evidence: {evidence}
You saw these four successive images. You issued these commands between them: {history}.
{caution}
Report four short lines about the final screen, under 12 words per line. No actions, walkthroughs or locations to visit.
SEE: what is visible, including any menu, the avatar, and normal in-world status indicators
PASSIVE: what would continue without new input
TEST: visual evidence that would distinguish control from automatic motion
MODE: choose exactly one word:
INTERFACE for a menu, selection screen, title portrait or dialogue/pause overlay
SCRIPTED for a cinematic, flyover or automatic arrival
PLAYABLE for active play with normal gameplay indicators and an in-world avatar
UNCERTAIN for ambiguous evidence"""


class SceneReader:
    def __init__(self, manual, avatar, device, model="Qwen/Qwen3-VL-8B-Instruct"):
        import torch
        from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil

        self.device = device
        self.vision = Qwen2VLImageProcessorPil.from_pretrained(model, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, padding_side="left")
        self.net = (
            Qwen3VLForConditionalGeneration.from_pretrained(model, local_files_only=True, dtype=torch.bfloat16)
            .to(device)
            .eval()
        )
        self.manual, self.avatar = manual, avatar

    def read(self, clips, histories):
        import torch
        from PIL import Image

        if len(clips) != len(histories):
            raise ValueError("one command history per clip")
        if len(clips) > 4:
            return [
                result for i in range(0, len(clips), 4) for result in self.read(clips[i : i + 4], histories[i : i + 4])
            ]
        if not clips:
            return []
        images = []
        texts = []
        for clip, history in zip(clips, histories, strict=True):
            if len(clip) != 4:
                raise ValueError("expected four chronological observations")
            images.extend(Image.fromarray(x).resize((320, 240), Image.Resampling.BILINEAR) for x in clip)
            query = prompt(self.manual, self.avatar, history)
            msg = [dict(role="user", content=[dict(type="image") for _ in range(4)] + [dict(type="text", text=query)])]
            texts.append(self.tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
        img = self.vision(images=images, return_tensors="pt")
        count = int(img.image_grid_thw[0].prod() // self.vision.merge_size**2)
        if any(t.count("<|image_pad|>") != 4 for t in texts):
            raise ValueError("unexpected image placeholders")
        texts = [t.replace("<|image_pad|>", "<|image_pad|>" * count) for t in texts]
        tok = self.tokenizer(texts, padding=True, return_tensors="pt", add_special_tokens=False)
        tok.update(img)
        tok["mm_token_type_ids"] = (tok.input_ids == self.net.config.image_token_id).long()
        with torch.inference_mode():
            ids = self.net.generate(**tok.to(self.device), max_new_tokens=112, do_sample=False)
        answers = self.tokenizer.batch_decode(ids[:, tok.input_ids.shape[1] :], skip_special_tokens=True)
        return [Hypothesis.parse(text) for text in answers]
