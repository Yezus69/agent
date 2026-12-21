"""Score the manual's own sentences. A local language prior cannot insert an instruction or destination."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from couch.brain.task_brief import parse_manual

ROLES = {
    "A": "access to a physical location or container where the requested outcome is available",
    "B": "positive evidence that the exact requested outcome has happened or persisted",
    "C": "a required or useful resource for the request",
    "D": "loss, hazard, exclusion or a constraint that prevents success",
    "E": "general controls, appearance, starting conditions, irrelevant or uncertain information",
}


def questions(brief):
    if not brief.objectives:
        raise ValueError("request is missing")
    request = brief.objectives[0].text
    choices = "\n".join(f"{k}. {s}" for k, s in ROLES.items())
    for c in brief.clauses:
        yield (
            "Classify the quoted fact by its direct relation to the request. No outside knowledge. "
            "A possible action alone is not evidence of its result. If uncertain use E. "
            "Answer only with a single capital letter.\n"
            f"{choices}\nRequest: {request}\nFact: {c.text}\nAnswer:"
        )


@torch.inference_mode()
def classify(brief, model_id, device):
    from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True, padding_side="left")
    net = (
        Qwen3VLForConditionalGeneration.from_pretrained(model_id, local_files_only=True, dtype=torch.bfloat16)
        .to(device)
        .eval()
    )
    ids = [tok.encode(k, add_special_tokens=False) for k in ROLES]
    if any(len(s) != 1 for s in ids):
        raise ValueError("each answer must map to exactly one token")
    choices = torch.tensor([s[0] for s in ids], device=device)
    rows = []
    prompts = [
        tok.apply_chat_template([dict(role="user", content=q)], add_generation_prompt=True, tokenize=False)
        for q in questions(brief)
    ]
    for i in range(0, len(prompts), 6):
        batch = tok(prompts[i : i + 6], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        logits = (
            net(input_ids=batch.input_ids, attention_mask=batch.attention_mask, logits_to_keep=1).logits[:, -1].float()
        )
        selected = logits.index_select(1, choices)
        for j, p in enumerate(selected.softmax(-1)):
            c = brief.clauses[i + j]
            rows.append(
                dict(
                    start=c.start,
                    end=c.end,
                    text=c.text,
                    scores=dict(zip(ROLES, p.tolist(), strict=True)),
                    answer_mass=float(logits[j].softmax(-1)[choices].sum()),
                )
            )
    return dict(
        prior=model_id,
        manual_sha256=hashlib.sha256(brief.raw.encode()).hexdigest(),
        roles=ROLES,
        objectives=[c.text for c in brief.objectives],
        clauses=rows,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--manual", type=Path, required=True)
    p.add_argument("--prior", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    manual = parse_manual(args.manual.read_text())
    result = classify(manual, args.prior, args.device)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
