"""Words into numbers: a game's booklet and what each button does. A small pretrained text net reads them once; what it said is kept in a file."""
import hashlib
from pathlib import Path

import torch

from yard.player import BUTTONS, LONG, WORDS
from yard.stage import RUNS

MODEL, KEPT = Path.home() / "models/embeddinggemma-2", RUNS / "words.pt"
_net, _kept = None, None


@torch.inference_mode()
def read(texts):
    """-> for each text (tokens, WORDS), half precision"""
    global _net, _kept
    if _kept is None:
        _kept = torch.load(KEPT) if KEPT.exists() else {}
    keys = [hashlib.sha1(f"2 {LONG} {t}".encode()).hexdigest() for t in texts]
    todo = {k: t for k, t in zip(keys, texts) if k not in _kept}
    if todo:
        if _net is None:
            from transformers import AutoModel, AutoTokenizer

            _net = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL, dtype=torch.float32).eval()
        for k, t in todo.items():
            x = _net[0](t, return_tensors="pt", truncation=True, max_length=LONG)
            _kept[k] = words_of(_net[1](**x).last_hidden_state[0].float(), x["input_ids"][0], _net[0]).half().cpu()
        new = torch.load(KEPT) if KEPT.exists() else {}
        new.update(_kept)
        tmp = KEPT.with_suffix(f".{hashlib.sha1(keys[0].encode()).hexdigest()[:6]}")
        torch.save(new, tmp), tmp.replace(KEPT)
    return [_kept[k] for k in keys]


def words_of(h, ids, cut):
    """Only the words themselves: the marks for beginning and end say nothing, and louder than all of them. h (tokens, WORDS), ids (tokens), cut: who cut the text into them"""
    h = h[~torch.isin(ids, torch.tensor(cut.all_special_ids, device=ids.device))]
    return h / h.std().clamp_min(1e-3) if len(h) else h


def meaning(h):
    """One vector for a few words, of the same size however many they are"""
    m = h.float().mean(0)
    return m / m.std().clamp_min(1e-3)


def booklet(about, read=read):
    """about: what a game says of itself; read: who turns texts into numbers -> words (LONG, WORDS), which are words, what each button means (buttons, WORDS), which are used"""
    page = read([f"{about.get('title', '')}. {about.get('manual', '')}"])[0]
    words, there = torch.zeros(LONG, WORDS), torch.zeros(LONG, dtype=torch.bool)
    words[: len(page)], there[: len(page)] = page, True
    means, used, does = torch.zeros(len(BUTTONS), WORDS), torch.zeros(len(BUTTONS)), {k: v for k, v in about.get("buttons", {}).items() if k in BUTTONS}
    for k, x in zip(does, read(list(does.values())) if does else []):
        i = BUTTONS.index(k)
        means[i], used[i] = meaning(x) if len(x) else 0, 1
    return words, there, means, used
