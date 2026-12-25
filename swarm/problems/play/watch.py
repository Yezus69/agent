"""A part must leave alone the bodies in which it is off, and what all parts are shown: else its effect could not be told from the brain without it. This looks over its shoulder: dry.py at every beat, the seat in real play at every so manyth, for some things only happen there."""
import torch

HOOKS = ("begin", "read", "notice", "want", "ideas", "weigh", "keep", "thumbs")


def watch(agent, every=1):
    """agent: a brain made of parts (parts, on, P, beat). Whoever is caught gets an error at its next call, which takes it out of the run with these words"""
    caught = {}
    differ = lambda v, w: (torch.nan_to_num(v.float()) != torch.nan_to_num(w.float())).reshape(len(w), -1).any(1)

    def over(name, hook, real, turn):
        def seen(*a):
            for text, flag in caught.pop(name, []):  # worked out on the card meanwhile: nobody has waited for it
                if bool(flag):
                    raise RuntimeError(text)
            if (agent.beat + turn) % every:
                return real(*a)
            P, off = agent.P, ~agent.on[name]
            mine = {k: v.clone() for k, v in vars(P).items() if torch.is_tensor(v) and v.ndim and len(v) == agent.n}
            shown = [(x, k, v.clone()) for x in a if hasattr(x, "beat") and hasattr(x, "way") for k, v in vars(x).items() if torch.is_tensor(v) and v.ndim]
            out = real(*a)
            found = []
            for k, w in mine.items():
                v = getattr(P, k, None)
                found.append((f"it changes P.{k} in a body in which it is off (self.on): its effect could not be told from the brain without it", (differ(v, w) & off).any() if torch.is_tensor(v) and v.shape == w.shape else True))
            found += [(f"it changes now.{k} in place, which every part after it reads: work on a copy, and give back what is to change", differ(getattr(x, k), w).any()) for x, k, w in shown]
            caught.setdefault(name, []).extend(found)
            return out

        return seen

    for turn, (name, p) in enumerate(agent.parts.items()):
        for hook in HOOKS:
            if hasattr(p, hook):
                setattr(p, hook, over(name, hook, getattr(p, hook), turn))
    return caught
