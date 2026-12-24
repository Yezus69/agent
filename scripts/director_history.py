import json
import math
import re
from collections import Counter
from itertools import pairwise
from pathlib import Path

REFERENCE = re.compile(r"(docs/FAILED\.md|lab/(?:results|decisions)\.jsonl)(?::|#L)(\d+)(?:-L?\d+)?", re.I)


def _records(root):
    name = "docs/FAILED.md"
    lines = (root / name).read_text().splitlines()
    start = 0
    for i, line in enumerate([*lines, ""]):
        if line.startswith(("#", "- ")) or not line.strip():
            if start < i and not (i == start + 1 and lines[start].startswith("#")):
                yield name, start + 1, i, "", "\n".join(lines[start:i])
            start = i if line.strip() else i + 1

    for name in ("lab/results.jsonl", "lab/decisions.jsonl"):
        with (root / name).open() as src:
            for i, line in enumerate(src, 1):
                if line.strip():
                    entry = json.loads(line)
                    yield name, i, i, entry["id"].casefold(), json.dumps(entry, ensure_ascii=False)


def _terms(text):
    words = re.findall(r"[^\W_]+", text.casefold())
    return frozenset(words).union(f"{a} {b}" for a, b in pairwise(words))


def history(root: Path, query: str, *, limit: int = 6) -> str:
    refs = [(f.casefold(), int(n)) for f, n in REFERENCE.findall(query)]
    terms = _terms(REFERENCE.sub(" ", query))
    if not (terms or refs) or limit <= 0:
        return ""
    ids = {w for w in terms if re.fullmatch(r"[rd]\d+", w)}
    matches, frequency = {}, Counter()
    size = total = 0
    for path, start, end, name, text in _records(root):
        total += 1
        words = _terms(text)
        size += len(words)
        common = terms & words
        cited = any(f == path.casefold() and start <= n <= end for f, n in refs)
        if not common and not cited:
            continue
        key = " ".join(text.casefold().replace("**", "").split())
        if key not in matches or cited:
            source = f"{path}:{start}" + (f"-{end}" if start != end else "")
            matches[key] = (cited, name, words, common, f"{source}\n{text}")
            frequency.update(common)
    if not matches:
        return ""

    # Weight rare terms and phrases, discount long entries and repeated wording.
    avg = size / total
    weights = {w: math.log1p(total / n) for w, n in frequency.items()}
    covered = set()

    def score(key):
        cited, name, words, common, _ = matches[key]
        weight = math.fsum(weights[w] for w in common)
        novelty = 1 - len(words & covered) / max(len(words), 1)
        return cited, name in ids, bool(ids & common), weight * novelty / (avg + len(words))

    excerpts = []
    for _ in range(min(limit, len(matches))):
        _, _, words, _, excerpt = matches.pop(max(matches, key=score))
        covered.update(words)
        excerpts.append(excerpt)
    return "\n\n".join(excerpts)
