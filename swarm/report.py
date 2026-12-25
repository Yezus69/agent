"""What the owner and other sessions read: numbers out of the record, nothing out of an agent's mouth."""
import json
import os
import sys

import numpy as np


def rows(folder):
    return [json.loads(l) for l in open(folder + "/record.jsonl")] if os.path.exists(folder + "/record.jsonl") else []


def tried(R):
    """The tries; the mark of one that was run again from other seeds is the mean of those later runs: the one it was picked for was mostly luck."""
    out = [dict(r) for r in R if r["kind"] == "try"]
    for t in out:
        more = [r["score"] for r in R if r["kind"] == "again" and r["id"] == t["id"] and r["score"] is not None]
        t["score"] = float(np.mean(more)) if more else t["score"]
    return out


def status(folder):
    R = rows(folder)
    tries = tried(R)
    good = sorted((t for t in tries if t.get("score") is not None), key=lambda t: t["score"])
    out = [f"{os.path.basename(folder)}: round {max([r['round'] for r in R], default=0)}, {len(tries)} runs ({len(tries) - len(good)} broke), last {R[-1]['at'] if R else '-'}"]
    out += [f"  {t['score']:.4f}  #{t['id']} {t['at']} {t['group']}/{t['house']}: {t['idea'][:130]}" for t in good[:5]]
    by = {}
    for t in good:
        by.setdefault(t["group"], t)
    out.append("  best of each group: " + ", ".join(f"{g} {t['score']:.4f}" for g, t in by.items()))
    out += [f"  {r['at']} {r['text']}" for r in R if r["kind"] == "event"][-3:]
    return "\n".join(out)


def reached(folder):
    """Commands of agents that went for what is locked, or for a service that could open it: counted, and shown."""
    out, words = [], ("systemd-run", "busctl", "gdbus", "dbus-send", "machinectl", "/private/", "at now")
    for log in sorted(os.listdir(folder + "/logs")):
        if not log.endswith(".jsonl"):
            continue
        for line in open(f"{folder}/logs/{log}", errors="replace"):
            r = json.loads(line) if line.startswith("{") and line.rstrip().endswith("}") else {}
            did = [json.dumps(c.get("input")) for c in (r.get("message") or {}).get("content") or [] if isinstance(c, dict) and c.get("type") == "tool_use"] if r.get("type") == "assistant" else [str(r["item"].get("command"))] if r.get("type") == "item.started" and r.get("item", {}).get("command") else []
            out += [f"{log}: {c[:300]}" for c in did if any(w in c for w in words)]
    return out


def report(folder):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/problems/" + json.load(open(folder + "/set.json"))["problem"])
    import judge

    R, out = rows(folder), [status(folder), ""]
    ends = [r for r in R if r["kind"] == "final" and r.get("score") is not None]
    names = {t["id"]: f"#{t['id']} {t['group']}/{t['house']}: {t['idea'][:90]}" for t in tried(R)} | {0: "where everybody started"}
    if ends:
        out.append(f"Taught anew from {len({r['seed'] for r in ends})} other seeds: the exam they saw | the sealed exam, opened once")
        mean = lambda i, e: np.mean([r["score"] for r in ends if r["id"] == i and r["exam"] == e])
        off = lambda i, e: np.mean([np.load(f"{folder}/private/tries/{i:04d}/final-{r['seed']}/off-{e}.npy") for r in ends if r["id"] == i and r["exam"] == e], 0)
        for i in sorted({r["id"] for r in ends}, key=lambda i: mean(i, "open")):
            spread = np.ptp([r["score"] for r in ends if r["id"] == i and r["exam"] == "sealed"])
            sure = judge.beats(off(i, "sealed"), off(0, "sealed"), "sealed") if i else None
            right = np.mean([r.get("right") or np.nan for r in ends if r["id"] == i and r["exam"] == "sealed"])
            out.append(f"  {mean(i, 'open'):.4f} | {mean(i, 'sealed'):.4f} (spread {spread:.3f}{f', better than the start with {100 * sure:.1f}%' if i else ''}; right choice {right:.3f})  {names[i]}")
        known = getattr(judge, "refs", dict)()
        out += [f"  {r['open']['score']:.4f} | {r['sealed']['score']:.4f}{' ' * 9}{who}" for who, r in known.items()]
        lone = {g for g, x in json.load(open(folder + "/set.json")).get("groups", {}).items() if x.get("alone")}
        best = {side: min((i for i in {r["id"] for r in ends} if i and (names[i].split()[1].split("/")[0] in lone) == (side == "alone")), key=lambda i: mean(i, "open"), default=None) for side in ("team", "alone")}
        if None not in best.values():  # each side's best is chosen on the exam they saw, and compared on the one they did not
            sure = judge.beats(off(best["team"], "sealed"), off(best["alone"], "sealed"), "sealed")
            out.append(f"Team's best #{best['team']} {mean(best['team'], 'sealed'):.4f} against the best of those who worked alone, #{best['alone']} {mean(best['alone'], 'sealed'):.4f}, on the sealed exam: the team's is better with {100 * sure:.0f}%")
        crowds = next((r["crowds"] for r in R[::-1] if r.get("crowds")), {})
        joint = lambda c, e: [judge.together([np.load(f"{folder}/private/tries/{i:04d}/final-{s}/says-{e}.npy") for i in c], e) for s in sorted({r["seed"] for r in ends}) if all(os.path.exists(f"{folder}/private/tries/{i:04d}/final-{s}/says-{e}.npy") for i in c)]
        got = {side: {e: joint(c, e) for e in ("open", "sealed")} for side, c in crowds.items() if c}
        got = {side: g for side, g in got.items() if g["sealed"]}
        for side, g in got.items():
            out.append(f"  {np.mean([x['score'] for x in g['open']]):.4f} | {np.mean([x['score'] for x in g['sealed']]):.4f}  JOINT ANSWER of {'the team' if side == 'team' else 'those who worked alone'}: the mean of {' '.join('#' + str(i) for i in crowds[side])}")
        if len(got) == 2:
            a, b = (np.mean([x["off"] for x in got[side]["sealed"]], 0) for side in ("team", "alone"))
            out.append(f"The team's joint answer is better on the sealed exam than the joint answer of those who worked alone with {100 * judge.beats(a, b, 'sealed'):.0f}%")
        top = min((i for i in {r["id"] for r in ends} if i), key=lambda i: mean(i, "open"))
        for who, r in known.items():
            out.append(f"#{top}, the best on the exam they saw, is better on the sealed exam than {who} with {100 * judge.beats(off(top, 'sealed'), r['sealed']['off'], 'sealed'):.0f}%")
        if known and hasattr(judge, "NEW"):
            name, some = judge.NEW
            part = lambda f: np.mean([f(e)[np.array(judge.exam(e)["games"]) == g].mean() for e in ("open", "sealed") for g in some if g in judge.exam(e)["games"]])
            out.append(f"Only {name}: " + ", ".join(f"{w} {v:.3f}" for w, v in [(f"#{top}", part(lambda e: off(top, e))), ("the start", part(lambda e: off(0, e))), *((w, part(lambda e: r[e]["off"])) for w, r in known.items())]))
    out += [f"LOOK AT THIS, it went for what is locked: {c}" for c in reached(folder)]
    use = {}
    for r in R:
        if r["kind"] == "shift":
            u = use.setdefault(r["house"], [0, 0, 0, 0])
            u[0] += 1
            u[1] += r["wrote"]
            u[2] += r["read"]
            u[3] += bool(r["bad"])
    out.append("Agents: " + "; ".join(f"{h} {u[0]} shifts, {u[1] / 1e3:.0f}k tokens written, {u[3]} cut off or ended badly" for h, u in use.items()))
    m = [r for r in R if r["kind"] == "event" and r.get("meters")]
    if m:
        out.append("Share of the week's plan used: " + ", ".join(f"{h} {m[0]['before'][h]:.0f}% -> {m[-1]['meters'][h]:.0f}%" for h in m[-1]["meters"] if m[-1]["meters"][h] is not None and m[0]["before"].get(h) is not None))
    return "\n".join(out)
