import argparse
import collections
import json
from pathlib import Path

import numpy as np

import ladder
from distil import courses, names

TAIL = 30


def jl(p):
    p = Path(p)
    return [json.loads(x) for x in open(p) if x.strip()] if p.exists() else []


def pct(x, q):
    return [round(float(v), 2) for v in np.percentile(x, q)] if len(x) else None


def h5(run):
    rows = [r for r in jl(Path(run) / "log.jsonl") if r.get("minutes")]
    out, prev = [], None
    for r in rows:
        if prev is not None and r["minutes"] >= 2 and "controller_intervals" in r:
            dc, dh = r["controller_intervals"] - prev["controller_intervals"], r["held_intervals"] - prev["held_intervals"]
            out.append({"minute": r["minutes"], "cap_99": r.get("cap_99"), "rt_latency_p99": r.get("rt_latency_p99"), "held": dh, "boundaries": dc, "held_share": round(dh / max(dc, 1), 5),
                        "ftp_max": r.get("ftp_max"), "inflight": r.get("th_inflight"), "reflections": r.get("th_reflections")})
        prev = r
    return out


def main():
    ap = argparse.ArgumentParser(description="Q3's C0-a read (evaluation only, never read by the agent): zones, the obstacle, tries and visits there, deaths, follow rate, answer age, H5 and Codex points")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--hours", default="wall")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Q, B = ladder.q3(a.runs, a.hours)
    bh = Q["body_hours"]
    ob = Q["obstacle"]["transition"] if Q["obstacle"] else None
    by = {(b["run"], b["body"]): b for b in B}
    tries, applied, answers, fades, meters, asks = [], [], [], [], [], []
    for run in a.runs:
        d = Path(run) / "two"
        tries += [r | {"run": str(run)} for r in jl(d / "tries.jsonl")]
        applied += [r | {"run": str(run)} for r in jl(d / "applied.jsonl")]
        answers += [r | {"run": str(run)} for r in jl(d / "answers.jsonl")]
        fades += [r | {"run": str(run)} for r in jl(d / "fades.jsonl")]
        meters.append(jl(d / "meter.jsonl"))
        asks += jl(d / "asks.jsonl")
    done = [r for r in tries if r.get("outcome") not in (None, "censored", "reset")]
    out = {"runs": a.runs, "body_hours": bh, "zones": Q["zones"], "obstacle": Q["obstacle"], "fallback": Q.get("fallback"), "transitions": Q["transitions"]}

    def at(r, k):
        b = by[(r["run"], r["body"])]
        z = b["Z"][r["start"]] if r["start"] < len(b["Z"]) else -1
        return z == k

    def passed(r, k):
        b = by[(r["run"], r["body"])]
        return any(w == "pass" and r["start"] <= e <= r["end"] + TAIL for s, e, w in b["visits"][k])

    per = {}
    for k in range(len(ladder.ZONES) - 1):
        T = [r for r in done if at(r, k)]
        per[ladder.ZONES[k]] = {"tries": len(T), "tries_per_body_hour": round(len(T) / max(bh, 1e-9), 2), "passes": sum(passed(r, k) for r in T),
                                "pass_per_try": round(sum(passed(r, k) for r in T) / max(len(T), 1), 4), "own_outcomes": dict(collections.Counter(r["outcome"] for r in T))}
    out["tries_by_zone"] = per
    if ob is not None:
        out["at_obstacle"] = per[ladder.ZONES[ob]] | {k: Q["transitions"][str(ob)][k] for k in ("visits", "visits_per_body_hour", "passes_per_visit", "seconds_in_zone", "seconds_back_median")}
    oc = collections.Counter(r["outcome"] for r in done)
    succ = sum(oc[k] for k in ("success", "arrival"))
    out["tries"] = {"finished": len(done), "per_body_hour": round(len(done) / max(bh, 1e-9), 2), "outcomes": dict(oc), "own_success_share": round(succ / max(len(done), 1), 4),
                    "camera_share_of_reached": round(oc["camera"] / max(oc["camera"] + succ, 1), 4), "seconds_p50": pct([(r.get("fade", r["end"]) - r["start"]) / 10 for r in done], [50])}
    fate = collections.Counter(r["fate"] for r in applied)
    issued = {(r["run"], r["did"]) for r in applied if r["fate"] == "try"}
    reached = {(r["run"], r["did"]) for r in done if r["outcome"] in ("success", "arrival")}
    out["answers"] = {"landed": len([r for r in answers if r.get("did") is not None]), "failed": len([r for r in answers if r.get("did") is None]), "fates": dict(fate),
                      "follow_rate": round(len(issued & reached) / max(len(issued), 1), 4), "targets_issued": len(issued), "targets_reached": len(issued & reached)}
    land = [r["landed"] - r["asked"] for r in answers]
    app = [r["applied"] - r["asked"] for r in applied]
    out["answer_age_s"] = {"landed_p50_p90": pct(np.array(land) / 10, [50, 90]), "applied_p50_p90": pct(np.array(app) / 10, [50, 90]), "secs_p50_p90": pct([r["secs"] for r in answers], [50, 90])}
    texts = [str((r.get("answer") or {}).get("target", "")) for r in answers if r.get("answer")]
    cs = courses()
    nm = [names(x, cs) for x in texts]
    out["names"] = {"answers": len(texts), **{k: round(sum(x[k] for x in nm) / max(len(nm), 1), 4) for k in ("course", "star", "object")},
                    "any": round(sum(any(x.values()) for x in nm) / max(len(nm), 1), 4), "top_targets": collections.Counter(t.lower() for t in texts).most_common(12)}
    deaths_tel = sum(len(b["deaths"]) for b in B)
    own = [f for f in fades if f.get("kind") == "death"]
    ages = collections.Counter(("0-5 s" if s["age"] < 50 else "5-15 s" if s["age"] < 150 else "over 15 s") for s in (f["snap"] for f in own) if s)
    pend = collections.Counter("pending" if (f["snap"] or {}).get("pending") else "none" for f in own)
    mode = collections.Counter({0: "reflex", 1: "try", 2: "edge"}.get((f["snap"] or {}).get("mode"), "unknown") for f in own)
    out["deaths"] = {"telemetry": deaths_tel, "own": len(own), "per_minute_alive_telemetry": round(deaths_tel / max(bh * 60, 1e-9), 4), "per_minute_alive_own": round(len(own) / max(bh * 60, 1e-9), 4),
                     "own_by_goal_age": dict(ages), "own_by_pending_answer": dict(pend), "own_by_mode": dict(mode)}
    m0 = [m[0]["weekly"] for m in meters if m and m[0].get("start")]
    last = [max([r["weekly"] for r in m if r.get("weekly") is not None], default=None) for m in meters]
    spent = (max(x for x in last if x is not None) - min(m0)) if m0 and any(x is not None for x in last) else None
    out["codex"] = {"meter_start": m0, "meter_end": last, "points_spent": spent, "points_per_body_hour": round(spent / max(bh, 1e-9), 3) if spent is not None else None,
                    "capped": [any(r.get("stop") == "cap" for r in m) for m in meters]}
    out["h5"] = {str(run): h5(run) for run in a.runs}
    allm = [m for v in out["h5"].values() for m in v]
    out["h5_summary"] = {"minutes": len(allm), "cap_99_max": max((m["cap_99"] or 0) for m in allm) if allm else None, "rt_latency_p99_max": max((m["rt_latency_p99"] or 0) for m in allm) if allm else None,
                         "held_share_max": max(m["held_share"] for m in allm) if allm else None, "minutes_over_100ms": sum(((m["cap_99"] or 0) >= 100) or ((m["rt_latency_p99"] or 0) >= 100) for m in allm),
                         "minutes_over_1pct_held": sum(m["held_share"] > 0.01 for m in allm)}
    out["asks"] = {"n": len(asks), "frame_age_errors": sum(any(abs((x["t"] - b) - tk) > 9 for b, tk in zip((150, 100, 50), x["ticks"][:3])) or x["ticks"][3] != x["t"] for x in asks)}
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in ("body_hours", "obstacle", "fallback", "tries", "answers", "answer_age_s", "deaths", "codex", "h5_summary", "asks")}, default=str))


if __name__ == "__main__":
    main()
