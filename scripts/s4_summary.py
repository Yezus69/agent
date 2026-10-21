import argparse
import json
from pathlib import Path

KEYS = (("hit_t_ch", "hits/ch"), ("death_t_ch", "deaths/ch"), ("approach_ch", "approaches/ch"), ("fence_tel_ch", "fence/ch"))


def load(p):
    p = Path(p)
    return json.load(open(p)) if p.exists() else None


def frozen(d, runs):
    L = ["## Frozen evals (telemetry scoring only)", "", "| run | bodies | course-h | hits | hits/ch | deaths | deaths/ch | zone s/ch | approaches/ch | fence/ch | stars |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        f = load(d / r / "funnel.json")
        if f is None:
            L.append(f"| {r} | missing | | | | | | | | | |")
            continue
        t, ch = f["arms"]["all"]["rows"][-1], f["arms"]["all"]["rows"][-1]["course_h"]
        v = lambda k: "-" if t.get(k) is None else f"{t[k]:.3f}"
        L.append(f"| {r} | {f['bodies']} | {ch:.2f} | {int(t.get('hit_t', 0))} | {v('hit_t_ch')} | {int(t.get('death_t', 0))} | {v('death_t_ch')} | {t['zone_s'] / ch if ch else 0:.2f} | {v('approach_ch')} | {v('fence_tel_ch')} | {int(t.get('stars', 0))} |")
    return L


def regions(paths):
    L = ["## Hits + deaths per course-hour by region, against the control (body bootstrap CI90)", ""]
    for p in paths:
        g = load(p)
        if g is None:
            L.append(f"missing {p}")
            continue
        L.append(f"ref = {g['ref']}; regions: {g['definition']}")
        L.append("")
        L.append("| group | bodies | course-s | hits | deaths | hd/ch | CI90 | /ref | CI90 |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for nm, x in g["groups"].items():
            v = x.get("vs_ref", {}).get("total", {})
            L.append(f"| {nm} | {x['bodies']} | {x['course_s']:.0f} | {x['hits']} | {x['deaths']} | {x['hd_ch']:.2f} | {x['hd_ch_ci90']} | {v.get('ratio') and round(v['ratio'], 3)} | {v.get('ci90')} |")
        L.append("")
        L.append("| group | " + " | ".join(g["regions"]) + " |")
        L.append("|---|" + "---|" * len(g["regions"]))
        for nm, x in g["groups"].items():
            cell = lambda reg: (lambda c, v: f"{c['course_s']:.0f}s {c['hits'] + c['deaths']}ev" + ("" if v is None or v["ratio"] is None else f" x{v['ratio']:.2f} {v['ci90']}"))(x["cells"][reg], x.get("vs_ref", {}).get(reg))
            L.append(f"| {nm} | " + " | ".join(cell(reg) for reg in g["regions"]) + " |")
        L += ["", *[f"- {x['statement']}" for x in g["groups"].values() if "statement" in x], ""]
    return L


def adapt(p):
    a = load(p)
    L = ["## Remap: in-context adaptation to unseen controller mappings (x2M, error px at 2-4 s after a mapping change)", ""]
    if a is None:
        return L + [f"missing {p}"]
    L += [f"onsets {a['onsets']}; twin = no-belief model; g_* = 1 - E[belief]/E[control] with body CI95 (positive = the belief helps)", "",
          "| model | step | bodies | onsets | belief | twin | shuffled | swapped | g_twin | g_swap | growth d_swap [0,0.3)->[2,4) s |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in a["evals"]:
        for grp in ("held/all", "ref/all", "train/all"):
            if grp not in e["curves"]:
                continue
            c = next(c for c in e["curves"][grp]["curve"] if c["band"] == [20, 40])
            v, ch = c["err_vs"], e["curves"][grp]["change"]
            L.append(f"| {Path(e['model']).stem} {grp} | {e['model_step']} | {c['bodies']} | {c['onsets']} | {c['err']['belief']} | {c['err']['twin']} | {c['err']['shuffled']} | {c['err']['swapped']} |"
                     f" {v['twin_rel']['est']:+.3f} {v['twin_rel']['ci_body']} | {v['swapped_rel']['est']:+.3f} {v['swapped_rel']['ci_body']} | {ch['swapped_diff']['est']:+.2f} px {ch['swapped_diff']['ci_body']} |")
    return L


def spot(p):
    c = load(p)
    L = ["## The proof run at the hard spot: arm V (the full agent) vs arm W (its shuffled-outcome twin), per window of play", ""]
    if c is None:
        return L + [f"missing {p}"]
    for run, R in c["runs_out"].items():
        a, b = R["pair"]
        L += [f"{run}: {a} (n={len(R['bodies'][a])} bodies) vs {b} (n={len(R['bodies'][b])}), windows of {c['window_ticks']} ticks, spot {c['spot']}; CI90 by body bootstrap, p by body-label permutation; "
              f"primaries {', '.join(k for k, v in R['metrics'].items() if v.get('primary'))} at alpha 0.05/3", "",
              "| metric | " + " | ".join(f"w{j}" for j in range(R["windows"])) + f" | all {a} | all {b} | p | slope {a} | slope {b} | slope diff | p | verdict |", "|---|" + "---|" * (R["windows"] + 8)]
        for k, m in R["metrics"].items():
            cell = lambda r: "/".join("-" if r[nm][0] is None else f"{r[nm][0]:.2f}" for nm in (a, b))
            t = m["total"]
            L.append(f"| {k}{' *' if m.get('primary') else ''} | " + " | ".join(cell(r) for r in m["per_window"]) + f" | {t[a][0]} {t[a][1]} | {t[b][0]} {t[b][1]} | {t['perm_p']} | {m['slope'][a][0]} {m['slope'][a][1]} | "
                     f"{m['slope'][b][0]} {m['slope'][b][1]} | {m['slope']['diff']} | {m['slope']['perm_p']} | {m['verdict']} |")
        L += ["", f"cells are {a}/{b}; * = primary; definitions in {p}", ""]
    return L


def frozen_curve(p):
    c = load(p)
    L = ["## Frozen checkpoints of the lineage (same seeds), x = log(1+training hours), against the twin", ""]
    if c is None:
        return L + [f"missing {p}"]
    labs = list(c["course_h"])
    L += ["| metric | " + " | ".join(f"{k} ({c['course_h'][k]} ch)" for k in labs) + " | slope CI90 | end - twin CI90 | p | verdict |", "|---|" + "---|" * (len(labs) + 4)]
    for k, m in c["metrics"].items():
        vt = m.get("vs_twin") or {}
        L.append(f"| {k}{' *' if m.get('primary') else ''} | " + " | ".join("-" if m["points"][x][0] is None else f"{m['points'][x][0]:.3f} {m['points'][x][1]}" for x in labs)
                 + f" | {m['slope']} | {vt.get('diff')} {vt.get('ci90')} | {vt.get('perm_p')} | {m['verdict']} |")
    return L + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--runs", default="h0,F_end,Fs_end,rt_F_end")
    ap.add_argument("--regions", default="", help="comma-separated regions json files")
    ap.add_argument("--adapt", default="")
    ap.add_argument("--curve", default="")
    ap.add_argument("--spot", default="", help="funnel.py --curve json of the proof run")
    ap.add_argument("--frozen", default="", help="funnel.py --frozen json of the frozen checkpoints")
    a = ap.parse_args()
    d = Path(a.dir)
    L = [f"# S4 morning evaluation ({d})", "", "Every number is from frozen weights; telemetry scores only. Controls: Fs = the equal-compute shuffled-outcome twin, h0 = the step-0 snapshot; n is given per row.", ""]
    L += spot(a.spot) + [""] if a.spot else []
    L += frozen_curve(a.frozen) if a.frozen else []
    L += frozen(d, a.runs.split(",")) + [""]
    L += regions([p for p in a.regions.split(",") if p])
    if a.adapt:
        L += adapt(a.adapt) + [""]
    c = load(a.curve) if a.curve else None
    if c is not None:
        L += ["## Learning curve of the planner's risk ranking (gate (i) on held-out bodies), F vs Fs", "", "```", *c["table"], "```", ""]
    (d / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
