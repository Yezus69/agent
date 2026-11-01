import json
import math
import sys
from html import escape
from pathlib import Path

import numpy as np

SP = Path(__file__).resolve().parent
ROOT = SP.parents[1]
sys.path.insert(0, str(ROOT))
RUN = ROOT / "runs/lab/L3-upgrade/20261031-185642"
S = json.load(open(RUN / "surgery/up_end.json"))
MK = '<marker id="{id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" class="{cls}"/></marker>'


def T(x, y, s, cls="", anchor=None):
    a = f' text-anchor="{anchor}"' if anchor else ""
    c = f' class="{cls}"' if cls else ""
    return f'<text x="{x:.1f}" y="{y:.1f}"{a}{c}>{escape(s)}</text>'


def svg(w, h, label, body, minw=760):
    return f'<svg class="dg" viewBox="0 0 {w} {h}" style="min-width:{minw}px" role="img" aria-label="{escape(label)}">' + "".join(body) + "</svg>"


def fig_clock():
    rows = [("A game frame (the game runs 30 per second)", 1 / 30, None, "ink", "33 ms"),
            ("One decision: a pad held for 3 game frames", 0.1, None, "ink", "0.1 s"),
            ("One learner update (about 5 per second)", 0.19, None, "g", "≈0.19 s"),
            ("Pain counts ×10 in the decision credit", 1.0, None, "s", "first 1 s"),
            ("Imagination looks ahead (15 steps)", 1.5, None, "a", "1.5 s"),
            ("Decision credit window", 3.0, None, "g", "3 s"),
            ("Terra's spacing between rated frames", 1.0, 3.75, "p", "1–3.75 s"),
            ("One training window (64 ticks)", 6.4, None, "g", "6.4 s"),
            ("New weights reach the 32 players", 15, None, "g", "15 s"),
            ("Paid progress level: median of the last 20 s", 20, None, "s", "20 s"),
            ("Reward horizon of the returns (γ = 0.997)", 1 / 0.003 / 10, None, "e", "33 s"),
            ("Terra review round (up to 20 lives)", 120, None, "p", "2 min"),
            ("Game restart; session records reset", 360, None, "ink", "6 game-min"),
            ("Replay fully overwritten by new play", 1084, None, "e", "≈18 min"),
            ("A run: L3 15 min … Q4-C1 3 h", 900, 10800, "ink", "15 min – 3 h")]
    W, L, X0, X1 = 1000, 438, 456, 972
    lo, hi = math.log10(0.02), math.log10(14000)
    px = lambda t: X0 + (math.log10(t) - lo) / (hi - lo) * (X1 - X0)
    top, rh = 46, 25
    H = top + len(rows) * rh + 12
    b = []
    for t, lab in ((0.1, "0.1 s"), (1, "1 s"), (10, "10 s"), (60, "1 min"), (600, "10 min"), (3600, "1 h")):
        x = px(t)
        b.append(f'<path d="M{x:.1f} {top - 10}V{H - 8}" class="grid"/>')
        b.append(T(x, top - 18, lab, "mono tm", "middle"))
    for i, (lab, t0, t1, lane, val) in enumerate(rows):
        y = top + i * rh + rh / 2
        b.append(T(L, y + 4, lab, "ts", "end"))
        cls = {"ink": "f-ink", "g": "f-g", "s": "f-s", "a": "f-a", "p": "f-p", "e": "f-e"}[lane]
        stroke = {"ink": "", "g": " ln-g", "s": " ln-s", "a": " ln-a", "p": " ln-p", "e": " ln-e"}[lane]
        if t1 is None:
            x = px(t0)
            b.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" class="{cls}"/>')
            b.append(T(x + 11, y + 4, val, "mono tm"))
        else:
            a, c = px(t0), px(t1)
            b.append(f'<path d="M{a:.1f} {y:.1f}H{c:.1f}" class="ln{stroke}" style="stroke-width:7px;stroke-linecap:round"/>')
            if c + 11 + 8 * len(val) < W:
                b.append(T(c + 11, y + 4, val, "mono tm"))
            else:
                b.append(T(a - 11, y + 4, val, "mono tm", "end"))
    return svg(W, H, "Timescales of the loop on a log axis, from a 33 ms game frame to a 3-hour run.", b, 820)


def life_data():
    judge = [json.loads(x) for x in open(RUN / "up/judge.jsonl")]
    s2 = {json.loads(x)["key"]: json.loads(x) for x in open(RUN / "up/s2.jsonl")}
    j = [r for r in judge if r["body"] == 25 and r["born"] == 10800][0]
    ans = s2[j["key"]]["answer"]
    ans = ans if isinstance(ans, dict) else json.loads(ans)
    ks = list(range(j["born"], j["end"] + 1, 10))
    ticks = [ks[s] for s in sorted(set(np.linspace(0, len(ks) - 1, min(96, len(ks))).round().astype(int).tolist()))]
    t = np.array([(k - j["born"]) / 10 for k in ticks])
    fr = {int(f["n"]): f for f in ans["frames"]}
    v = np.array([float(fr[n + 1]["progress"]) for n in range(len(ticks))])
    places = [fr[n + 1]["place"] for n in range(len(ticks))]
    sm = np.convolve(np.pad(v, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    top, steps, rec = sm[0], [], [sm[0]]
    for k in range(1, len(sm)):
        g = (sm[k] - top) / 5.0
        if g >= 0.1:
            steps.append((k, g))
            top = sm[k]
        rec.append(top)
    assert len(steps) == j["relabel"]["writes"], (len(steps), j["relabel"])
    assert abs(sum(g for _, g in steps) - j["relabel"]["new"]) < 0.01
    return t, v, places, steps, np.array(rec), j


def fig_life():
    t, v, places, steps, rec, j = life_data()
    W, H = 1000, 336
    X0, X1, Y0, k = 60, 972, 244, 3.4
    x = lambda s: X0 + s / 360 * (X1 - X0)
    y = lambda r: Y0 - r * k
    b = []
    for r in range(0, 61, 10):
        b.append(f'<path d="M{X0} {y(r):.1f}H{X1}" class="grid"/>')
        b.append(T(X0 - 8, y(r) + 4, str(r), "mono tm", "end"))
    for m in range(7):
        b.append(T(x(60 * m), Y0 + 18, "0" if m == 0 else f"{m} min", "mono tm", "middle"))
    b.append(T(X0 - 8, 22, "Terra's rating, 0–100", "ts tm", None))
    pts = " ".join(f"{x(a):.1f},{y(c):.1f}" for a, c in zip(t, v))
    rp = [f"{x(t[0]):.1f},{y(rec[0]):.1f}"]
    for i in range(1, len(t)):
        rp.append(f"{x(t[i]):.1f},{y(rec[i - 1]):.1f}")
        rp.append(f"{x(t[i]):.1f},{y(rec[i]):.1f}")
    b.append(f'<polyline points="{" ".join(rp)}" class="ln ln-s" style="stroke-width:2px;stroke-dasharray:6 4"/>')
    b.append(f'<polyline points="{pts}" class="ln ln-p" style="stroke-width:2.4px;stroke-linejoin:round"/>')
    for a, c in zip(t, v):
        b.append(f'<circle cx="{x(a):.1f}" cy="{y(c):.1f}" r="2.3" class="f-p"/>')
    marks = [(1, "castle grounds"), (9, "castle entrance hall"), (13, "jumping into the Bob-omb painting"), (31, "foot of the white slope"),
             (62, "beside Chain Chomp and its post"), (80, "outside the barred star gate")]
    for i, (n, _) in enumerate(marks):
        cx, cy = x(t[n - 1]), y(v[n - 1])
        my = cy - 22
        b.append(f'<path d="M{cx:.1f} {cy - 4:.1f}V{my + 8:.1f}" class="ln ln-m"/>')
        b.append(f'<circle cx="{cx:.1f}" cy="{my:.1f}" r="9" class="f-ink"/>')
        b.append(T(cx, my + 4, str(i + 1), "on-dark", "middle"))
    SY = 316
    b.append(T(X0 - 8, SY - 2, "pay", "ts tm", "end"))
    b.append(f'<path d="M{X0} {SY}H{X1}" class="axis"/>')
    for kk, g in steps:
        xx = x(t[kk])
        b.append(f'<rect x="{xx - 2:.1f}" y="{SY - g * 34:.1f}" width="4" height="{g * 34:.1f}" class="f-s"/>')
    b.append(T(X1, SY - 26, f"{len(steps)} record steps, {sum(g for _, g in steps):.1f} in total", "ts c-s", "end"))
    b.append(T(X1, y(55) - 30, "dashed: the record that is paid", "ts c-s", "end"))
    legend = '<ol class="legend" style="list-style:none;padding:0;margin:0">' + "".join(
        f'<li style="max-width:none"><b style="font-family:var(--mono);color:var(--ink)">{i + 1}</b>&nbsp; {int(round(t[n - 1]))} s · {escape(places[n - 1])} · {v[n - 1]:.0f}</li>'
        for i, (n, _) in enumerate(marks)) + "</ol>"
    return svg(W, H, "Terra's frame-by-frame ratings of one life of body 25, rising from 0 on the castle grounds to 55 beside Chain Chomp and settling at 50 by the gate, with the record steps that were paid.", b, 760), legend


def fig_ledger():
    n = 20.6916 * 10
    rows = [("Progress records", 1335.5 / n, "f-s", "+{:.2f}"), ("Coins (+0.1 each)", 12.3 / n, "f-s", "+{:.2f}"), ("Stars (+20 each)", 0.0, "f-s", "{:.0f}"),
            ("Deaths (−1 each)", -61 / n, "f-g", "−{:.2f}")]
    W, Z, K = 1000, 300, 98
    b = [f'<path d="M{Z} 14V{30 + 34 * len(rows) + 30}" class="axis"/>']
    for i, (lab, val, cls, fmt) in enumerate(rows):
        yy = 26 + i * 34
        b.append(T(Z - 14 - (abs(val) * K if val < 0 else 0), yy + 15, lab, "ts", "end"))
        if val > 0:
            b.append(f'<rect x="{Z}" y="{yy}" width="{val * K:.1f}" height="20" rx="2" class="{cls}"/>')
            b.append(T(Z + val * K + 8, yy + 15, fmt.format(val), "mono"))
        elif val < 0:
            b.append(f'<rect x="{Z + val * K:.1f}" y="{yy}" width="{-val * K:.1f}" height="20" rx="2" class="{cls}"/>')
            b.append(T(Z + 8, yy + 15, fmt.format(-val), "mono"))
        else:
            b.append(T(Z + 8, yy + 15, "0, never happened", "mono tm"))
    yy = 26 + len(rows) * 34
    b.append(T(Z - 14, yy + 15, "Pain (5.5 wedges)", "ts", "end"))
    b.append(T(Z + 8, yy + 15, "not paid: read only by the 3-s credit (×10) and the danger head", "ts tm"))
    return svg(W, yy + 34, "Pay per body per 6-minute session in L3: progress records +6.45, coins +0.06, stars 0, deaths −0.29; pain unpaid.", b, 700)


def fig_credit():
    c = S["credit"]
    off = np.array(c["offsets"]) / 10
    W, H = 1000, 290
    b = []

    def panel(x0, x1, lo, hi, key, title, ticks):
        y0, y1 = 54, 254
        xx = lambda s: x0 + (s + 30) / 35 * (x1 - x0)
        yy = lambda v: y0 + (hi - v) / (hi - lo) * (y1 - y0)
        b.append(T(x0, 38, title, "tsb"))
        for v in ticks:
            b.append(f'<path d="M{x0} {yy(v):.1f}H{x1}" class="grid"/>')
            b.append(T(x0 - 6, yy(v) + 4, f"{v:g}", "mono tm", "end"))
        for s in (-30, -20, -10, 0):
            b.append(T(xx(s), y1 + 18, f"{s} s" if s else "event", "mono tm", "middle"))
        b.append(f'<path d="M{xx(0):.1f} {y0}V{y1}" class="ln ln-m dash"/>')
        for kind, cls, name in (("pos", "ln-e", "before a payment"), ("death", "ln-g", "before a death")):
            vals = c[kind][key]
            pts = " ".join(f"{xx(s):.1f},{yy(v):.1f}" for s, v in zip(off, vals) if v is not None and -30 <= s <= 5)
            b.append(f'<polyline points="{pts}" class="ln {cls}" style="stroke-width:2.2px;stroke-linejoin:round"/>')
    for i, (cls, lab) in enumerate((("ln-e", "before a payment (6,133 events)"), ("ln-g", "before a death (68 events)"))):
        lx = 56 + i * 250
        b.append(f'<path d="M{lx} 16H{lx + 22}" class="ln {cls}" style="stroke-width:3px"/>')
        b.append(T(lx + 28, 20, lab, "ts"))
    panel(56, 470, -1.0, 1.4, "v_ext", "Critic's value of the moment", (-1, -0.5, 0, 0.5, 1))
    panel(570, 984, 0.0, 0.5, "sil_w", "Self-imitation weight of the moment's press", (0, 0.1, 0.2, 0.3, 0.4, 0.5))
    return svg(W, H, "Critic value and self-imitation weight around 6,133 payments and 68 deaths: the value falls to about -0.8 a few seconds before deaths and stays flat before payments; imitation weight is about 0.4 before payments and zero before deaths.", b, 760)


def fig_reach():
    W, H = 1000, 268
    x = lambda s: 64 + (s + 40) / 50 * 900
    A = 214
    b = []
    b.append(f'<rect x="{x(-13):.1f}" y="52" width="{x(-10) - x(-13):.1f}" height="{A - 52}" class="t-s"/>')
    pts = []
    for i in range(0, 401):
        s = -40 + i * 0.1
        g = 0.997 ** (10 * -s)
        pts.append(f"{x(s):.1f},{A - 132 * g:.1f}")
    area = f"{x(-40):.1f},{A} " + " ".join(pts) + f" {x(0):.1f},{A}"
    b.append(f'<polygon points="{area}" class="t-e"/>')
    b.append(f'<polyline points="{" ".join(pts)}" class="ln ln-e" style="stroke-width:2.4px"/>')
    b.append(f'<path d="M64 {A}H{x(10):.1f}" class="axis"/>')
    for s in (-40, -30, -20, -10, 0, 5, 10):
        b.append(f'<path d="M{x(s):.1f} {A}V{A + 5}" class="axis"/>')
        b.append(T(x(s), A + 19, f"{s} s" if s else "0", "mono tm", "middle"))
    b.append(f'<path d="M{x(-10):.1f} {A}V40" class="ln ln-s dash"/>')
    b.append(T(x(-10) - 6, 34, "Mario reaches a new place: the sense rises", "ts c-s", "end"))
    b.append(f'<path d="M{x(0):.1f} {A}V{A - 132}" class="ln ln-s" style="stroke-width:4px"/>')
    b.append(f'<circle cx="{x(0):.1f}" cy="{A - 132}" r="5" class="f-s"/>')
    b.append(T(x(0) + 10, 62, "20-s median beats the session", "ts c-s"))
    b.append(T(x(0) + 10, 78, "record: payment written here", "ts c-s"))
    b.append(T(x(-13) - 8, 70, "3-s credit:", "tsb", "end"))
    b.append(T(x(-13) - 8, 86, "presses in the shaded", "ts", "end"))
    b.append(T(x(-13) - 8, 101, "band see the rise", "ts", "end"))
    b.append(T(x(-39.5), 60, "the payment's share in the exact return G", "ts c-e"))
    b.append(T(x(-39.5), 76, "of an earlier tick: 0.997 per tick back", "ts c-e"))
    b.append(T(x(-20), A - 132 * 0.997 ** 200 - 10, "0.55 at 20 s", "mono c-e", "middle"))
    b.append(T(x(-30), A - 132 * 0.997 ** 300 - 10, "0.41 at 30 s", "mono c-e", "middle"))
    ia, ib = x(-36), x(-34.5)
    b.append(f'<path d="M{ia:.1f} {A + 34}V{A + 40}H{ib:.1f}V{A + 34}" class="ln ln-a"/>')
    b.append(T(ib + 8, A + 41, "imagination's reach from any moment: 1.5 s", "ts c-a"))
    return svg(W, H, "Credit in time: a payment written about 10 seconds after the sense rises reaches earlier ticks through the exact return, decaying 0.3 percent per tick; the 3-second credit covers the presses just before the rise; imagination reaches 1.5 seconds.", b, 760)


def bars(spec, W=1000):
    b, y = [], 8
    X0, X1 = 230, 972
    for title, note, segs in spec:
        b.append(T(12, y + 30, title, "tsb"))
        b.append(T(12, y + 47, note, "ts tm"))
        pos = sum(max(0.0, v) for _, v, _ in segs)
        x = X0
        for name, v, cls in segs:
            if v <= 0:
                continue
            w = v / pos * (X1 - X0)
            b.append(f'<rect x="{x:.1f}" y="{y + 18}" width="{max(w, 1.5):.1f}" height="28" class="{cls}"/>')
            if w > 64:
                b.append(T(x + 8, y + 37, f"{v * 100:.0f}%", "on-dark"))
            x += w
        lx, ly = X0, y + 66
        for name, v, cls in segs:
            pct = v * 100
            num = f"{abs(pct):.1f}" if abs(pct) >= 0.1 else f"{abs(pct):.2f}"
            item = f"{name} {'−' if pct < 0 and float(num) > 0 else ''}{num}%"
            wd = 22 + 6.3 * len(item)
            if lx + wd > X1:
                lx, ly = X0, ly + 19
            b.append(f'<rect x="{lx:.1f}" y="{ly - 10}" width="10" height="10" rx="2" class="{cls}"/>')
            b.append(T(lx + 15, ly, item, "ts"))
            lx += wd + 14
        y = ly + 24
    return b, y


def fig_pull():
    g = S["grads"]["groups"]
    a, c, w = g["actor"]["adam_proj"], g["critic"]["adam_proj"], g["wm"]["adam_proj"]
    spec = [("Actor", "what changes which pad it presses",
             [("Self-imitation", a["sil"], "f-e"), ("3-s credit", a["actor_pawr"], "f-s"), ("Imagination", a["actor_ext"], "f-a"),
              ("Hindsight goals", a["actor_goal"], "f-m"), ("Curiosity", a["actor_int"], "f-m"), ("Entropy", a["actor_ent"], "f-m")]),
            ("Critic", "what its value predictions learn from",
             [("Exact returns, outcome head", c["outcome_mc"], "f-e"), ("Exact returns, critic", c["critic_mc"], "f-p"),
              ("Imagined returns", c["critic_ext_ret"] + c["critic_int_ret"] + c["critic_goal_ret"], "f-a"),
              ("Slow-copy anchor", c["critic_ext_slow"] + c["critic_int_slow"] + c["critic_goal_slow"], "f-m")]),
            ("World model", "what shapes the state",
             [("Rebuild DINOv3 tokens", w["rec"], "f-p"), ("Dynamics KL", w["dyn"], "f-a"), ("Reach head", w["reach"], "f-m"),
              ("Reward prediction", w["rew"], "f-s"), ("Action contrast", w["contrast"], "f-g"), ("Representation KL", w["rep"], "f-m")])]
    b, H = bars(spec)
    return svg(1000, H, "Measured shares of each update: actor 69 percent self-imitation, 26 percent 3-second credit, 5 percent imagination; critic 78 percent exact returns; world model 53 percent token reconstruction, 23 percent dynamics, 7 percent reward prediction.", b, 760)


def fig_update():
    segs = [("World model forward", 29.3, "f-a", 0.55), ("Action contrast", 13.7, "f-a", 0.78), ("World model backward + step", 66.3, "f-a", 1.0),
            ("Imagination + head forwards", 43.5, "f-e", 0.6), ("Actor + critic backward", 12.0, "f-e", 1.0), ("Small heads", 6.2, "f-s", 1.0),
            ("Not split", 15.1, "f-m", 0.35)]
    W, X0, X1 = 1000, 12, 988
    tot = sum(s[1] for s in segs)
    b, x = [], X0
    for name, ms, cls, op in segs:
        w = ms / tot * (X1 - X0)
        b.append(f'<rect x="{x:.1f}" y="30" width="{w:.1f}" height="34" class="{cls}" fill-opacity="{op}"/>')
        if w > 44:
            b.append(T(x + w / 2, 52, f"{ms:.0f}", "mono halo", "middle"))
        x += w
    b.append(T(X0, 20, f"one update = {tot:.0f} ms (milliseconds per segment)", "ts tm"))
    lx, ly = X0, 92
    for name, ms, cls, op in segs:
        item = f"{name} {ms:.1f}"
        wd = 22 + 6.3 * len(item)
        if lx + wd > X1:
            lx, ly = X0, ly + 20
        b.append(f'<rect x="{lx}" y="{ly - 10}" width="10" height="10" rx="2" class="{cls}" fill-opacity="{op}"/>')
        b.append(T(lx + 15, ly, item, "ts"))
        lx += wd + 16
    sy = ly + 34
    sw = 32.3 / tot * (X1 - X0)
    b.append(f'<rect x="{X0}" y="{sy}" width="{sw:.1f}" height="18" class="f-s" fill-opacity="0.55"/>')
    b.append(f'<rect x="{X0}" y="{sy}" width="{20.9 / tot * (X1 - X0):.1f}" height="18" class="f-a" fill-opacity="0.55"/>')
    b.append(T(X0 + sw + 10, sy + 14, "every 4th update, the progress sense: 32 ms, of which 21 ms re-run the world model on 128 windows without gradient", "ts"))
    return svg(W, sy + 30, "Breakdown of one 186 ms learner update: world model forward 29, action contrast 14, world model backward 66, imagination and head forwards 44, actor and critic backward 12, small heads 6, unsplit 15 milliseconds.", b, 760)


def fig_params():
    from couch.agent.squirrel import Squirrel
    ag = Squirrel(1, "cpu", learn=False)
    cnt = {}
    for k, v in ag.named_parameters():
        cnt[k.split(".")[0]] = cnt.get(k.split(".")[0], 0) + v.numel()
    for k, v in ag.named_buffers():
        pass
    names = {"ens": ("Curiosity ensemble", "bp"), "dec": ("Decoder", "bp"), "rssm": ("RSSM", "bp"), "critic": ("Critic", "bp"), "slow": ("Critic slow copy", "ema"),
             "reach": ("Reach head", "bp"), "actor": ("Actor", "bp"), "actor_slow": ("Actor slow copy", "ema"), "health": ("Health head", "frozen"),
             "rew": ("Reward head", "bp"), "outcome": ("Outcome head", "bp"), "pot": ("Credit baseline", "bp"), "enc": ("Encoder", "bp"),
             "ps": ("Progress sense", "bp"), "danger": ("Danger head", "bp"), "keep": ("Keep head (L4 option)", "bp")}
    items = sorted(((names[k][0], v / 1e6, names[k][1]) for k, v in cnt.items() if k in names), key=lambda r: -r[1])
    total = sum(v for _, v, _ in items)
    W, L, X0, X1, rh = 1000, 210, 222, 900, 22
    b = []
    for i, (lab, m, kind) in enumerate(items):
        y = 16 + i * rh
        b.append(T(L, y + 13, lab, "ts", "end"))
        w = m / items[0][1] * (X1 - X0)
        cls = {"bp": "f-a", "ema": "f-r", "frozen": "f-p"}[kind]
        op = {"bp": 1.0, "ema": 0.6, "frozen": 0.7}[kind]
        b.append(f'<rect x="{X0}" y="{y + 2}" width="{max(w, 2):.1f}" height="15" rx="2" class="{cls}" fill-opacity="{op}"/>')
        b.append(T(X0 + w + 8, y + 14, f"{m:.2f} M" + (" · EMA copy" if kind == "ema" else " · frozen in play" if kind == "frozen" else ""), "mono tm"))
    y = 16 + len(items) * rh + 14
    b.append(T(L, y, f"total {total:.1f} M", "tsb", "end"))
    b.append(T(X0, y, "plus DINOv3 ViT-B/16: 85.7 M, frozen, outside this model", "ts tm"))
    return svg(W, y + 14, f"Weights per module, {total:.1f} million in total; the curiosity ensemble is the largest at 12.7 million.", b, 700), total


def fig_history():
    rows = [("27–28 Oct", "Offline birth: sleep, exact, optimism", 10000, 0.0, "", "off"),
            ("28 Oct", "Q3-squirrel-clone (4,000 offline)", 7597, 14.6, "", "mix"),
            ("28 Oct", "Q3-squirrel-practice3", 17791, 75.2, "", "mix"),
            ("28 Oct", "Q3-squirrel-practice4", 19854, 86.8, "", "mix"),
            ("28 Oct", "Q3-squirrel-practice5", 23091, 102.4, "★ R177", "mix"),
            ("30 Oct", "Q3-onelearner", 22023, 89.3, "", "live"),
            ("30 Oct", "Q3-upgrade", 13206, 53.1, "", "live"),
            ("30 Oct", "Q3-review2 (Terra reviews)", 13312, 52.9, "★ R237", "live"),
            ("30 Oct", "Q4-C1", 40383, 155.7, "★ R241", "live"),
            ("31 Oct", "Q4-pay", 13530, 51.4, "★ R262", "live"),
            ("31 Oct", "L3-upgrade", 4606, 20.7, "R300", "live")]
    W, rh, top = 1000, 26, 40
    L1, B0, B1, C0, C1 = 300, 312, 520, 700, 930
    b = [T(B0, 22, "updates gained", "mono tm"), T(C0, 22, "live body-hours", "mono tm")]
    cum = 0
    for i, (d, name, up, bh, tag, kind) in enumerate(rows):
        y = top + i * rh
        cum += up
        b.append(T(12, y + 15, d, "mono tm"))
        b.append(T(L1, y + 15, name, "ts", "end"))
        w = up / 41000 * (B1 - B0)
        cls = {"off": "f-m", "mix": "f-e", "live": "f-a"}[kind]
        op = {"off": 0.6, "mix": 0.7, "live": 1.0}[kind]
        b.append(f'<rect x="{B0}" y="{y + 4}" width="{w:.1f}" height="15" rx="2" class="{cls}" fill-opacity="{op}"/>')
        b.append(T(B0 + w + 6, y + 15, f"{up:,} → {cum:,}", "mono tm"))
        if bh:
            ww = bh / 160 * (C1 - C0)
            b.append(f'<rect x="{C0}" y="{y + 4}" width="{ww:.1f}" height="15" rx="2" class="f-e"/>')
            b.append(T(C0 + ww + 6, y + 15, f"{bh:g}", "mono tm"))
        else:
            b.append(T(C0, y + 15, "740 h of older agents' stored play", "ts tm"))
        if tag:
            b.append(T(988, y + 15, tag, "mono c-p", "end"))
    y = top + len(rows) * rh + 18
    for cls, op, lab, x in (("f-m", 0.6, "offline", B0), ("f-e", 0.7, "live, half of each batch from the old store", B0 + 90), ("f-a", 1.0, "live, own replay only", B0 + 390)):
        b.append(f'<rect x="{x}" y="{y - 10}" width="10" height="10" rx="2" class="{cls}" fill-opacity="{op}"/>')
        b.append(T(x + 15, y, lab, "ts"))
    assert cum == 185393, cum
    return svg(W, y + 12, "Lineage of the current weights: 185,393 updates from an offline birth on 27 October through ten live runs, about 700 live body-hours.", b, 760)


def zones():
    z = S["zones"]
    order = [("grounds", "Castle grounds"), ("castle", "Inside the castle"), ("transition", "Fades, painting jump, star select"),
             ("course_entry", "Dropping into Bob-omb Battlefield"), ("course_low", "Battlefield, over 5,000 from the summit"),
             ("base", "Mountain base, height under 1,000"), ("foot", "Mountain foot, 1,000–1,450"), ("slope", "White slope, 1,450–1,600"), ("climb", "Climbing, above 1,600")]
    n = {k: z[k]["n"] for k, _ in order}
    tot = sum(n.values())
    pay = {k: z[k]["pay_pos_per_1k"] for k, _ in order}
    paysum = sum(pay[k] * n[k] / 1000 for k, _ in order)
    mount = sum(pay[k] * n[k] / 1000 for k in ("base", "foot", "slope", "climb"))
    mx_share = max(n.values()) / tot
    mx_pay = max(pay.values())
    mx_v = max(z[k]["v_ext"] for k, _ in order)
    mx_ps = max(abs(z[k]["ps"]) for k, _ in order)
    out = ['<table class="tbl" style="min-width:860px"><thead><tr><th>Zone, in route order</th><th class="num">Ticks</th><th>Share of play</th><th>Pay per 1,000 ticks</th><th>Critic\'s value</th><th>Progress sense</th></tr></thead><tbody>']
    for k, lab in order:
        sh = n[k] / tot
        ps = z[k]["ps"]
        neg = f'<i style="width:{abs(ps) / mx_ps * 100:.0f}%"></i>' if ps < 0 else ""
        pos = f'<i style="width:{abs(ps) / mx_ps * 100:.0f}%"></i>' if ps > 0 else ""
        out.append(f"<tr><td>{escape(lab)}</td><td class=\"num\">{n[k]:,}</td>"
                   f'<td><div class="bar"><span class="track"><i class="e" style="width:{max(sh / mx_share * 100, 0.8):.1f}%"></i></span><b>{(f"{sh * 100:.1f}" if sh >= 0.001 else f"{sh * 100:.2f}")}%</b></div></td>'
                   f'<td><div class="bar"><span class="track"><i class="s" style="width:{max(pay[k] / mx_pay * 100, 0.8 if pay[k] else 0):.1f}%"></i></span><b>{pay[k]:.2f}</b></div></td>'
                   f'<td><div class="bar"><span class="track"><i class="a" style="width:{max(z[k]["v_ext"] / mx_v * 100, 0.8):.1f}%"></i></span><b>{z[k]["v_ext"]:.2f}</b></div></td>'
                   f'<td><div class="bar" style="grid-template-columns:1fr auto"><span class="div"><span class="neg" style="display:block;width:100%">{neg.replace("<i ", "<i class=p ")}</span><span class="pos" style="display:block;width:100%">{pos}</span></span><b>{("+" if ps > 0 else "−")}{abs(ps):.2f}</b></div></td></tr>')
    out.append("</tbody></table>")
    return "".join(out), paysum, mount


def main():
    tpl = (SP / "template.html").read_text()
    life, legend = fig_life()
    params, total = fig_params()
    zt, paysum, mount = zones()
    print("zone pay total", round(paysum, 1), "mountain share", round(100 * mount / paysum, 2), "params", round(total, 2))
    fill = {"{{FIG_CLOCK}}": fig_clock(), "{{FIG_LIFE}}": life, "{{LIFE_LEGEND}}": legend, "{{FIG_LEDGER}}": fig_ledger(), "{{FIG_CREDIT}}": fig_credit(),
            "{{FIG_REACH}}": fig_reach(), "{{FIG_PULL}}": fig_pull(), "{{FIG_UPDATE}}": fig_update(), "{{FIG_PARAMS}}": params, "{{FIG_HISTORY}}": fig_history(), "{{ZONES}}": zt}
    for k, v in fill.items():
        assert k in tpl, k
        tpl = tpl.replace(k, v)
    assert "{{" not in tpl
    (SP / "how-squirrel-learns.html").write_text(tpl)
    if "--png" in sys.argv:
        render()


def render():
    import re
    import subprocess

    from PIL import Image
    page = (SP / "how-squirrel-learns.html").read_text()
    head = page[:page.index("</style>") + len("</style>")]
    parts = [("00-overview", page[page.index("<header>"):page.index("</nav>") + len("</nav>")])]
    names = {"loop": "01-loop", "clocks": "02-clocks", "tick": "03-tick", "pay": "04-pay", "losses": "05-losses", "improve": "06-improve", "pull": "07-pull",
             "priors": "08-priors", "compute": "09-compute", "history": "10-history", "reading": "11-reading"}
    parts += [(names[m.group(1)], m.group(0)) for m in re.finditer(r'<section id="([a-z]+)">.*?</section>', page, re.S)]
    work = Path.home() / "snap/firefox/common/squirrel-fig"
    (work / "prof").mkdir(parents=True, exist_ok=True)
    (SP / "figures").mkdir(exist_ok=True)
    for name, body in parts:
        (work / f"{name}.html").write_text('<!doctype html><html><head><meta charset="utf-8">' + head + '</head><body><div class="page">' + body + "</div></body></html>")
        png = work / f"{name}.png"
        subprocess.run(["firefox", "--headless", "--no-remote", "--profile", str(work / "prof"), "--window-size=1240,4200", "--screenshot", str(png), f"file://{work / name}.html"],
                       check=True, capture_output=True, timeout=180)
        im = Image.open(png).convert("RGB")
        a = np.asarray(im).astype(int)
        rows = np.flatnonzero((np.abs(a - a[-1, 0]).sum(2) > 24).any(1))
        im.crop((0, 0, im.width, min(im.height, int(rows.max()) + 36))).quantize(256).save(SP / "figures" / f"{name}.png", optimize=True)
        print(name, im.size, int(rows.max()))
    print("firefox work folder, safe to remove:", work)


main()
