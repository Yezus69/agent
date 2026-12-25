"""Does having lived in more games make the next one easier? A small net (no language model) reads its notebook of this game (look x act -> what came of it) and says what will come of a thing it has not tried yet.
python learn.py FOLDER_WITH_THE_BOOKS SHEETS EXAM_HOUSE [SEED]
EXAM_HOUSE: the games that only this house wrote down are the exam, and the brain lives only in games the other two houses wrote; all: 60 games drawn by lot are the exam. No series is on both sides (words.series). SHEETS: folder with the exam on Mario and Elden Ring.
Arms: 10, 30, 100, 300, all games at equal practice; and all games with their looks renamed at random every time ("no habits": only the notebook can help). Pages in the notebook: 0 = first sight, 4, 12.
Beside it, without any practice: the most frequent answer for the act, and the page that looks most alike."""
import glob, json, os, random, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import words
FOLD, SHEETS, HOUSE = sys.argv[1:4]; SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 0; STEPS = int(os.environ.get("STEPS", 1500)); D = "cuda"
LR, DROP, PD = (float(os.environ.get(k, v)) for k, v in (("LR", 3e-4), ("DROP", .3), ("PD", .25)))
torch.manual_seed(SEED); rnd = random.Random(SEED); torch.set_num_threads(2)
NL, NA, NE = len(words.LOOK), len(words.ACT), len(words.END); MAXP = 96
BAN = ("mario", "luigi", "yoshi", "wario", "toad", "peach", "bowser", "donkey kong", "smash bros", "giana", "supertux", "elden ring", "fortnite")
def load(house):
    G = {}
    for f in sorted(glob.glob(f"{FOLD}/{house}-*/answer.md")):
        for name, pages in words.read(open(f).read())[0]:
            n = words.plain(name)
            if len({p[0] for p in pages}) >= 5 and not any(b in n for b in BAN): G.setdefault(n, []).append(pages)   # several authors may have written down the same game
    return G
own = {h: load(h) for h in ("claude", "codex", "gemini")}
if HOUSE in own: exam = {n: p[0] for n, p in own[HOUSE].items() if not any(n in own[h] for h in own if h != HOUSE)}; pool = {n: sum((own[h].get(n, []) for h in own if h != HOUSE), []) for g in own if g != HOUSE for n in own[g]}   # exam: games only this house wrote down
else:                                                                        # nobody's: sixty games drawn by lot are the exam, the brain may live in all others
    pool = {n: sum((own[h].get(n, []) for h in own), []) for g in own for n in own[g]}; exam = {n: pool.pop(n)[0] for n in rnd.sample(sorted(pool), 60)}
exam = {n: exam[n] for n in rnd.sample(sorted(exam), min(100, len(exam)))}; mark = set().union(*map(words.series, exam)); pool = {n: p for n, p in pool.items() if not words.series(n) & mark}   # no series on both sides
names = sorted(pool); rnd.shuffle(names); val, names = names[:40], names[40:]; LAST = int(os.environ.get("KS", "0").split(",")[-1]) or len(names)
def tens(games):
    L = torch.zeros(len(games), MAXP, NL); A = torch.zeros(len(games), MAXP, dtype=torch.long); E = A.clone(); T = A.clone() - 1; n = torch.zeros(len(games), dtype=torch.long)
    for i, pages in enumerate(games):
        pages = pages[:MAXP]; ids = {}
        for j, (l, a, e) in enumerate(pages):
            L[i, j, [words.LOOK.index(w) for w in l]] = 1; A[i, j] = words.ACT.index(a); E[i, j] = words.END.index(e); T[i, j] = ids.setdefault(l, len(ids))
        n[i] = len(pages)
    return [x.to(D) for x in (L, A, E, T, n)]
class Net(nn.Module):
    def __init__(s, d=192, l=4):
        super().__init__(); s.l = nn.Linear(NL, d); s.s = nn.Linear(3, d); s.a = nn.Embedding(NA, d); s.e = nn.Embedding(NE + 1, d)
        s.f = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 6, 3 * d, PD, "gelu", batch_first=True, norm_first=True), l, enable_nested_tensor=False); s.o = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, NE))
    def forward(s, L, A, E, no):   # the last row is the question: its end is unknown
        both = (L[:, :1] * L).sum(-1); any_ = (L[:, :1] + L).clamp(max=1).sum(-1).clamp(min=1)   # built in: how much each page looks like the question, and whether the act is the same
        like = torch.stack([both / any_, both / 5, (A == A[:, :1]).float()], -1); like[:, 0] = 0
        return s.o(s.f(s.l(L) + s.s(like) + s.a(A) + s.e(E), src_key_padding_mask=no)[:, 0])
def ask(X, b, k, rename=False, drop=0., foreign=False, gen=None, blur=False):
    """b questions: a game, a page of it as the question, k (or 0..20) pages of OTHER things of this game (foreign: of another game) in the notebook"""
    L, A, E, T, n = X; g = torch.randint(len(n), (b,), device=D, generator=gen); I = torch.arange(b, device=D)
    u = torch.rand(b, MAXP, device=D, generator=gen); u = u.masked_fill(torch.arange(MAXP, device=D)[None] >= n[g][:, None], 9.); q = u.argmin(1)
    h = torch.randint(len(n), (b,), device=D, generator=gen) if foreign else g
    v = torch.rand(b, MAXP, device=D, generator=gen); bad = torch.arange(MAXP, device=D)[None] >= n[h][:, None]
    if not foreign: bad = bad | (T[g] == T[g, q][:, None])
    v = v.masked_fill(bad, 9.); K = 20; o = v.argsort(1)[:, :K]; kk = torch.randint(0, K + 1, (b, 1), device=D, generator=gen) if k is None else torch.full((b, 1), k, device=D)
    no = (torch.arange(K, device=D)[None] >= kk) | (v.gather(1, o) > 8)
    LL = torch.cat([L[g, q][:, None], L[h].gather(1, o[..., None].expand(-1, -1, NL))], 1)
    if rename: LL = LL.gather(2, torch.rand(b, NL, device=D, generator=gen).argsort(1)[:, None].expand(-1, K + 1, -1))
    if drop: LL = LL * (torch.rand_like(LL) > drop)
    if blur: LL = ((LL * (torch.rand(LL.shape, device=D, generator=gen) > .5) + (torch.rand(LL.shape, device=D, generator=gen) < .01)) > 0).float()   # bad eyes: half of the words missing, one or two wrong ones
    AA = torch.cat([A[g, q][:, None], A[h].gather(1, o)], 1); EE = torch.cat([torch.full((b, 1), NE, device=D), E[h].gather(1, o)], 1)
    return LL, AA, EE, torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=D), no], 1), E[g, q], g
@torch.no_grad()
def score(f, X, k, rename=False, foreign=False, n=16384, blur=False):
    gen = torch.Generator(D).manual_seed(5); L, A, E, no, y, g = ask(X, n, k, rename, foreign=foreign, gen=gen, blur=blur); ok = (f(L, A, E, no).argmax(1) == y).float()
    if len(X[4]) < 9: g = g * 1000 + (L[:, 0] * (torch.arange(NL, device=D) + 1.) ** 2).sum(-1).long() % 997   # few sheets: the error is over their things
    g = g.unique(return_inverse=True)[1]; c = torch.bincount(g).float(); m = torch.zeros(len(c), device=D).index_add_(0, g, ok) / c
    return round(ok.mean().item(), 3), round((m.std() / max(1, len(m)) ** .5).item(), 3)
EXAM = tens(list(exam.values())); VAL = tens([p for n in val for p in pool[n]]); SH = {}
for f in sorted(glob.glob(f"{SHEETS}/*/answer.md")):
    for name, pages in words.read(open(f).read())[0]: SH.setdefault("mario" if "mario" in name.lower() else "elden", []).append(pages)
SH = {k: tens(v) for k, v in SH.items()}
print(json.dumps(dict(exam_house=HOUSE, seed=SEED, exam_games=len(exam), practice_games=len(names), books=sum(len(pool[n]) for n in names), pages=sum(len(p) for n in names for p in pool[n]), sheets={k: v[4].tolist() for k, v in SH.items()})), flush=True)
every = tens([p for n in names for p in pool[n]]); cnt = torch.zeros(NA, NE, device=D)
ok = torch.arange(MAXP, device=D)[None] < every[4][:, None]; cnt.index_put_((every[1][ok], every[2][ok]), torch.ones(int(ok.sum()), device=D), accumulate=True)
def usual(L, A, E, no): return cnt[A[:, 0]] / cnt[A[:, 0]].sum(1, keepdim=True)
def alike(L, A, E, no):       # born with a notebook, never practised: the page that looks most alike, the same act first
    s = (L[:, :1] * L[:, 1:]).sum(-1) / (L[:, :1] + L[:, 1:]).clamp(max=1).sum(-1).clamp(min=1) + (A[:, 1:] == A[:, :1]) * 1. - 9. * no[:, 1:]
    return F.one_hot(torch.where(no[:, 1:].all(1), 0, E[:, 1:].gather(1, s.argmax(1, keepdim=True))[:, 0]).clamp(max=NE - 1), NE).float()
def row(name, f, rename=False, **kw):
    r = dict(arm=name, **kw)
    for t, X in dict(exam=EXAM, **SH).items(): r[t] = [score(f, X, k, rename) for k in (0, 4, 12)]
    r["foreign_notebook"] = score(f, EXAM, 12, rename, foreign=True)[0]; r["mario_bad_eyes"] = [score(f, SH["mario"], k, rename, blur=True) for k in (0, 4, 12)]; r.update(exam_house=HOUSE, seed=SEED); print(json.dumps(r), flush=True); return r
row("most frequent answer for the act", usual); row("page that looks most alike, no practice", alike)
def thin(K, pages):
    """K games with together not more than so many pages: one author each, whole things of it drawn by lot"""
    out, r = [], random.Random(SEED)
    for n in names[:K]:
        p = r.choice(pool[n]); L = sorted({q[0] for q in p}); r.shuffle(L); t = []
        for l in L:
            if len(t) < pages / K: t += [q for q in p if q[0] == l]
        out.append(t)
    return out
def train(K, rename=False, pages=None):
    torch.manual_seed(SEED); X = tens(thin(K, pages) if pages else [p for n in names[:K] for p in pool[n]]); net = Net().to(D); opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=.05); best, keep, at, t0 = 9, None, 0, time.time()
    for i in range(STEPS):
        for gr in opt.param_groups: gr["lr"] = LR * min(1, i / 100) * (1 - i / STEPS)
        L, A, E, no, y, _ = ask(X, 512, None, rename, drop=DROP)
        with torch.autocast("cuda", torch.bfloat16): loss = F.cross_entropy(net(L, A, E, no).float(), y)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        if i % 100 == 99:   # the best moment is chosen on 40 games of its own two houses that nobody practises
            net.eval()
            with torch.no_grad(): L, A, E, no, y, _ = ask(VAL, 8192, None, rename, gen=torch.Generator(D).manual_seed(3)); v = F.cross_entropy(net(L, A, E, no), y).item()
            if v < best: best, at, keep = v, i + 1, {k: w.clone() for k, w in net.state_dict().items()}
            net.train()
    net.load_state_dict(keep); net.eval(); return row(f"{K} games" + (", looks renamed (no habits)" if rename else "") + (", no more pages than 100 games have" if pages else ""), net, rename, best_step=at, practised_pages=int(X[4].sum()), val_loss=round(best, 3), sec=round(time.time() - t0))
if os.environ.get("ONLY"): train(len(names)); sys.exit()
for K in [k for k in map(int, os.environ.get("KS", "10,30,100,300").split(",")) if k <= len(names)] + ([len(names)] if not os.environ.get("KS") else []): train(K)
train(min(LAST, len(names)), True)
train(min(LAST, len(names)), pages=sum(len(p) for n in names[:100] for p in pool[n]))
