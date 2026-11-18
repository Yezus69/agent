import argparse
import json
import math
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


WINDOW = 3000
GAP = 10
STILL = 12
DEATH = (0x300032C4, 0x300032C7, 0x00021311, 0x00021312, 0x00021313, 0x00021314, 0x00021315,
         0x00021316, 0x00021317, 0x00001928, 0x00001929, 0x0000192A, 0x0000192C, 0x00020467)


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2) + "\n")


def load(root, name):
    return np.load(root / (name + ".npy"), mmap_mode="r")


def capture(a):
    root = a.out / a.run.name
    root.mkdir(parents=True, exist_ok=True)
    for which in a.actors:
        dest = root / which
        if (dest / "capture.json").exists():
            continue
        src, = (a.pool or a.run / "tapes").glob(which + "-*")
        head = load(src, "head")
        tok = load(src, "tok")
        end = int(head[0])
        start, stop = max(1, end - len(tok) + 96), end - 400
        n = tok.shape[1]
        if stop - start <= WINDOW:
            raise ValueError("insufficient sealed ring history")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            dst = Path(tmp)
            shape = (stop - start, n)
            z = np.lib.format.open_memmap(dst / "pooled.npy", mode="w+", dtype=np.float16, shape=(*shape, 64))
            strip0 = WINDOW - 10
            s = np.lib.format.open_memmap(dst / "strip.npy", mode="w+", dtype=np.float16,
                                          shape=(shape[0] - strip0, n, 3, 20, 64))
            sources = {name: load(src, name) for name in ("vw", "pad", "lit", "lid")}
            fields = {k: np.lib.format.open_memmap(dst / (k + ".npy"), mode="w+", dtype=v.dtype,
                                                    shape=(shape[0], *v.shape[1:])) for k, v in sources.items()}
            for lo in range(start, stop, 16):
                ids = np.arange(lo, min(lo + 16, stop))
                raw = tok[ids % len(tok)]
                z[ids - start] = raw.mean(axis=(2, 3), dtype=np.float32)
                take = ids >= start + strip0
                if take.any():
                    r = raw[take, :, 1:13].reshape(-1, n, 3, 4, 20, 64)
                    s[ids[take] - start - strip0] = r.mean(3, dtype=np.float32)
                for k, v in sources.items():
                    fields[k][ids - start] = v[ids % len(v)]
                if int(head[0]) - len(tok) >= lo:
                    raise RuntimeError(f"{src} overtook capture at {lo}")
            lit = fields["lit"]
            lives = a.run / which / "lives.jsonl"
            if lives.exists():
                for line in lives.read_text().splitlines():
                    e = json.loads(line)
                    if e["why"] == "restart" and start <= e["end"] < stop:
                        lit[e["end"] - start, e["body"]] = False
            for v in (z, s, *fields.values()):
                v.flush()
            write_json(dst / "capture.json", dict(start=start, stop=stop, head=end, actor=which,
                                                    source=str(src.resolve()), run=str(a.run.resolve()), strip0=strip0))
            dst.rename(dest)
        print(which, start, stop, flush=True)


def pairs(root, bodies):
    x, pad, lit, lid = [load(root, k) for k in ("pooled", "pad", "lit", "lid")]
    ends = np.arange(GAP, len(x), GAP)
    rows = ends[:, None] - np.arange(GAP, -1, -1)
    mask = (lit[rows][:, :, bodies] & (lid[rows][:, :, bodies] == lid[ends][:, None, bodies])).all(1)
    mask &= (pad[rows[:, :-1]][:, :, bodies, 0] == STILL).all(1)
    diff = x[ends][:, bodies].astype(np.float64) - x[ends - GAP][:, bodies]
    return diff[mask]


def fit(a):
    root = a.out / a.run.name / a.actors[0]
    n = load(root, "lit").shape[1]
    train, cal = np.array_split(np.arange(n), 2)
    d = pairs(root, train)
    cov = np.cov(d.T, bias=True)
    p = len(cov)
    mu = np.trace(cov) / p
    alpha = np.mean(cov ** 2)
    shrink = min(1., (alpha + mu ** 2) / max(1.e-12, (len(d) + 1) * (alpha - mu ** 2 / p)))
    eig, basis = np.linalg.eigh((1-shrink) * cov + shrink * mu * np.eye(p))
    whiten = (basis / np.sqrt(eig.clip(min=1.e-12))).astype(np.float32)
    delta = pairs(root, cal)
    dist = np.linalg.norm(delta @ whiten, axis=1)
    if len(d) < 2 * p or len(dist) < 100:
        raise ValueError("too few neutral-stick controls")
    rad = float(np.sort(dist)[min(len(dist), math.ceil(.95 * (len(dist) + 1))) - 1])
    out = a.out / "metric.npz"
    if out.exists():
        raise FileExistsError(out)
    np.savez(out, whiten=whiten, radius=rad)
    write_json(a.out / "calibration.json", dict(fit=len(d), calibration=len(delta), shrink=shrink, radius=rad,
                                                fit_bodies=train.tolist(), calibration_bodies=cal.tolist(),
                                                neutral_distance_quantiles=np.quantile(dist, [.1,.5,.9,.95,.99]).tolist()))
    print(out, rad)


def search_fit(a):
    name, = a.actors
    root = a.out / a.run.name / name
    info = json.loads((root / "capture.json").read_text())
    files = sorted((a.history / name).glob("*.npz"))
    limits = [list(map(int, p.stem.split("-"))) for p in files]
    if any(x[1] != y[0] for x,y in zip(limits, limits[1:])):
        raise ValueError("noncontiguous captured history")
    start, stop = limits[0][0], limits[-1][1]
    ds = {k:[] for k in ("pooled","lit","lid")}
    for path in files:
        with np.load(path) as data:
            for k in ds:
                ds[k].append(data[k])
    pooled, lit, lid = [np.concatenate(ds[k]) for k in ds]
    source = Path(info["source"])
    pads, head = load(source,"pad"), int(load(source,"head")[0])
    if start < head-len(pads) or stop > head-400:
        raise ValueError("calibration pads outside sealed ring")
    pad = pads[np.arange(start,stop) % len(pads),:,0]
    for line in (a.run / name / "lives.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["why"] == "restart" and start <= e["end"] < stop:
            lit[e["end"]-start,e["body"]] = False
    whiten = np.load(a.out / "metric.npz")["whiten"]
    z = pooled.astype(np.float32) @ whiten
    z -= z[:WINDOW].mean(axis=(0,1), dtype=np.float64).astype(np.float32)
    norm = (z*z).sum(-1)
    bodies = np.array_split(np.arange(lit.shape[1]),2)[1]
    ends = np.arange(WINDOW, len(z), GAP)
    rows = ends[:,None] - np.arange(GAP,-1,-1)
    use = (lit[rows][:,:,bodies] & (lid[rows][:,:,bodies] == lid[ends][:,None,bodies])).all(1)
    use &= (pad[rows[:,:-1]][:,:,bodies] == STILL).all(1)
    ii,jj = np.where(use)
    ts, bs = ends[ii], bodies[jj]
    nearest = np.full(len(ts),np.inf,np.float32)
    for tick in np.unique(ts // 100):
        idx = np.flatnonzero(ts // 100 == tick)
        t,b = ts[idx],bs[idx]
        lo = t.min()-WINDOW+1
        mt, mb = np.where(lit[lo:t.max()])
        mt += lo
        for j in range(0,len(mt),4096):
            q,k = mt[j:j+4096],mb[j:j+4096]
            age = t[:,None]-q
            ok = (age>0) & (age<WINDOW) & ((b[:,None] != k)|(age>=GAP))
            dist = norm[t,b,None] + norm[q,k] - 2.0*(z[t,b] @ z[q,k].T)
            nearest[idx] = np.minimum(nearest[idx],np.where(ok,dist,np.inf).min(1))
    dist = np.sqrt(nearest.clip(min=0))
    if len(dist) < 100:
        raise ValueError("too few whole-bank controls")
    rad = float(np.sort(dist)[min(len(dist), math.ceil(.95*(len(dist)+1)))-1])
    center = pooled[:WINDOW,:bodies[0]].mean(axis=(0,1),dtype=np.float64).astype(np.float32)
    np.savez(a.out / "frontier.npz", center=center, whiten=whiten, radius=np.float32(rad))
    write_json(a.out / "search_metric.json",dict(radius=rad,n=len(dist),start=start,stop=stop,
               calibration_bodies=bodies.tolist(), quantiles=np.quantile(dist,[.1,.5,.9,.95,.99]).tolist()))
    print(rad,len(dist))


def seal(a):
    radius = json.loads((a.out / "search_metric.json").read_text())["radius"]
    for name in a.actors:
        root = a.out / a.run.name / name
        with np.load(root / "flags.npz") as f:
            d = {k:f[k] for k in f}
        d["pair_flag"], d["flag"] = d["flag"], d["distance"] > radius
        np.savez(root / "sealed.npz", **d)
        print(name, len(d["t"]), int(d["flag"].sum()), int(d["pair_flag"].sum()),flush=True)


def old_hits(views, x, y, ids, mask, old):
    for skip in (8, 1):
        active = np.flatnonzero(old < 3)
        if not len(active):
            break
        sel = np.arange(0, len(ids), 8) if skip == 8 else np.flatnonzero(np.arange(len(ids)) % 8 != 0)
        if not len(sel):
            continue
        sims = views[x[active], y[active]] @ views[ids[sel, 0], ids[sel, 1]].T
        old[active] += ((sims >= .748046875) & mask[active][:, sel]).sum(1)


def flag(a):
    with np.load(a.out / "metric.npz") as metric:
        whiten, radius = metric["whiten"], float(metric["radius"])
    for name in a.actors:
        root = a.out / a.run.name / name
        info = json.loads((root / "capture.json").read_text())
        lit, pooled, vw = [load(root, k) for k in ("lit", "pooled", "vw")]
        bits = vw.astype(np.float32).view(np.uint32)
        bits += 0x7fff + ((bits >> 16) & 1)
        bits &= 0xffff0000
        vw = bits.view(np.float32)
        z = pooled.astype(np.float32) @ whiten
        z -= z[:WINDOW].mean(axis=(0,1), dtype=np.float64).astype(np.float32)
        norm = (z * z).sum(-1)
        ts, bs = np.where(lit[WINDOW:])
        ts += WINDOW
        minimum = np.full(len(ts), np.inf, np.float32)
        count = np.zeros(len(ts), np.int32)
        for l in range(0, len(ts), 384):
            r = min(len(ts), l+384)
            t, b = ts[l:r], bs[l:r]
            lo = t.min() - WINDOW + 1
            mem = np.column_stack(np.where(lit[lo:t.max()+1]))
            mem[:,0] += lo
            for offset in range(0, len(mem), 2048):
                ids = mem[offset:offset+2048]
                mt, mb = ids.T
                age = t[:,None] - mt
                same = b[:,None] == mb
                newmask = (age > 0) & (age < WINDOW) & (~same | (age >= GAP))
                dist = norm[t,b,None] + norm[mt,mb] - 2.0 * (z[t,b] @ z[mt,mb].T)
                dist[~newmask] = np.inf
                minimum[l:r] = np.minimum(minimum[l:r], dist.min(1))
                oldmask = (age >= 0) & (age < WINDOW) & (~same | (age >= 300))
                old_hits(vw,t,b,ids,oldmask,count[l:r])
        minimum = np.sqrt(minimum.clip(min=0))
        np.savez(root / "flags.npz", t=ts+info["start"], b=bs, distance=minimum, flag=minimum > radius, old=count < 3)
        print(name, len(ts), int((minimum>radius).sum()), int((count<3).sum()),flush=True)


def telemetry(run, start, stop):
    blocks = []
    for p in sorted((run / "telem").glob("t*.npz")):
        lo = int(p.stem[1:])
        if lo >= stop or lo + 600 <= start:
            continue
        with np.load(p) as f:
            k = np.arange(max(lo,start), min(lo+len(f["level"]),stop))-lo
            if len(k):
                blocks.append((lo+k[0], {s:f[s][k] for s in ("level","pos","action")}))
    if not blocks or blocks[0][0] != start or sum(len(b["level"]) for _,b in blocks) != stop-start:
        raise ValueError(f"missing telemetry for {run} {start}:{stop}")
    return [np.concatenate([b[key] for _,b in blocks]) for key in ("level","pos","action")]


def known(level, pos, valid, ts, bs):
    result = np.zeros((len(ts),3), bool)
    for lv in np.unique(level[ts,bs]):
        q = np.flatnonzero((level[ts,bs] == lv) & valid[ts,bs])
        mem = np.column_stack(np.where((level == lv) & valid))
        tree = cKDTree(pos[tuple(mem.T)])
        for j in range(0,len(q),256):
            pending = q[j:j+256]
            k = 8
            while len(pending):
                k = min(k,len(mem))
                dist, ix = tree.query(pos[ts[pending],bs[pending]], k=np.arange(1,k+1), distance_upper_bound=100.000001)
                gap = ts[pending,None] - mem[np.minimum(ix,len(mem)-1),0]
                same = bs[pending,None] == mem[np.minimum(ix,len(mem)-1),1]
                allowed = (ix < len(mem)) & (gap > 0) & (gap < WINDOW) & (dist <= 100)
                for c, mask in enumerate((~same | (gap >= GAP), ~same | (gap >= 300), ~same)):
                    result[pending,c] |= (allowed & mask).any(1)
                if k == len(mem):
                    break
                pending = pending[(ix[:,-1]<len(mem)) & ~result[pending].all(1)]
                k *= 4
    return result.T


def pan(x,y):
    good = []
    for a in (x,y):
        u = a.astype(np.float32)
        u -= u.mean(axis=2, keepdims=True)
        u /= np.maximum(np.linalg.norm(u,axis=-1,keepdims=True),1.e-6)
        good.append(u)
    x,y = good
    shifts = np.arange(-4,5)
    corr = np.stack([(x[:,:,4:16] * y[:,:,4+s:16+s]).sum(-1).mean(2) for s in shifts], axis=-1)
    best = corr.mean(1).argmax(-1)
    br = np.arange(len(x))
    gain = corr.mean(1)[br,best] - corr.mean(1)[:,4]
    return ((corr.argmax(-1) == best[:,None]).sum(1) >= 2) & (best != 4) & (gain >= .10)


def grade(a):
    for name in a.actors:
        root = a.out / a.run.name / name
        info = json.loads((root / "capture.json").read_text())
        with np.load(root / "sealed.npz") as f:
            d = {k:f[k] for k in f}
        t, b = d["t"]-info["start"], d["b"]
        level,pos,act = telemetry(a.run/name, info["start"]-1, info["stop"]-1)
        lit, lid = load(root,"lit"), load(root,"lid")
        valid = (level > 0) & np.isfinite(pos).all(2) & np.any(pos != 0,axis=2)
        readable = valid[t,b]
        held, older, other = known(level,pos,valid & lit,t,b)
        pad, strips = load(root,"pad"), load(root,"strip")
        trail = t[:,None] - np.arange(GAP+1)
        stationary = valid[trail,b[:,None]].all(1) & (level[trail,b[:,None]] == level[t,b,None]).all(1)
        stationary &= (np.linalg.norm(pos[trail,b[:,None]]-pos[t,b,None],axis=2) <= 50).all(1)
        stationary &= lit[trail,b[:,None]].all(1) & (lid[trail,b[:,None]] == lid[t,b,None]).all(1)
        death = np.isin(act[t,b],DEATH)
        first_person = act[t,b] == 0x0C000227
        pressed = (pad[trail[:,1:],b[:,None],4:8] > 0).any(axis=(1,2))
        optical = np.zeros(len(t),bool)
        for lo in range(0,len(t),128):
            ix = slice(lo,lo+128)
            i,j = t[ix]-info["strip0"], b[ix]
            present = strips[i,j]
            optical[ix] = pan(strips[i-10,j],present) | pan(strips[i-5,j],present)
        np.savez(root / "scored.npz",**d,known_place=held,known_300=older,other_body_place=other,pose_valid=readable,
                 stationary=stationary,pan=optical,camera=optical & stationary & held & ~death,
                 death=death,first_person=first_person,camera_pad=pressed)
        print(name, len(t), int(d["flag"].sum()),flush=True)


def summarize(a):
    parts = []
    for i, name in enumerate(a.actors):
        root = a.out / a.run.name / name
        with np.load(root / "scored.npz") as f:
            z = {k:f[k] for k in f}
        z["actor"] = np.full(len(z["b"]), i)
        parts.append(z)
    d = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    n = max(int(z["b"].max()) for z in parts) + 1
    actor_body = d["actor"] * n + d["b"]
    known, death, valid = d["known_place"], d["death"], d["pose_valid"]
    camera = d["camera"]
    fields = dict(known=known, known_300=d["known_300"], other_body_place=d["other_body_place"],
                  stationary_known=d["stationary"] & known, optical_camera=camera,
                  death_known=death & known, all_death=death, camera_or_death=camera | (death & known),
                  firstperson_known=d["first_person"] & known, camera_pad_stationary=known & d["stationary"] & d["camera_pad"],
                  unreadable=~valid, physically_unseen=valid & ~known)
    rng = np.random.default_rng(18112026)
    draws = np.stack([rng.integers(n,size=(3000,n)) + i*n for i in range(len(parts))], axis=1).reshape(3000,-1)
    res = dict(eligible=len(known), actors=a.actors, intervals="receiver body bootstrap, 95%, stratified by actor; fixed actor banks",
               times={a.actors[i]:[int(p["t"].min()),int(p["t"].max())+1] for i,p in enumerate(parts)})
    for label in ("flag","old","pair_flag","all"):
        flag = np.ones(len(known),bool) if label=="all" else d[label]
        counts = {k:int((v & flag).sum()) for k,v in fields.items()}
        denom = np.bincount(actor_body,weights=flag,minlength=len(parts)*n)[draws].sum(1)
        uncertainty = {}
        for k in ("known","optical_camera","death_known","camera_or_death"):
            tot = np.bincount(actor_body,weights=flag & fields[k],minlength=len(parts)*n)[draws].sum(1)
            uncertainty[k] = np.quantile(tot[denom>0]/denom[denom>0],[.025,.975]).tolist() if (denom > 0).any() else None
        res[label] = dict(n=int(flag.sum()), bodies=len(np.unique(actor_body[flag])), counts=counts, ci95=uncertainty,
                          unseen_recall=counts["physically_unseen"]/max(1,int((valid & ~known).sum())))
    write_json(a.out / a.run.name / "summary.json",res)
    print(json.dumps(res))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("capture","fit","search-fit","flag","seal","grade","summarize"))
    cli.add_argument("--run",type=Path,required=True)
    cli.add_argument("--pool",type=Path)
    cli.add_argument("--history",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--actors",nargs="+",default=["A0","A1","A2"])
    args = cli.parse_args()
    {"capture":capture,"fit":fit,"search-fit":search_fit,"flag":flag,"seal":seal,"grade":grade,"summarize":summarize}[args.mode](args)
