import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from couch.agent.outcome import PROMPT, REGION_PROMPT, REFERENCE_PROMPT, correspondence, measure, prompt, region_measure
from couch.agent.s2 import S2
from scripts.motor_sense import exact_frames, view


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--held", action="store_true")
    p.add_argument("--seed", type=int, default=20261028)
    p.add_argument("--points", type=float, default=1)
    p.add_argument("--region", action="store_true")
    p.add_argument("--reference", action="store_true")
    p.add_argument("--horizons", default="0,4,10")
    p.add_argument("--full-only", action="store_true")
    p.add_argument("--exclude", type=Path, action="append", default=[])
    p.add_argument("--track", action="store_true")
    p.add_argument("--reuse", type=Path)
    p.add_argument("--duplicates", type=int, default=0)
    p.add_argument("--cap", type=float, default=100)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    source = json.loads((a.source / "sensor.json").read_text())
    z = np.load(a.source / "sensor.npz", allow_pickle=False)
    old = {r["row"] for r in source["selected"]}
    for path in a.exclude:
        old.update(r["row"] for r in json.loads(path.read_text()))
    horizons = list(map(int, a.horizons.split(",")))
    if len(horizons) != 3 or horizons[0] != 0 or sorted(set(horizons)) != horizons:
        raise ValueError("need three increasing exact sample ticks starting at zero")
    full = None
    if a.held:
        pool = np.array([i for i in range(len(z["t"])) if i not in old])
        if a.full_only:
            requested = {(int(z["body"][i]), int(z["t"][i]) + h) for i in pool for h in horizons}
            full = exact_frames(a.run, requested)
            pool = np.array([i for i in pool if all((int(z["body"][i]), int(z["t"][i]) + h) in full and
                                                   full[int(z["body"][i]), int(z["t"][i]) + h].size == (320, 240) for h in horizons)])
        ids = np.random.default_rng(a.seed).choice(pool, min(a.count, len(pool)), replace=False).tolist()
    else:
        ids = [r["row"] for r in source["selected"] if r["selection"] == "random"][:a.count]
    jobs = [{"row": i, "body": int(z["body"][i]), "t": int(z["t"][i]), "target": str(z["target"][i])} for i in ids]
    originals = jobs.copy()
    if a.duplicates:
        bodies = sorted({j["body"] for j in originals})
        for k in range(a.duplicates):
            available = [j for j in originals if j["body"] == bodies[k % len(bodies)]]
            jobs.append(available[k // len(bodies)] | {"duplicate": True})
    (a.out / "selection.json").write_text(json.dumps(jobs, indent=2))
    requested = {(j["body"], j["t"] + h) for j in jobs for h in horizons}
    images = {k: full[k] for k in requested} if full is not None else exact_frames(a.run, requested)
    n = json.loads((a.run / "store/meta.json").read_text())["n"]
    thumbs = view(a.run / "store", "thumb", np.int64, (2,), n)
    with (a.run / "store/thumb.dat").open("rb") as stream:
        for b, t in requested - images.keys():
            offset, size = thumbs[t, b]
            stream.seek(int(offset))
            images[b, t] = Image.open(io.BytesIO(stream.read(int(size)))).convert("RGB")
    brief = yaml.safe_load(Path("couch/configs/sm64.yaml").read_text())["brief"]
    results = []
    reused = {(r["row"], r.get("duplicate", False)): r["answer"] for r in map(json.loads, a.reuse.read_text().splitlines())} if a.reuse else {}
    s2 = S2(model="gpt-6.1-terra", effort="medium", log=a.out / "calls.jsonl", workers=2, timeout=120) if not a.reuse else None
    if a.reuse:
        start = 0
    else:
        if s2.weekly is None:
            s2.close()
            raise RuntimeError("spending meter unavailable")
        start = s2.weekly
        s2.max_weekly = min(a.cap, start + a.points)
    def get_frames(job):
        return [images[job["body"], job["t"] + (0 if job.get("duplicate") else h)] for h in horizons]
    def ask(job):
        frames = [np.asarray(im.resize((320, 240))) for im in get_frames(job)]
        return s2.ask(prompt(brief, job["target"], [job["t"] + h for h in horizons], 320, 240, a.region, a.reference), frames, scale=2,
                      key=str(job["row"]) + ("-duplicate" if job.get("duplicate") else ""))
    try:
        pending = {j: ask(job) for j, job in enumerate(jobs[:2])} if s2 is not None else {}
        for index, job in enumerate(jobs):
            frames = get_frames(job)
            kinds = [f"{im.width}x{im.height}" for im in frames]
            frames = [np.asarray(im.resize((320, 240))) for im in frames]
            answer = reused[job["row"], job.get("duplicate", False)] if a.reuse else pending.pop(index).result()
            try:
                measured = (region_measure if a.region else measure)(answer, len(frames), 320, 240)
                parsed = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in measured.items()}
                if a.track:
                    parsed["correspondence"] = correspondence(answer, frames)
                    parsed["valid"] &= parsed["correspondence"]["valid"]
                error = None
            except (TypeError, ValueError, AttributeError) as e:
                parsed, error = {"valid": False}, str(e)
            result = job | {"answer": answer, "measurement": parsed, "error": error, "kinds": kinds}
            results.append(result)
            with (a.out / "labels.jsonl").open("a") as stream:
                stream.write(json.dumps(result, allow_nan=True) + "\n")
            canvas = Image.new("RGB", (960, 300), (20, 20, 20))
            draw = ImageDraw.Draw(canvas)
            for j, frame in enumerate(frames):
                canvas.paste(Image.fromarray(frame), (j * 320, 60))
                draw.text((j * 320 + 3, 38), f"t{job['t'] + horizons[j]} {kinds[j]}", fill="white")
                row = answer.get("frames", [])[j] if isinstance(answer, dict) and len(answer.get("frames", [])) == len(frames) else {}
                box, target = row.get("body"), row.get("target")
                poly = row.get("region")
                if poly is not None and len(poly) >= 3:
                    draw.line([(x + j * 320, y + 60) for x, y in poly + poly[:1]], fill="yellow", width=2)
                if box is not None and len(box) == 4:
                    draw.rectangle((box[0] + j * 320, box[1] + 60, box[2] + j * 320, box[3] + 60), outline="#00ff66", width=2)
                if target is not None and len(target) == 2:
                    x, y = target[0] + j * 320, target[1] + 60
                    draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline="yellow", width=2)
            label = str(answer.get("reference", "")) if a.reference and isinstance(answer, dict) else job["target"]
            draw.text((4, 3), f"row{job['row']} b{job['body']} valid={parsed['valid']} reference: {label}", fill="white")
            canvas.save(a.out / (f"clip_{job['row']:05d}" + ("_duplicate" if job.get("duplicate") else "") + ".png"))
            print(json.dumps({"row": job["row"], "valid": parsed["valid"], "error": error}), flush=True)
            if s2 is not None:
                s2.meter()
                if s2.weekly is None or s2.weekly >= s2.max_weekly:
                    break
                if index + 2 < len(jobs):
                    pending[index + 2] = ask(jobs[index + 2])
        report = {"selected": len(jobs), "completed": len(results), "valid": sum(r["measurement"]["valid"] for r in results if not r.get("duplicate")),
                  "duplicates": sum(bool(r.get("duplicate")) for r in results),
                  "prompt_sha256": hashlib.sha256((REFERENCE_PROMPT if a.reference else REGION_PROMPT if a.region else PROMPT).encode()).hexdigest(), "region": a.region, "reference": a.reference, "meter_start": start, "meter_end": s2.weekly if s2 is not None else 0,
                  "source": str(a.source), "seed": a.seed, "held": a.held, "horizons": horizons, "full_only": a.full_only, "track": a.track, "stats": s2.stats() if s2 is not None else {"s2_calls": 0}}
        (a.out / "report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
    finally:
        if s2 is not None:
            s2.close()


if __name__ == "__main__":
    main()
