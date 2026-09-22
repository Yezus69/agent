import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from couch.agent import store
from couch.agent.learn import CreditLearner, Learner, batch, credit, credit_batch, prepare, reviews
from couch.agent.s1 import Motor
from couch.agent.signals import Eyes, Targets


def extract(source, run, model, device):
    targets = Targets(run / "mind" / "targets", device)
    eyes = Eyes(device, batch_size=32)
    query = np.concatenate([targets.desc(targets.names).cpu().numpy(),
                            np.array([targets._data[n]["box"] + [float(targets._data[n]["fixed"])]
                                      for n in targets.names], np.float32)], 1)
    report = json.loads((source / "report.json").read_text()) if (source / "report.json").exists() else {}
    first = {int(k): int(v) for k, v in report.get("first_recorded_episode", {}).items()}
    episodes = sorted({tuple(map(int, p.stem[1:].split("_")[:2]))
                       for p in (source / "episodes").glob("e*.npz") if ".tmp" not in p.name})
    for env, ep in episodes:
        if env in first and ep < first[env]:
            continue
        path = run / "replay" / f"e{env:02d}_{ep:05d}.npz"
        if path.exists():
            continue
        clip = store.load(source, env, ep, 0, 10**7)
        visual, match = [], []
        for lo in range(0, len(clip["frames"]), 32):
            frames = np.stack(clip["frames"][lo:lo + 32])
            with torch.inference_mode():
                patches, cls = eyes(frames)
                visual.append(model.observe(patches, cls, frames.shape[1:3]).cpu().numpy())
                match.append(targets.match(patches).cpu().numpy())
        n = len(clip["pad"])
        values = dict(visual=np.concatenate(visual), match=np.concatenate(match), pad=clip["pad"],
                      tick=clip["tick"], env=np.full(n, env, np.int16), ep=np.full(n, ep, np.int64),
                      session=np.zeros(n, np.int64), valid=np.ones(n, bool),
                      ns=clip["ns"] if report.get("realtime") else clip["tick"] * 100_000_000,
                      query=query, names=np.array(targets.names), hi=np.array(list(targets.hi.values())))
        np.savez(path.with_suffix(".tmp.npz"), **values)
        os.replace(path.with_suffix(".tmp.npz"), path)
        print(json.dumps({"extracted": path.name, "frames": n}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--minutes", type=float, default=10)
    p.add_argument("--updates", type=int, default=3000)
    p.add_argument("--seed", type=int, default=30000)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--follow", action="store_true")
    p.add_argument("--extract-only", action="store_true")
    p.add_argument("--initial", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    shuffle_rng = np.random.default_rng(args.seed + 1)
    run, source = Path(args.run), Path(args.source)
    if run.exists() and not args.resume:
        raise SystemExit(f"{run} exists; checkpoints will not be overwritten")
    meta = json.loads((source / "meta.json").read_text())
    model = Motor(meta["factors"]).to(args.device)
    if not args.resume:
        run.mkdir(parents=True)
        shutil.copytree(source / "mind", run / "mind")
        archive = run / "mind" / "attempts.jsonl"
        archived = set(archive.read_text(encoding="utf-8").splitlines()) if archive.exists() else set()
        with archive.open("a", encoding="utf-8") as stream:
            for event in store.tail(source)[0]:
                line = json.dumps(event)
                if event["kind"] == "goal" and line not in archived:
                    stream.write(line + "\n")
                    archived.add(line)
        if (source / "episodes").exists():
            shutil.copytree(source / "episodes", run / "episodes", copy_function=os.link,
                            ignore=shutil.ignore_patterns("*.tmp.npz"))
        (run / "replay").mkdir()
        meta |= {"architecture": "motor", "model_seed": args.seed, "replay_seed": args.seed,
                 "replay_source": str(source), "replay_shuffle": args.shuffle,
                 "split": "whole episodes, fixed hash, one fifth held out"}
        meta.pop("feature_sha256", None)
        (run / "meta.json").write_text(json.dumps(meta))
        initial = {"architecture": "motor", "s1": model.state_dict(), "factors": meta["factors"],
                   "st": {"updates": 0, "ticks": 0, "seconds": 0.0, "dropped": 0}}
        torch.save(initial, run / "initial.pt")
        torch.save(initial, run / "ckpt.pt")
        if json.loads((source / "meta.json").read_text()).get("architecture") == "motor":
            if not args.initial:
                shutil.copy2(source / "ckpt.pt", run / "ckpt.pt")
                shutil.copy2(source / "initial.pt", run / "initial.pt")
            for path in (source / "replay").glob("*.npz"):
                if ".tmp" not in path.name:
                    os.link(path, run / "replay" / path.name)
        else:
            extract(source, run, model, args.device)
    else:
        meta = json.loads((run / "meta.json").read_text())
        if meta.get("architecture") != "motor" or meta.get("replay_shuffle", False) != args.shuffle:
            raise SystemExit("Resume architecture or shuffle control differs")
    if args.extract_only:
        raise SystemExit(0)
    checkpoint = torch.load(run / "ckpt.pt", map_location=args.device, weights_only=False)
    model.load_state_dict(checkpoint["s1"])
    learner = Learner(model)
    value_learner = CreditLearner(model)
    if "learner" in checkpoint:
        learner.load_state_dict(checkpoint["learner"])
        rng.bit_generator.state = checkpoint["rng"]
        shuffle_rng.bit_generator.state = checkpoint["shuffle_rng"]
    if "critic" in checkpoint:
        value_learner.load_state_dict(checkpoint["critic"])
    pieces, all_pieces, loaded, counts, digest = [], [], {}, {}, hashlib.sha256()
    credit_sets, credit_stamp = [], None
    trained_files = set(checkpoint.get("replay_files", []))
    if args.follow and "replay_files" not in checkpoint and checkpoint.get("replay_sha256"):
        legacy_files = sorted(path for path in (run / "replay").glob("e*.npz") if ".tmp" not in path.name)
        legacy_digest = hashlib.sha256()
        for path in legacy_files:
            legacy_digest.update(path.read_bytes())
        if legacy_digest.hexdigest() == checkpoint["replay_sha256"]:
            trained_files = {path.name for path in legacy_files}
        print(json.dumps({"follow_budget_legacy_manifest": sorted(trained_files),
                          "digest_matched": legacy_digest.hexdigest() == checkpoint["replay_sha256"]}), flush=True)
    budget = checkpoint.get("follow_budget")

    def refresh():
        for path in [run / "replay" / name for name in checkpoint.get("replay_files", [])] + sorted((run / "replay").glob("*.npz")):
            if path.name in loaded or ".tmp" in path.name:
                continue
            with np.load(path, allow_pickle=False) as z:
                data = prepare({k: z[k] for k in z.files})
            digest.update(path.read_bytes())
            loaded[path.name] = len(data["test"]) if len(data["query"]) else 0
            counts[path.name] = len(data["train"]) if len(data["query"]) else 0
            all_pieces.append(data)
            if len(data["query"]) and len(data["train"]):
                pieces.append(data)

    def refresh_credit():
        global credit_sets, credit_stamp
        path = run / "mind" / "assessments.jsonl"
        stamp = (len(loaded), path.stat().st_mtime_ns if path.exists() else 0)
        if stamp == credit_stamp:
            return
        credit_stamp = stamp
        assessed = reviews(path)
        groups = {}
        for data in all_pieces:
            if "goal" not in data or "attempt" not in data or "goal_specs" not in data:
                continue
            identity = hashlib.sha256(data["query"].tobytes() + data["names"].tobytes() + data["hi"].tobytes()).hexdigest()
            groups.setdefault(identity, []).append(data)
        credit_sets, attempts = [], {}
        fields = ("visual", "match", "pad", "valid", "session", "env", "ep", "tick", "ns", "goal", "attempt")
        for group in groups.values():
            data = {name: np.concatenate([part[name] for part in group]) for name in fields}
            data["context"] = np.concatenate([part.get("context", np.zeros((len(part["tick"]), 3), np.float32)) for part in group])
            data.update({name: group[0][name] for name in ("query", "names", "hi")})
            specs = {}
            for part in group:
                specs.update(json.loads(str(part["goal_specs"])))
            data["goal_specs"] = np.array(json.dumps(specs))
            data = prepare(data)
            for labelled in credit(data, assessed, value_learner.gamma):
                credit_sets.append((data, labelled))
                attempts.setdefault(labelled["semantic"], set()).update(labelled["attempts"])
        value_learner.counts = {key: len(value) for key, value in attempts.items()}
        centres = sum(len(labelled["indices"]) for _, labelled in credit_sets)
        eligible, effective = set().union(*attempts.values()), []
        for row in assessed:
            identity = tuple(row[name] for name in ("session", "env", "ep", "attempt", "semantic"))
            if identity in eligible:
                endpoint = int(row["endpoint_tick"]) if row.get("endpoint_tick") is not None else int(row["spans"][0][1]) - 1
                effective.append((*identity, row["outcome"], endpoint))
        signature = hashlib.sha256(json.dumps(sorted(effective)).encode() + str(centres).encode()).hexdigest()
        previous = value_learner.budget
        migration = previous.get("objective") != "parent_mc_mixed_td_v1"
        if migration or signature != previous.get("signature"):
            addition = max(32, (8 * (centres if migration else max(0, centres - previous.get("centres", 0))) + 127) // 128) if centres else 0
            if not migration and previous.get("signature") == hashlib.sha256(json.dumps(assessed, sort_keys=True).encode() + str(centres).encode()).hexdigest():
                addition = 0
            value_learner.budget = {"signature": signature, "centres": centres, "objective": "parent_mc_mixed_td_v1",
                                    "limit": max(value_learner.updates, previous.get("limit", 0)) + addition}

    def save():
        state = dict(checkpoint, s1=model.state_dict(), learner=learner.state_dict(),
                     critic=value_learner.state_dict(),
                     rng=rng.bit_generator.state, shuffle_rng=shuffle_rng.bit_generator.state,
                     replay_sha256=digest.hexdigest(), replay_files=list(loaded),
                     st=checkpoint["st"] | {"updates": learner.updates})
        if args.follow:
            state["follow_budget"] = budget
        torch.save(state, run / "ckpt.tmp")
        for attempt in range(21):
            try:
                os.replace(run / "ckpt.tmp", run / "ckpt.pt")
                break
            except PermissionError:
                if attempt == 20:
                    raise
                time.sleep(0.05)
        folder = run / "checkpoints"
        folder.mkdir(exist_ok=True)
        archive = folder / (f"{learner.updates:06d}_value{value_learner.updates:06d}.pt" if value_learner.updates else f"{learner.updates:06d}.pt")
        if not archive.exists():
            shutil.copy2(run / "ckpt.pt", archive)

    first, started = learner.updates, time.monotonic()
    refresh()
    refresh_credit()
    if args.follow and budget is None:
        budget = {"updates": learner.updates, "centres": sum(counts.get(name, 0) for name in trained_files) if learner.updates else 0, "draws_per_new_centre": 4}
    save()
    waiting, iterations = True, 0
    while iterations < args.updates and time.monotonic() - started < args.minutes * 60 and not (run / "STOP").exists():
        if not loaded or args.follow and iterations % 100 == 0:
            refresh()
            refresh_credit()
        motor_ready = bool(pieces) and (not args.follow or learner.updates < budget["updates"] + budget["draws_per_new_centre"] * (sum(counts.values()) - budget["centres"]) // 128)
        value_ready = bool(credit_sets) and value_learner.updates < value_learner.budget.get("limit", 0)
        if not motor_ready and not value_ready:
            if not args.follow:
                if not pieces and not credit_sets:
                    raise SystemExit("No training episodes with aligned action sequences or reviewed outcomes")
                break
            if not waiting:
                save()
                print(json.dumps({"waiting_for_replay": True, "updates": learner.updates,
                                  "value_updates": value_learner.updates, "reviewed_attempts": value_learner.counts,
                                  "training_centres": sum(counts.values()), "follow_budget": budget}), flush=True)
            waiting = True
            time.sleep(1)
            refresh()
            refresh_credit()
            continue
        waiting = False
        row = {}
        if motor_ready:
            weights = np.array([len(v["train"]) for v in pieces], np.float64)
            data = pieces[rng.choice(len(pieces), p=weights / weights.sum())]
            indices = rng.choice(data["train"], 128)
            values = batch(data, indices, args.device)
            if args.shuffle:
                other = shuffle_rng.choice(data["train"], 128)
                values["future_pad"] = batch(data, other, args.device)["future_pad"]
            row.update(learner.update(values))
        if value_ready:
            data, labelled = credit_sets[rng.integers(len(credit_sets))]
            choices = rng.integers(len(labelled["indices"]), size=128)
            values = credit_batch(data, labelled, choices, args.device)
            if args.shuffle:
                order = torch.as_tensor(shuffle_rng.permutation(len(choices)), device=args.device)
                values["action"] = values["action"][order]
                values["next_action"] = values["next_action"][order]
            row.update(value_learner.update(values))
        iterations += 1
        if iterations % 100 == 0:
            row |= {"seconds": time.monotonic() - started, "files": len(loaded), "training_centres": sum(counts.values()),
                    "value_centres": value_learner.budget.get("centres", 0), "reviewed_attempts": value_learner.counts}
            with (run / "log.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            save()
    save()
    print(json.dumps({"done": True, "updates": learner.updates, "value_updates": value_learner.updates,
                      "reviewed_attempts": value_learner.counts, "seconds": time.monotonic() - started}), flush=True)
