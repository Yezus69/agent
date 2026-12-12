"""Discover new visual outcomes and learn to return to them by playing from power-on."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.stats import binomtest

from couch import adapter
from couch.adapter.base import STICK
from couch.configs import load
from scripts.learn_skills import fit, read, representative, write
from scripts.skill_geometry import bracket, closer, refine, track
from scripts.skill_questions import Questions
from scripts.skill_trials import (
    UNCHANGED,
    Trial,
    collect,
    compare,
    fan,
    measure_response,
    neutral,
    request_button,
    response_test,
)


def advantage(treatment, control):
    """Count only pairs where both outcomes are known and disagree."""
    pairs = list(zip(treatment, control, strict=True))
    pos = sum(x is True and y is False for x, y in pairs)
    neg = sum(x is False and y is True for x, y in pairs)
    if not pos + neg:
        return 1.0
    return float(binomtest(pos, pos+neg, .5, alternative="greater").pvalue)


def movement_duration(goals, span):
    lengths = []
    for goal in goals:
        trial = representative(goal["trials"])
        pads = np.load(Path(trial["path"]) / "plans.npy", mmap_mode="r")[span:, trial["index"]]
        changes = np.flatnonzero((pads[1:] != pads[:-1]).any(1)) + 1
        edges = np.r_[0, changes, len(pads)]
        for i, j in zip(edges[:-1], edges[1:], strict=True):
            if pads[i, 0] != STICK["center"] and not pads[i, 1:].any():
                lengths.append(int(j-i))
    return max(lengths, default=span)


def recent_views(goals):
    """Only the training teacher sees the visual history of prior outcomes."""
    views = []
    for goal in goals[-6:-1]:
        first = representative(goal["trials"])
        path = Path(first["path"])
        clips = path.parent / "clips.npy"
        if clips.exists() and "source_row" in first:
            frames = np.load(clips, mmap_mode="r")
            end = len(frames) - 1 - first.get("trim", 0)
            views.append(frames[end, first["source_row"]])
        elif not first.get("subsampled"):
            frames = np.load(path / "rgb.npy", mmap_mode="r")
            views.append(frames[-1, first["index"]])
    return views


class Practice:
    def __init__(self, args):
        self.args = args
        self.folder = args.out
        self.current = args.start
        self.info = read(self.current / "practice.json")
        self.game = adapter.game(self.info["game"])
        self.rng = np.random.default_rng(args.seed)
        data = torch.load(self.checkpoint, weights_only=True, map_location="cpu")
        self.span = data["access"]["span"]
        self.stride = data["skills"]["stride"]
        self.buttons = self.game.BUTTONS
        self.allowed = [name for name, meta in zip(self.buttons, self.game.META_MASK, strict=True)
                        if not meta and name in data["buttons"]]
        self.teacher = Questions(args.url, args.model, args.workers, load(self.info["game"])["brief"])
        self.hold = movement_duration(self.info["goals"], self.span)
        self.options, self.failures = [], []
        self.look = True
        self.first_round = 0
        if args.resume:
            self.restore()

    def restore(self):
        earlier = sorted(self.folder.glob("round*/status.json"))
        if not earlier:
            raise ValueError("resume requires a completed round")
        state = read(earlier[-1])
        self.current = Path(state["current"])
        self.info = read(self.current / "practice.json")
        self.options, self.failures = state["pending"], state["failures"]
        self.look = state["look"]
        self.teacher.brief = state["brief"]
        self.rng.bit_generator.state = state["rng"]
        self.first_round = state["round"] + 1
        # Preserve any failed or interrupted launches and give the retry fresh seeds.
        while (self.folder / f"round{self.first_round:03d}").exists():
            self.rng = np.random.default_rng([self.seed(), self.first_round])
            self.first_round += 1

    @property
    def checkpoint(self):
        return self.current / "latest.pt"

    @property
    def known(self):
        return [g["task"] for g in self.info["goals"]]

    def seed(self):
        return int(self.rng.integers(2**31))

    def visit(self, out, policy, goal, probes):
        return collect(self.game, policy, goal, out, self.seed(), self.args.gpu, self.args.budget, probes)

    def sweep(self, out, policy, goal, button=None):
        probes = fan(self.buttons, self.span, self.hold, self.args.directions, self.rng, button)
        return self.visit(out, policy, goal, probes)

    def search(self, trial):
        available = np.flatnonzero(trial.gate[:-2] >= 0)
        if len(available):
            self.rng.shuffle(available)
            offers = self.teacher.survey(trial.folder / "survey", trial, available, self.known, self.failures)
            self.options.extend(offers)

    def objective(self, out, current):
        views = recent_views(self.info["goals"])
        self.teacher.objective(out / "objective", [*views, current])

    def verify_response(self, learner, parent, name, out):
        n = self.args.pairs
        ids = self.rng.permutation(n*2).reshape(2, n)
        probe = fan(self.buttons, self.span, 2*self.span, n, self.rng)[:2*self.span, :n]
        stimuli = neutral(4*self.span, n*2, self.buttons)
        stimuli[:2*self.span, :, 0] = UNCHANGED
        stimuli[2*self.span:, ids.ravel()] = np.tile(probe, (1, 2, 1))
        a = self.visit(out / "learner", learner, name, stimuli)
        b = self.visit(out / "parent", self.checkpoint, parent, stimuli)
        if (a.gate < 0).any() or (b.gate < 0).any():
            return False
        views = np.concatenate((a.frames, b.frames), axis=1)
        order = np.stack((ids, ids+2*n))
        impact = measure_response(views, self.span, self.stride, order)
        write(out / "verification.json", impact | {"order": order.tolist()})
        return impact["effect"] > 0 and impact["p"] <= .05

    def learn(self, out, goal, trial, hits, *, trim=0, response=False):
        """Train without the search models, then retest against the earlier policy."""
        if not hits or not goal.get("task") or goal["task"] in self.known:
            return False
        parent = trial.meta["task"]
        original = [i for i in hits if trial.probes[0, i, 0] == UNCHANGED]
        records = [trial.save_example(dict(index=i, trim=trim)) for i in original or hits]
        record = dict(task=goal["task"], effect=goal["effect"], parent=parent, trials=records)
        proposal = self.info | {"goals": [*self.info["goals"], record]}
        fit(proposal, out, seed=self.args.fit_seed, steps=self.args.steps, stride=self.stride)
        learner = out / "latest.pt"
        if response:
            passed = self.verify_response(learner, parent, goal["task"], out)
        else:
            gate = int(np.median(trial.gate[hits])) - self.span
            start = max(0, gate-self.span)
            stop = min(self.args.budget, gate+len(trial.probes)-trim+2*self.span)
            test, order = compare(self.game, self.checkpoint, learner, parent, goal["task"], out / "check",
                                  self.seed(), self.args.gpu, self.args.budget, self.args.pairs, start, stop)
            labels = self.teacher.grade(out / "audit", test, goal, range(order.size))
            groups = [[labels[i] for i in row] for row in order]
            probability = advantage(*groups)
            write(out / "verification.json", dict(learner=groups[0], baseline=groups[1], p=probability))
            passed = probability <= .05
        if passed:
            self.current, self.info, self.look = out, proposal, True
            self.options = [x for x in self.options if x["task"] not in self.known]
        return bool(passed)

    def immediate(self, out, previous, first):
        goal = self.teacher.immediate(out / "next", first, previous)
        button = goal.get("control")
        if button not in self.allowed or not goal.get("effect") or not goal.get("task"):
            return False
        probes, order = request_button(self.buttons, button, self.span, self.args.pairs, self.rng)
        trial = self.visit(out / "press", self.checkpoint, previous["task"], probes)
        labels = self.teacher.grade(out / "press_votes", trial, goal, range(order.size))
        groups = [[labels[i] for i in row] for row in order]
        write(out / "press.json", dict(order=order.tolist(), groups=groups, goal=goal))
        for i in (1, 2):
            if advantage(groups[i], groups[0]) <= .05/2:
                hits = [int(j) for j in order[i] if labels[j] is True]
                if self.learn(out / f"button{i}", goal, trial, hits):
                    return True
        # The prediction can be wrong while an intervention still unlocks control.
        for i in (1, 2):
            stimulus, layout = response_test(probes[:, order[i, 0]], self.span, self.rng)
            test = self.visit(out / f"probe{i}", self.checkpoint, previous["task"], stimulus)
            if (test.gate < 0).any():
                continue
            gain = measure_response(test.frames, self.span, self.stride, layout)
            write(test.folder / "response.json", gain | {"order": layout.tolist()})
            if gain["effect"] > 0 and gain["p"] <= .05/2:
                change = dict(task="Regain control after " + previous["task"],
                              effect="Movement commands produce repeatable, distinct changes of view.")
                if self.learn(out / f"response{i}", change, test, layout[0].ravel().tolist(),
                              trim=2*self.span, response=True):
                    return True
        return False

    def successes(self, trial, goal):
        ids = np.flatnonzero(trial.gate >= 0)
        labels = self.teacher.grade(trial.folder / "votes", trial, goal, ids)
        hits = [int(i) for i, label in zip(ids, labels, strict=True) if label is True]
        write(trial.folder / "labels.json", dict(indices=ids.tolist(), labels=labels, hits=hits))
        return hits

    def experiment(self, out, goal, source, row):
        out.mkdir(parents=True, exist_ok=False)
        path = out / "approach.pt"
        source.learn_approach(source.meta["net"], row, path, self.seed())
        button = self.teacher.interaction(out / "control", goal, source.frames[:, row], self.allowed)
        trial = self.sweep(out / "test", path, source.meta["task"], button)
        if self.learn(out / "learned", goal, trial, self.successes(trial, goal)):
            return True
        visits = np.flatnonzero(trial.gate >= 0)
        if not len(visits):
            return False
        frame = trial.frames[0, visits[0]]
        anchor = self.teacher.locate(out / "anchor", goal, frame)
        if anchor and trial.gate[0] >= 0:
            box, center = anchor
            tracks = track(box, trial.frames)
            np.save(out / "tracks.npy", tracks)
            model = bracket(trial.probes, tracks, center, self.span)
            if model:
                write(out / "correction.json", model)
                probes = refine(model, self.buttons, button, self.rng, self.args.directions + self.args.pairs)
                trial = self.visit(out / "refine", path, source.meta["task"], probes)
                if self.learn(out / "corrected", goal, trial, self.successes(trial, goal)):
                    return True
                box_views = np.concatenate((trial.frames[:1], trial.frames[-self.span:]))
                matched = track(box, box_views)[1:]
                next_row = closer(matched, box, center)
                if next_row is not None and trial.gate[next_row] >= 0:
                    approach = out / "closer.pt"
                    trial.learn_approach(path, next_row, approach, self.seed())
                    trial = self.sweep(out / "contact", approach, source.meta["task"], button)
                    if self.learn(out / "contact_policy", goal, trial, self.successes(trial, goal)):
                        return True
        self.failures.append(dict(task=goal["task"], effect=goal["effect"]))
        self.search(trial)
        return False

    def round(self, out):
        out.mkdir()
        if self.look:
            previous = self.info["goals"][-1]
            trial = self.sweep(out / "survey", self.checkpoint, previous["task"])
            ids = np.flatnonzero(trial.gate >= 0)
            if not len(ids):
                return False
            first = trial.frames[0, ids[0]]
            self.objective(out, first)
            if self.immediate(out, previous, first):
                return True
            self.search(trial)
            self.look = False
        choice = self.teacher.choose(out / "priority", self.options, self.known, self.failures)
        if choice is None:
            self.look = True
            return False
        write(out / "chosen.json", choice)
        source = Trial(choice["trial"])
        i = choice["id"]
        if self.teacher.verify(out / "direct", choice, source.frames[:, i]) is True:
            if self.learn(out / "direct_policy", choice, source, [i]):
                return True
        return self.experiment(out / "experiment", choice, source, i)

    def run(self):
        self.folder.mkdir(parents=True, exist_ok=self.args.resume)
        cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(self.args).items()}
        filename = f"resume{self.first_round:03d}.json" if self.args.resume else "config.json"
        write(self.folder / filename, cfg)
        for i in range(self.first_round, self.first_round + self.args.rounds):
            out = self.folder / f"round{i:03d}"
            improved = self.round(out)
            status = dict(improved=improved, current=str(self.current), known=self.known, failures=self.failures,
                          pending=self.options, local_calls=len(list(out.rglob("raw.json"))),
                          round=i, look=self.look, rng=self.rng.bit_generator.state, brief=self.teacher.brief,
                          body_ticks=sum(read(f).get("cost", 0) for f in out.rglob("config.json")))
            write(out / "status.json", status)
            print(i, improved, self.current, self.known[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=Path, required=True, help="a scripts.learn_skills training folder")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--resume", action="store_true", help="run additional rounds from the last complete round")
    parser.add_argument("--fit-seed", type=int, default=546726192)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--budget", type=int, default=3000, help="maximum pad decisions per training game")
    parser.add_argument("--pairs", type=int, default=7)
    parser.add_argument("--directions", type=int, default=16)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8792")
    parser.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--workers", type=int, default=6)
    options = parser.parse_args()
    if min(options.rounds, options.workers, options.steps, options.budget) < 1:
        parser.error("rounds, workers, steps and budget must be positive")
    if not 1 <= options.pairs <= 32 or not 1 <= options.directions <= 32:
        parser.error("choose a positive number of pairs and directions supported by the stick ring")
    cv2.setNumThreads(1)
    torch.set_num_threads(options.workers)
    Practice(options).run()
