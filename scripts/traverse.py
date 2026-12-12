"""Explore a physical objective by learning returns to useful places in prior attempts."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from couch import adapter
from couch.adapter.base import STICK
from couch.configs import load
from scripts.acquire import movement_duration, recent_views
from scripts.explore_landmarks import panel
from scripts.landmark_teacher import response
from scripts.learn_continuations import train
from scripts.learn_skills import read, write
from scripts.physical_motion import Reference, opportunities
from scripts.practice_vision import OutcomeEncoder, PlayerTracker, locate, reconstruct, vision_arguments
from scripts.repair_motion import repair
from scripts.skill_questions import Questions
from scripts.skill_trials import Trial, collect, fan


@dataclass
class Frontier:
    source: Trial
    visits: np.ndarray
    frame: Reference
    choices: list
    depth: int
    direction: int


def distinct(rows):
    """Keep the best place to switch from each attempted movement."""
    used = set()
    for row in rows:
        if row["index"] not in used:
            used.add(row["index"])
            yield row


def compare_views(questions, folder, source, rows, rng):
    """A proposed change of destination must survive a reversal of presentation order."""
    n = min(len(rows), int(np.ceil(np.sqrt(len(rows)))))
    if n < 2:
        return
    order = rng.permutation(n)
    options = []
    for k, ids in enumerate((order, order[::-1])):
        panels = []
        for j in ids:
            choice = rows[j]
            ts = np.linspace(0, choice["tick"], n, dtype=int)
            panels.extend(source.frames[ts, choice["index"]])
        q = questions.brief + f"""
Each row shows {n} successive views from left to right of an attempted movement by the same player.
Which single attempt provides the most useful new physical access for this task?
Compare actual start and end, reject camera changes alone, forced falls and retreat. Prefer access
to a further passage or a visible opportunity for interaction. Do not give instructions or directions.
Return the chosen row counting from 1 at the top to {n} at the bottom, ignoring frame numbers.
JSON only: {{"row":number or null,"evidence":"specific opportunity or blockage"}}"""
        vote = questions.ask(folder / f"order{k}", panel(panels), q).get("row")
        if type(vote) is not int or not 1 <= vote <= n:
            return
        options.append(int(ids[vote-1]))
    if options[0] == options[1]:
        rows.insert(0, rows.pop(options[0]))


def references(source, visits, choice):
    """Use competing effects and the initial observation as counterexamples."""
    i, end = choice["index"], choice["tick"]
    ids = np.flatnonzero(visits)
    pictures = np.concatenate([source.frames[end, ids], source.frames[0, i:i+1]])
    return pictures, int(np.flatnonzero(ids == i)[0])


class Traversal:
    def __init__(self, args):
        self.args = args
        self.rng = np.random.default_rng(args.seed)
        self.info = read(args.practice or args.start / "practice.json")
        self.game = adapter.game(self.info["game"])
        self.parent = args.start / "latest.pt"
        pack = torch.load(self.parent, map_location="cpu", weights_only=True)
        self.goal = pack["after"]["names"][-1] if "after" in pack else pack["skills"]["goals"][-1]
        self.span = pack["access"]["span"]
        self.buttons = [k for k, m in zip(self.game.BUTTONS, self.game.META_MASK, strict=True)
                        if k in pack["buttons"] and not m]
        self.hold = movement_duration(self.info["goals"], self.span)
        brief = load(self.info["game"])["brief"]
        self.questions = Questions(args.url, args.model, 1, brief)
        if args.objective:
            objective = response(args.objective)["objective"]
            self.questions.brief += f"\nTentative objective from gameplay observations: {objective}\n"
        self.device = f"cuda:{args.gpu}"
        self.tracker = PlayerTracker(self.device)
        self.eye = OutcomeEncoder(self.device)

    def seed(self):
        return int(self.rng.integers(2**31))

    def sample(self, path, policy, button=None):
        probes = fan(self.game.BUTTONS, self.span, self.hold, self.args.directions, self.rng, button)
        return self.visit(path, policy, probes)

    def visit(self, path, policy, probes):
        return collect(self.game, policy, self.goal, path, self.seed(), self.args.gpu, self.args.budget, probes)

    def survey(self, trial, visits, out, state=None, depth=0):
        ids = np.flatnonzero(visits & (trial.gate >= 0))
        if len(ids) < 2:
            return None
        note = locate(self.questions, out / "terrain", trial.frames[0, ids[0]])
        if not note:
            return None
        try:
            track, depth_images, ticks = reconstruct(self.tracker, trial, visits, note["self"], self.args)
            if state is None:
                state = Reference.start(track["normal"])
            probes = trial.probes
            passive = (probes[:, :, 0] == STICK["center"]).all(0) & ~probes[:, :, 1:].any((0, 2))
            proposals = opportunities(track, depth_images, note, state, probes[0, :, 0], ticks, visits, passive)
        except (ValueError, np.linalg.LinAlgError) as exc:
            write(out / "rejected.json", {"reason": str(exc)})
            return None
        choices = list(distinct(proposals))
        compare_views(self.questions, out, trial, choices, self.rng)
        for choice in choices:
            frame = state.visit(track, choice["index"], choice["sample"])
            choice["frame"] = frame.record()
        write(out / "survey.json", dict(note=note, choices=choices, count=len(ids)))
        vertical = note.get("vertical")
        return Frontier(trial, visits, state, choices, depth, vertical if vertical in (-1, 1) else 0)

    def attempt(self, parent, folder):
        source = parent.source
        choice = parent.choices.pop(0)
        i, end = choice["index"], choice["tick"]
        folder.mkdir()
        policy = folder / "approach.pt"
        write(folder / "plan.json", dict(trial=str(source.folder), selection=choice, depth=parent.depth + 1))
        frame = source.frames[end, i]
        Image.fromarray(frame).save(folder / "proposed.png")
        note = locate(self.questions, folder / "hypothesis", frame) or {}
        button = note.get("locomotion")
        if button not in self.buttons:
            button = None
        source.learn_approach(source.meta["net"], i, policy, self.seed(), stop=end)
        ref, target = references(source, parent.visits, choice)
        for phase in ("next", "corrected"):
            test = self.sample(folder / phase, policy, button)
            valid, score = self.eye.compare(ref, test.frames[0], target)
            valid &= test.gate >= 0
            Image.fromarray(panel(test.frames[0])).save(test.folder / "returns.jpg", quality=95)
            evidence = dict(visits=valid.tolist(), hits=int(valid.sum()), scores=score.tolist(), n=len(valid))
            write(test.folder / "visits.json", evidence)
            print(folder.name, phase, "distance", round(choice["novelty"], 2), "rise", round(choice["gain"], 2),
                  "returns", valid.sum(), "/", len(valid), flush=True)
            if valid.mean() > .5 or phase == "corrected":
                break
            policy = repair(self, source, choice, test, valid, (ref, target), folder / "repair")
            if policy is None:
                break
        return test, valid, choice, (ref, target)

    def consolidate(self, frontier, folder):
        sample = frontier.source
        i = int(np.flatnonzero(frontier.visits)[0])
        last = sample.frames[0, i]
        q = self.questions.brief + """
Describe the physical change visible across the panels in chronological order. Include a short goal
name and concrete visible evidence that differentiates the last situation from a failed attempt.
No timing, controls or instructions. Never claim overall success without explicit visible proof.
Return JSON only: {"task":"name","effect":"observed change","distractor":"insufficient evidence"}"""
        sequence = []
        path = sample.folder.parent
        while (path / "plan.json").exists():
            record = read(path / "plan.json")
            item = record["selection"]
            prior = Trial(record["trial"])
            sequence.append(prior.frames[0, item["index"]])
            if prior.folder == self.initial:
                break
            path = prior.folder.parent
        sequence = list(reversed(sequence)) + [last]
        indices = np.linspace(0, len(sequence)-1, min(9, len(sequence)), dtype=int)
        name = self.questions.ask(folder / "name", panel([sequence[j] for j in indices]), q)
        if not isinstance(name.get("task"), str) or not name["task"].strip():
            return False
        proof = dict(trial=str(sample.folder), ids=np.flatnonzero(frontier.visits).tolist(),
                     until_arrival=True, criterion=name)
        history = self.parent.parent / "training.json"
        if history.exists():
            groups = read(history)["sources"]
        elif (self.parent.parent / "source.json").exists():
            groups = [[read(self.parent.parent / "source.json")]]
        else:
            groups = []
        if name["task"] in [s[0]["criterion"]["task"] for s in groups] + [q["task"] for q in self.info["goals"]]:
            return False
        write(folder / "source.json", proof)
        train(self.parent, [*groups, [proof]], folder / "frozen", device=self.device,
              seed=self.seed(), steps=self.args.steps)
        return name["task"]

    def verify(self, out, name, reference, initial):
        """Verify the compiled player from new launches before allowing it to teach the next cycle."""
        previous = self.goal
        self.goal = name
        policy = out / "frozen" / "latest.pt"
        test = self.sample(out / "verify", policy)
        pictures, target = reference
        a, b = test.frames[0], initial.frames[0]
        good, scores = self.eye.compare(pictures, np.concatenate([a, b]), target)
        valid = good[:len(a)] & (test.gate >= 0)
        old = good[len(a):] & (initial.gate >= 0)
        promoted = bool(valid.mean() > max(.5, old.mean()))
        write(out / "verify.json", dict(visits=valid.tolist(), old=old.tolist(), scores=scores.tolist(),
                                       promoted=promoted))
        Image.fromarray(panel(a)).save(out / "verify.jpg", quality=95)
        print(name, "learned", valid.sum(), "/", len(a), "before", old.sum(), "/", len(b), flush=True)
        if not promoted:
            self.goal = previous
            return None
        self.parent = policy
        return test, valid

    def run(self):
        out = self.args.out
        out.mkdir(parents=True)
        write(out / "settings.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(self.args).items()})
        if self.args.survey:
            initial = Trial(self.args.survey)
            if Path(initial.meta["net"]).resolve() != self.parent.resolve():
                raise ValueError("starting trial used a different policy")
        else:
            initial = self.sample(out / "initial", self.parent)
        self.initial = initial.folder
        valid = initial.gate >= 0
        if self.args.visits:
            valid &= np.asarray(read(self.args.visits)["visits"], dtype=bool)
        if not self.args.objective and valid.any():
            self.questions.objective(out / "objective", [*recent_views(self.info["goals"]),
                                                         initial.frames[0, np.flatnonzero(valid)[0]]])
        for j in range(self.args.cycles):
            folder = out / f"cycle{j:03}"
            folder.mkdir()
            self.initial = initial.folder
            result = self.cycle(folder, initial, valid)
            if not result or (out / "pause").exists():
                break
            initial, valid = result
        write(out / "result.json", dict(parent=str(self.parent), goal=self.goal,
              local_calls=len(list(out.rglob("raw.json"))),
              body_ticks=sum(read(f).get("cost", 0) for f in out.rglob("config.json"))))

    def cycle(self, out, initial, valid):
        first = self.survey(initial, valid, out)
        stack = [first] if first else []
        best, value, reference = None, 0., None
        for j in range(self.args.rounds):
            while stack and not stack[-1].choices:
                stack.pop()
            if not stack:
                break
            folder = out / f"leg{j:03d}"
            current = stack[-1]
            trial, visits, winner, ref = self.attempt(current, folder)
            if 2 * visits.sum() <= len(visits):
                continue
            state = Reference(**{k: np.array(v) for k, v in winner["frame"].items()})
            step = Frontier(trial, visits, state, [], current.depth+1, first.direction)
            change = state.trail[-1] - first.frame.trail[-1]
            coverage = np.linalg.norm(change) * visits.mean() * (1 + np.tanh(change[2] * first.direction))
            if coverage > value:
                best, value, reference = step, coverage, ref
            # A successful intervention may have changed the view or camera frame.
            # Require independent compilation and start a new chart at that point.
            if trial.folder.name == "corrected":
                break
            if j+1 < self.args.rounds and not (self.args.out / "pause").exists():
                after = self.survey(trial, visits, folder, state, step.depth)
                if after:
                    stack.append(after)
            else:
                break
        if best is None:
            return None
        write(out / "selected.json", dict(trial=str(best.source.folder), coverage=float(value), depth=best.depth))
        name = self.consolidate(best, out)
        return self.verify(out, name, reference, initial) if name else None


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=Path, required=True)
    p.add_argument("--practice", type=Path, help="defaults to practice.json in the starting folder")
    p.add_argument("--objective", type=Path, help="reuse training-only output from Questions.objective")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--survey", type=Path, help="reuse a previous own-play survey")
    p.add_argument("--visits", type=Path, help="the survey's visual return checks")
    p.add_argument("--rounds", type=int, required=True)
    p.add_argument("--cycles", type=int, default=1)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--budget", type=int, default=3000)
    p.add_argument("--steps", type=int, default=900)
    p.add_argument("--directions", type=int, default=16)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--url", default="http://127.0.0.1:8792")
    p.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    vision_arguments(p)
    args = p.parse_args()
    if min(args.cycles, args.rounds, args.steps, args.budget) < 1 or args.samples < 2 or not 1 <= args.directions <= 32:
        p.error("invalid budget or number of directions")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_device(args.gpu)
    Traversal(args).run()
