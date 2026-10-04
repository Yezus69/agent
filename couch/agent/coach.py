import io
import json
import re
import threading
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import cv2
import jsonschema
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

CLERK = '''{brief}
EVENTS (visible facts that mark progress in this game):
{events}

The attached image shows 8 numbered frames (#1-#8, upscaled 2x) from ONE episode of this game, 1 second apart, in time order (#1 is the earliest). For EACH event answer "yes" if the frames show it, "no" if they do not, "unsure" if you cannot tell; and "frame": the first frame number (1-8) where it is shown, or null.
Answer with JSON only: {{"events": [{{"id": ..., "answer": ..., "frame": ...}}, ...]}} with one entry per event, in the order listed.'''
SECOND = '''{brief}
EVENT (a visible fact that marks progress in this game):
{id}: {text} Question: {question}

The attached image shows 8 numbered frames (#1-#8, upscaled 2x) from ONE episode of this game, 1 second apart, in time order (#1 is the earliest). Answer "yes" if the frames show this event, "no" if they do not, "unsure" if you cannot tell.
Answer with JSON only: {{"answer": ...}}.'''
PROMISE = '''{brief}
The next thing this player has not yet done: '{text}'.
The attached image shows 4 numbered frames (#1-#4, upscaled 2x) of this game. Judge each frame alone. For each frame answer "toward" (the frame shows the place where this happens, or something the player must reach or pass to get there: the building, door, entrance, path or object that leads to it), "sink" (a place or state the player cannot leave quickly and that makes no progress{sinks}), or "neither".
Answer with JSON only: {{"frames": [{{"frame": 1, "label": ...}}, ...]}} with one entry per frame.'''
ROLE = '''{brief}
You are the Director for an agent that learns this game from its own play, with no human data. You never press buttons, write routes, or judge distance or progress. A cheap vision model (the Clerk) watches ALL of the agent's play as strips: 8 consecutive frames of one episode, 1 second apart. For each event on your list it answers yes / no / unsure; a yes that a second model confirms pays the agent once per episode. The agent will repeat whatever makes the Clerk say yes, so an event the Clerk can wrongly see in ordinary play will be farmed: a wrong event definition is worse than a missing event. Your levers: the EVENT list (in progress order, from power-on to the game's objective; each event has id, text = the visible fact on screen (places, objects, screens, HUD elements that are SEEN, with at least two details that together single it out from ordinary play), question = a yes/no question a viewer of an 8-frame strip can answer from the frames alone), the SINK list (each sink is a visual state recognisable in ONE frame, such as being in water or in a pit, where the agent makes no progress and cannot leave quickly; never a behaviour over time), and your notes (your only memory between wakes). An event must only become true by making progress: never list a fact that is already true at power-on or that ordinary wandering shows (seeing a building from outside is not an event; being inside it is). At your first wake write the ordered list from your knowledge of this game: SMALL steps from where the agent is now (each next event reachable within about a minute of play from the previous one, starting with the very first thing a new player must do), and coarser steps far ahead that you refine when the agent gets close; keep the list dense around the last confirmed event. The Clerk is only asked about the next three unconfirmed events of each episode, so a later event cannot be paid early. Your definitions must match what this camera actually shows, so look at sheets of the agent's own frames before you write or change anything, and at every wake check frontier(rare), frontier(common) and rejected:<id> sheets, and correct an event's wording as soon as own frames of it exist. Name as a sink any place where frontier(common) shows the agent spending its time without progress, and remove a sink only when own frames show the agent leaving it quickly. Use one tool per turn and finish with done.'''
TOOLS = '''TOOLS:
stats(): event, strip, cell, and throughput statistics.
sheet(what): 12 frames; what = recent | event:<id> | rejected:<id> | before_end | random.
strip(env, episode, tick): eight frames beginning at that stored address.
frontier(what): 12 archive cells with visit counts and promise labels; what = rare (the rarest places reached: a new stage shows up there first) | common (where the agent spends most of its time: sinks show up there).
set_events(events, sinks, reason optional): replace lists; each event has id, text, question; ids are immutable. Audit event:<id> and give a reason to replace or remove one confirmed event per wake; a new id put at the same list position as a removed one is a rewording of it and inherits its confirmations.
note(text): replace your notes, up to 4 KB.
done(summary): finish this wake.'''

def schema(fields, key=None, count=None):
    obj = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
    return schema({key: {"type": "array", "items": obj, "minItems": count, "maxItems": count}}) if key else obj

SECOND_SCHEMA = schema({"answer": {"enum": ["yes", "no", "unsure"]}})
EVENT = schema({k: {"type": "string"} for k in ("id", "text", "question")})
ARGS = {k: {"type": [v, "null"]} for k, v in (("what", "string"), ("env", "integer"), ("episode", "integer"), ("tick", "integer"), ("reason", "string"), ("text", "string"), ("summary", "string"))}
ARGS |= {"events": {"type": ["array", "null"], "items": EVENT}, "sinks": {"type": ["array", "null"], "items": {"type": "string"}}}
TOOL_SCHEMA = schema({"tool": {"type": "string", "enum": ["stats", "sheet", "strip", "frontier", "set_events", "note", "done"]}, "args": schema(ARGS)})

def valid(future, shape):
    try:
        answer = future.result()
        jsonschema.validate(answer, shape)
        for key, field in (("events", "id"), ("frames", "frame")):
            if key in answer and len({r[field] for r in answer[key]}) != len(answer[key]):
                return None
        if any(r["answer"] == "yes" and r["frame"] is None for r in answer.get("events", [])):
            return None
        return answer
    except Exception:
        return None

def background(fn, *args):
    future = Future()

    def run():
        try:
            future.set_result(fn(*args))
        except Exception as error:
            future.set_exception(error)
    threading.Thread(target=run, daemon=True).start()
    return future

def jpeg(frame):
    return cv2.imencode(".jpg", np.ascontiguousarray(frame[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

def decode(data):
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))

def contact(rows, cols=3):
    if not rows:
        return np.zeros((64, 64, 3), np.uint8)
    data = [r[0].result() if isinstance(r[0], Future) else r[0] for r in rows]
    ims = [decode(x) if isinstance(x, bytes) else np.asarray(x) for x in data]
    h, w = ims[0].shape[:2]
    out = Image.new("RGB", (cols * w * 2, ((len(rows) + cols - 1) // cols) * (h * 2 + 24)))
    for j, (im, row) in enumerate(zip(ims, rows)):
        x, y = j % cols * w * 2, j // cols * (h * 2 + 24)
        out.paste(Image.fromarray(im).resize((w * 2, h * 2), Image.Resampling.NEAREST), (x, y + 24))
        ImageDraw.Draw(out).text((x + 4, y + 4), row[1], fill=(255, 255, 0))
    return np.asarray(out)

class Coach:
    def __init__(self, s2, game, dir, n, credit, cells, shuffle=(), seed=0, clerk="gpt-6-luna", second="gpt-6.1-sol", director="gpt-6-astra", every=1200.0, weight=0.05, flight=16):
        self.s2, self.game, self.dir, self.n, self.credit, self.cells = s2, game, Path(dir), n, credit, cells
        self.shuffle, self.rng, self.clerk, self.second, self.director = set(shuffle), np.random.default_rng(seed), clerk, second, director
        self.every, self.weight, self.flight, self.max_age, self.promise_every = every, weight, flight, 60.0, 120.0
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "events").mkdir(exist_ok=True)
        self.config = json.loads((self.dir / "events.json").read_text()) if (self.dir / "events.json").exists() else {"version": 0, "events": [], "sinks": []}
        self.known = {e["id"]: e for p in sorted((self.dir / "events").glob("v*.json")) for e in json.loads(p.read_text())["events"]}
        self.known.update({e["id"]: e for e in self.config["events"]})
        self._write_events()
        self.episode, self.seen_episode, self.frames, self.fresh = np.zeros(n, int), np.zeros(n, bool), [deque() for _ in range(n)], [[] for _ in range(n)]
        self.waiting, self.clerks, self.seconds, self.promise_jobs, self.confirmations, self.rejected = [], [], [], [], [], []
        self.confirmed, self.episode_order, self.ticks, self.reject_count = set(), [], defaultdict(list), Counter()
        self.stored = self.watched = self.strips_sent = self.strips_dropped = self.strips_failed = self.promise_sent = self.promise_failed = 0
        self.director_calls = self.director_failed = self.promise_fits = self.credit_late = 0
        self.ages, self.tick, self.first_tick, self.started = deque(maxlen=2000), 0, None, time.monotonic()
        self.pool, self.direct_job, self.fit_job, self.fit_at = ThreadPoolExecutor(4), None, None, 0
        self.last_director, self.last_promise, self.wake, self.first_wake, self.closed = 0.0, time.monotonic(), False, False, False
        self.audited, self.looked, self.guarded, self.frontier_id = set(), False, False, None
        self.gate, self.dead = threading.Lock(), set()
        self.promise_rows = [json.loads(line) for line in (self.dir / "promise.jsonl").read_text().splitlines()] if (self.dir / "promise.jsonl").exists() else []
        self._frontier_changed()

    def _write_events(self):
        text = json.dumps(self.config, indent=2)
        (self.dir / "events.json").write_text(text)
        (self.dir / "events" / f"v{self.config['version']:03d}.json").write_text(text)

    def _append(self, name, row):
        with (self.dir / name).open("a") as fh:
            fh.write(json.dumps(row) + "\n")

    def _launch(self, prompt, rows, shape, model, job=None):
        job = {} if job is None else job
        job.update(future=None, schema=shape)
        def asked():
            try:
                if not self.closed:
                    job["future"] = self.s2.ask(prompt, [contact(rows, 2)], thread=None, schema=shape, effort="low", model=model, scale=1)
            except Exception as error:
                job["future"] = Future()
                job["future"].set_exception(error)
        self.pool.submit(asked)
        return job

    def root(self, eid):
        return self.config.get("roots", {}).get(eid, eid)

    def _window(self, env, episode):
        events = [] if env in self.dead else self.config["events"]
        highest = max((j for j, e in enumerate(events) if (env, episode, self.root(e["id"])) in self.confirmed), default=-1)
        return [e for j, e in enumerate(events) if j <= highest + 3 and (env, episode, self.root(e["id"])) not in self.confirmed]

    def offer(self, frames, tick, clear, died=None):
        self.dead = (self.dead | set(np.flatnonzero(died).tolist()) if died is not None else self.dead) - set(np.flatnonzero(clear).tolist())
        now, self.tick = time.monotonic(), int(tick)
        self.first_tick = self.tick if self.first_tick is None else self.first_tick
        self._poll(now)
        for i in range(self.n):
            if not self.seen_episode[i] or clear[i]:
                self.episode[i] += int(self.seen_episode[i])
                self.seen_episode[i], self.fresh[i] = True, []
                self.episode_order.append((i, int(self.episode[i])))
                self.frames[i] = deque(r for r in self.frames[i] if r[0] >= self.episode[i] - 2)
            if tick % 10 == 0:
                row = (int(self.episode[i]), int(tick), self.pool.submit(jpeg, frames[i].copy()), now)
                self.frames[i].append(row)
                self.fresh[i].append(row)
                self.stored += 1
            active = self._window(i, int(self.episode[i]))
            while active and len(self.fresh[i]) >= 8:
                batch, self.fresh[i] = self.fresh[i][:8], self.fresh[i][8:]
                self.waiting.append({"env": i, "episode": batch[0][0], "rows": batch, "wall": batch[-1][3]})
            self.fresh[i] = self.fresh[i][-7:]
        self._dispatch(now)
        if not self.first_wake and any(len([r for r in self.frames[i] if r[0] == self.episode[i]]) >= 60 for i in range(self.n)):
            self.first_wake, self.wake = True, True
        self.wake |= bool(self.last_director and now - self.last_director >= self.every)
        self._start_director(now)
        self._frontier_changed()
        if now - self.last_promise >= self.promise_every:
            self.last_promise = now
            self._start_promise()
        self._start_fit()

    def _dispatch(self, now):
        self.strips_dropped += sum(now - s["wall"] > self.max_age for s in self.waiting)
        self.waiting = [s for s in self.waiting if now - s["wall"] <= self.max_age]
        while self.waiting and len(self.clerks) < self.flight:
            strip = self.waiting.pop()
            events = self._window(strip["env"], strip["episode"])
            if not events:
                continue
            text = "\n".join(f"{j + 1}. {e['id']}: {e['text']} Question: {e['question']}" for j, e in enumerate(events))
            shape = schema({"id": {"enum": [e["id"] for e in events]}, "answer": {"enum": ["yes", "no", "unsure"]}, "frame": {"type": ["integer", "null"], "minimum": 1, "maximum": 8}}, "events", len(events))
            self._launch(CLERK.format(brief=self.game["brief"], events=text), [(r[2], f"#{j + 1}") for j, r in enumerate(strip["rows"])], shape, self.clerk, strip)
            strip["events"], strip["sent"] = events, now
            self.clerks.append(strip)
            self.strips_sent, self.watched = self.strips_sent + 1, self.watched + 8

    def _poll(self, now):
        with self.gate:
            live = {e["id"] for e in self.config["events"]}
            for jobs, kind in ((self.clerks, "clerk"), (self.seconds, "second"), (self.promise_jobs, "promise")):
                for job in [j for j in jobs if j.get("future") is not None and j["future"].done()]:
                    jobs.remove(job)
                    answer = valid(job["future"], job["schema"])
                    if answer is None:
                        self.promise_failed += kind == "promise"
                        self.strips_failed += kind != "promise"
                        continue
                    if kind == "clerk":
                        for row in answer["events"]:
                            if row["answer"] != "yes" or (job["env"], job["episode"], self.root(row["id"])) in self.confirmed or row["id"] not in live:
                                continue
                            event = next(e for e in job["events"] if e["id"] == row["id"])
                            second = self._launch(SECOND.format(brief=self.game["brief"], **event), [(r[2], f"#{j + 1}") for j, r in enumerate(job["rows"])], SECOND_SCHEMA, self.second)
                            second.update(strip=job, event=event, frame=row["frame"], sent=now)
                            self.seconds.append(second)
                    elif kind == "second":
                        strip, event = job["strip"], job["event"]
                        if answer["answer"] != "yes":
                            self.reject_count[event["id"]] += 1
                            row, collection = {"id": event["id"], "strip": strip, "frame": job["frame"]}, self.rejected
                        else:
                            key = (strip["env"], strip["episode"], self.root(event["id"]))
                            if key in self.confirmed or event["id"] not in live:
                                continue
                            self.wake |= not self.ticks[key[2]]
                            self.confirmed.add(key)
                            shown = strip["rows"][job["frame"] - 1]
                            target = (strip["env"] + self.n // 2) % self.n if "events" in self.shuffle else strip["env"]
                            self.credit_late += not self.credit(target, shown[1], self.weight)
                            row = {"env": strip["env"], "episode": strip["episode"], "tick": shown[1], "id": event["id"], "clerk_secs": job["sent"] - strip["sent"], "second_secs": now - job["sent"]}
                            self._append("confirmed.jsonl", row)
                            self.ticks[key[2]].append(shown[1])
                            self.ages.append(now - strip["wall"])
                            row, collection = row | {"frame": shown[2]}, self.confirmations
                        collection.append(row)
                        collection[:] = [r for r in collection if r["id"] != event["id"]] + [r for r in collection if r["id"] == event["id"]][-48:]
                    else:
                        for row in answer["frames"]:
                            out = {"event": job["event"], "uid": job["cells"][row["frame"] - 1], "label": row["label"]}
                            self.promise_rows.append(out)
                            self._append("promise.jsonl", out)
        if self.direct_job is not None and self.direct_job.done():
            self.director_failed += int(self.direct_job.exception() is not None)
            self.direct_job = None
        if self.fit_job is not None and self.fit_job.done():
            try:
                event, weights, head = self.fit_job.result()
                if weights is not None and event == self.frontier_id:
                    now_ = self.cells.promise[:self.cells.size].cpu().tolist()
                    values = [weights.get(uid, now_[i]) for i, uid in enumerate(self.cells.uid[:self.cells.size].cpu().tolist())]
                    self.cells.promise[:self.cells.size] = torch.tensor(values, device=self.cells.promise.device)
                    self.cells.head = tuple(v.to(self.cells.promise.device) for v in head)
                    self.promise_fits += 1
            except Exception:
                self.promise_failed += 1
            self.fit_job = None

    def _frontier_changed(self):
        recent = set(self.episode_order[-50:])
        event = next((e for e in self.config["events"] if sum((i, ep, self.root(e["id"])) in self.confirmed for i, ep in recent) / max(1, len(recent)) < 0.2), None)
        eid = self.root(event["id"]) if event else None
        if eid != self.frontier_id:
            self.frontier_id, self.fit_at = eid, 0
            self.cells.promise[:self.cells.size], self.cells.head = 1.0, None
        return event

    def _start_promise(self):
        event = self._frontier_changed()
        if event is None or not self.cells.size:
            return
        labelled = {r["uid"] for r in self.promise_rows if r["event"] == self.frontier_id}
        pending = {uid for j in self.promise_jobs if j["event"] == self.frontier_id for uid in j["cells"]}
        uids = self.cells.uid[:self.cells.size].cpu().tolist()
        ids = [uids[i] for i in self.cells.count[:self.cells.size].argsort().cpu().tolist() if uids[i] in self.cells.jpg and uids[i] not in labelled | pending][:32]
        for start in range(0, len(ids), 4):
            cells = ids[start:start + 4]
            shape = schema({"frame": {"type": "integer", "minimum": 1, "maximum": len(cells)}, "label": {"enum": ["toward", "sink", "neither"]}}, "frames", len(cells))
            prompt = PROMISE.format(brief=self.game["brief"], text=event["text"], sinks="".join(f"; for example: {s}" for s in self.config["sinks"]))
            job = self._launch(prompt, [(self.cells.jpg[uid], f"#{j + 1} uid={uid}") for j, uid in enumerate(cells)], shape, self.clerk)
            job.update(event=self.frontier_id, cells=cells)
            self.promise_jobs.append(job)
            self.promise_sent += 1

    def _start_fit(self):
        if self.fit_job is not None or self.frontier_id is None:
            return
        uids = self.cells.uid[:self.cells.size].cpu().tolist()
        mapping = {uid: i for i, uid in enumerate(uids)}
        labels = {mapping[r["uid"]]: {"sink": 0, "neither": 1, "toward": 2}[r["label"]] for r in self.promise_rows if r["event"] == self.frontier_id and r["uid"] in mapping}
        if len(labels) < 60 or len(labels) <= self.fit_at:
            return
        self.fit_at = len(labels)
        labels = dict(zip(labels, self.rng.permutation(list(labels.values())))) if "promise" in self.shuffle else labels
        self.fit_job = background(self._fit, self.frontier_id, self.cells.protos[:self.cells.size].detach().float().cpu().clone(), labels, uids)

    @staticmethod
    def _fit(event, x, labels, uids):
        ids = np.random.default_rng(len(labels)).permutation(sorted(labels))
        held, train = ids[:len(ids) // 5], ids[len(ids) // 5:]
        y, truth, z = torch.tensor([labels[int(i)] for i in train]), torch.tensor([labels[int(i)] for i in held]), F.normalize(x, dim=1)
        w, b = torch.zeros(z.shape[1], 3, requires_grad=True), torch.zeros(3, requires_grad=True)
        opt = torch.optim.Adam((w, b), 0.05, weight_decay=1e-3)
        for _ in range(300):
            loss = F.cross_entropy(z[train] @ w + b, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        pred = (z @ w + b).argmax(1)
        accepted = float((pred[held] == truth).float().mean()) > float((truth == torch.bincount(y, minlength=3).argmax()).float().mean())
        weights = {uid: (0.0, 1.0, 2.0)[labels.get(i, int(pred[i]))] for i, uid in enumerate(uids)} if accepted else None
        return event, weights, (w.detach(), b.detach(), torch.tensor([0.0, 1.0, 2.0]))

    def _start_director(self, now):
        if self.wake and self.direct_job is None and (not self.last_director or now - self.last_director >= 300):
            self.wake, self.last_director, self.direct_job = False, now, background(self._direct)

    def _direct(self):
        self.audited, self.looked, self.guarded = set(), False, False
        notes = (self.dir / "notes.md").read_text() if (self.dir / "notes.md").exists() else ""
        thread = self.s2.thread(instructions=ROLE.format(brief=self.game["brief"]) + "\n" + TOOLS, model=self.director)
        text, frames = f"NOTES:\n{notes[:4096]}\nEVENTS AND SINKS:\n{json.dumps(self.config)}\nSTATS:\n{json.dumps(self._director_stats())}", []
        for _ in range(12):
            if self.closed:
                break
            future = self.s2.ask(text, frames, thread=thread, schema=TOOL_SCHEMA, effort="high", model=self.director, scale=1)
            future.result(getattr(self.s2, "timeout", 120) + 10)
            answer = valid(future, TOOL_SCHEMA)
            self.director_calls += 1
            if answer is None:
                self.director_failed += 1
                break
            text, image = self._tool(answer["tool"], {k: v.strip() if isinstance(v, str) else v for k, v in answer["args"].items() if v is not None})
            if answer["tool"] == "done":
                break
            text, frames = f"Tool result:\n{text}", [image] if image is not None else []

    def _tool(self, tool, args):
        if tool == "stats":
            return json.dumps(self._director_stats()), None
        if tool in ("sheet", "strip", "frontier"):
            if tool == "sheet":
                self.looked = True
                what = args.get("what", "")
                if what.startswith("event:"):
                    self.audited.add(what.split(":", 1)[1])
                rows = self._sheet_rows(what)
            elif tool == "strip":
                rows = self._strip_rows(args.get("env"), args.get("episode"), args.get("tick"))
            else:
                uids, counts = self.cells.uid[:self.cells.size].cpu().tolist(), self.cells.count[:self.cells.size].cpu().tolist()
                labels = {r["uid"]: r["label"] for r in self.promise_rows if r["event"] == self.frontier_id}
                order = np.argsort(counts)[::-1] if args.get("what") == "common" else np.argsort(counts)
                rows = [(self.cells.jpg[uids[i]], f"uid={uids[i]} count={counts[i]:.0f} label={labels.get(uids[i], 'none')}") for i in order if uids[i] in self.cells.jpg][:12]
            return f"{len(rows)} frames", self.pool.submit(contact, rows, 2 if tool == "strip" else 3).result()
        if tool == "note":
            if not isinstance(args.get("text"), str):
                return "error: text must be a string", None
            (self.dir / "notes.md").write_text(args["text"].encode("utf-8")[:4096].decode("utf-8", errors="ignore"))
            return "saved", None
        if tool == "set_events":
            try:
                self._set_events(args)
                return f"saved version {self.config['version']}", None
            except ValueError as error:
                return f"error: {error}", None
        return str(args.get("summary", "done"))[:1000], None

    def _set_events(self, args):
        if not self.looked:
            raise ValueError("look at a sheet of own frames before setting events")
        events, sinks = args.get("events"), args.get("sinks")
        if not isinstance(events, list) or len(events) > 16 or not isinstance(sinks, list):
            raise ValueError("events must be a list of at most 16 and sinks a list")
        ids = set()
        for e in events:
            if not isinstance(e, dict) or set(e) != {"id", "text", "question"} or any(not isinstance(v, str) or not v.strip() for v in e.values()):
                raise ValueError("each event needs non-empty id, text, question")
            if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", e["id"]) or e["id"] in ids:
                raise ValueError("ids must be unique lowercase identifiers")
            if e["id"] in self.known and e != self.known[e["id"]]:
                raise ValueError(f"id {e['id']} is immutable; use a new id")
            ids.add(e["id"])
        if any(not isinstance(s, str) or not s.strip() for s in sinks):
            raise ValueError("sinks must be non-empty strings")
        removed = [e["id"] for e in self.config["events"] if e["id"] not in ids and any(k[2] == self.root(e["id"]) for k in self.confirmed)]
        if removed:
            if self.guarded or len(removed) > 1 or removed[0] not in self.audited or not isinstance(args.get("reason"), str) or not args["reason"].strip():
                raise ValueError("one confirmed edit per wake requires its event sheet and a reason")
            self.guarded = True
        with self.gate:
            old = self.config["events"]
            roots = self.config.get("roots", {}) | {e["id"]: self.root(old[j]["id"]) for j, e in enumerate(events) if j < len(old) and old[j]["id"] not in ids and e["id"] not in {o["id"] for o in old}}
            self.config = {"version": self.config["version"] + 1, "events": events, "sinks": sinks, "roots": roots}
            self.known.update({e["id"]: dict(e) for e in events})
            self._write_events()

    def _sheet_rows(self, what):
        if isinstance(what, str) and what.startswith(("event:", "rejected:")):
            kind, eid = what.split(":", 1)
            if kind == "event":
                return [(r["frame"], f"env={r['env']} ep={r['episode']} tick={r['tick']}") for r in self.confirmations if r["id"] == eid][-12:]
            return [(r["strip"]["rows"][r["frame"] - 1][2], f"env={r['strip']['env']} ep={r['strip']['episode']} tick={r['strip']['rows'][r['frame'] - 1][1]}") for r in self.rejected if r["id"] == eid][-12:]
        pool = [(data, f"env={i} ep={ep} tick={tick}", wall) for i in range(self.n) for ep, tick, data, wall in list(self.frames[i]) if what != "before_end" or ep < self.episode[i]]
        if what == "random":
            pool = [pool[int(j)] for j in self.rng.choice(len(pool), min(12, len(pool)), replace=False)] if pool else []
        return [(r[0], r[1]) for r in sorted(pool, key=lambda r: r[2])[-12:]] if what in ("recent", "before_end", "random") else []

    def _strip_rows(self, env, episode, tick):
        if not all(isinstance(v, int) for v in (env, episode, tick)) or not 0 <= env < self.n:
            return []
        rows = [r for r in list(self.frames[env]) if r[0] == episode]
        start = next((j for j, r in enumerate(rows) if r[1] == tick), None)
        return [(r[2], f"#{j + 1} env={env} ep={episode} tick={r[1]}") for j, r in enumerate(rows[start:start + 8])] if start is not None else []

    def _director_stats(self):
        recent, before = set(self.episode_order[-50:]), set(self.episode_order[:-50])
        events = {e["id"]: {"last50": sum((i, ep, self.root(e["id"])) in self.confirmed for i, ep in recent),
            "before": sum((i, ep, self.root(e["id"])) in self.confirmed for i, ep in before),
            "median_tick": float(np.median(self.ticks[self.root(e["id"])])) if self.ticks[self.root(e["id"])] else None, "rejected": self.reject_count[e["id"]]} for e in self.config["events"]}
        labels = {r["uid"]: r["label"] for r in self.promise_rows if r["event"] == self.frontier_id}
        return self.stats() | {"events": events, "last50_episodes": len(recent), "before_episodes": len(before), "cells": self.cells.size,
            "sink_share": list(labels.values()).count("sink") / max(1, len(labels)), "toward_share": list(labels.values()).count("toward") / max(1, len(labels)),
            "ticks_per_second": (self.tick - (self.first_tick or 0)) / max(1e-6, time.monotonic() - self.started)}

    def stats(self):
        ages = np.asarray(self.ages) if self.ages else np.zeros(1)
        return {"events_confirmed": len(self.confirmed), "credit_late": self.credit_late, "strips_sent": self.strips_sent, "strips_dropped": self.strips_dropped, "strips_failed": self.strips_failed,
            "label_age_p50": round(float(np.median(ages)), 3), "label_age_p90": round(float(np.percentile(ages, 90)), 3), "watched_share": round(self.watched / max(1, self.stored), 4),
            "promise_labels": len(self.promise_rows), "promise_failed": self.promise_failed, "promise_fits": self.promise_fits,
            "director_calls": self.director_calls, "director_failed": self.director_failed}

    def close(self):
        self.closed = True
        self.pool.shutdown(wait=False, cancel_futures=True)
        if hasattr(self.s2, "close"):
            self.s2.close()
