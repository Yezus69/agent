"""A slow strong mind beside a fast body. Now and then it sees a picture, thinks for some seconds and says where to go and what to do; the body goes on playing and never waits.
Which mind it is makes no difference to the body: a small one, a strong one, later one at home. All get the same words, whatever the game, and answer in the same few lines of JSON."""
import base64
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from collections import Counter

import cv2

from yard.home import Home
from yard.sheet import BIG, HIGH, WIDE
from yard.stage import PAD

SHEET, NOTES = 30, 12  # so many answers in one talk, then a fresh one that begins with the mind's own notes: old pictures cost and do not help; so many notes are kept
PATIENCE = 15.0  # seconds: an answer that takes longer is about a picture the body does not remember any more. Then the talk is given up and a new one begun
# spots are counted in the dots of the sheet: counted from 0 to 1000 the same minds pointed worse (23 December: haiku 0.30 -> 0.43, sonnet 0.40 -> 0.58, opus 0.55 -> 0.65 right)
SIDES = ["ahead", "ahead right", "right", "behind right", "behind", "behind left", "left", "ahead left"]  # each an eighth of a turn further to the right
FAR = 8.0  # body heights: how far one is sent toward what is not in the picture

PROMPT = f"""You sit beside a child who holds the gamepad of a video game. The child is quick: ten times a second it looks and presses, and it runs, jumps, climbs, dodges and fights by itself. But it understands little and plans nothing. You are the grown-up. You look, read, understand, remember, and tell it where to go and what to do.

You are slow. The game does not wait: your answer reaches the child some seconds after the picture was taken, and the child has moved on by then. So do not steer every step. Say what will still be right in a few seconds.

What you are shown. The big picture (y from 0 to {BIG}) is what the child sees now. The three small ones under it (y from {BIG} to {HIGH}) show what it last saw to its left, behind it and to its right; black: it has not looked there in the last seconds.

Pointing. You point at a spot in what you have just been shown: [x, y], x from 0 at the left edge to {WIDE} at the right edge, y from 0 at the top to {HIGH} at the bottom. A spot in a small picture is as good as one in the big one: the child remembers where that was. The spot stays where it is in the world while the child runs there, even when it is no longer in the picture. So:
- Point at the world: at the ground where the child shall stand next, or at the very thing it shall reach or touch. Never at writing, icons, bars, maps or arrows that lie over the picture: they are not in the world. Not at the figure the child plays: that means standing still.
- Show the way, not only its first step: up to 4 spots, one after the other, [[x, y], [x, y], ...]. The child runs from each straight to the next without waiting for you, and until you speak again it has nothing else; so show as much of the way as you can see. Between two spots nothing may stand in the way: no wall, no closed door, no drop it cannot jump. Put a spot at every corner, opening or edge the way goes round or through. One spot is enough if the thing you want is near and in plain sight.
- If the way begins in none of the four pictures, say a direction instead of a spot (also as the last of several, if the way goes on where no picture shows it): "left", "right", "behind", "ahead", or "ahead left" and so on. The child then turns there and goes some steps.

Buttons. How to run, jump and dodge the child knows. But a button that is wanted for a reason only you see (talk, read on, open, take, throw, use, begin) you ask for by its name in "press": the name alone is pressed once, at once; the name and then "there" once, when the child has come to your spot. Words do not press anything, only this does. To have it pressed again, ask again. If its own jumping or hitting does harm (along a narrow edge, into a door that wants to be walked into, past something that must not be touched) say "hands off" in "press": until your next answer it then presses nothing and only walks.

What to do. Find out from the booklet and from what is written on the screen what the game wants now, and find it. If you do not know where it is, explore: through openings, along paths, toward what stands out, to places the child has not been, and do not send it back where nothing was. If somebody speaks or a menu stands in the way, press the button that goes on, again and again until it is gone.
Look whether your last order did any good. The child tells you how far it still is from your spot. If it comes no nearer, something blocks it: look for what, and choose another way round or tell it to jump, climb or open. If it is there and nothing has happened, the spot was wrong or a button has to be pressed there. Do not give an order again that has already failed twice.

Answer with one JSON object and nothing else, as short as you can, for every word costs time:
{{"sees": "what matters in the picture and what has changed, at most 12 words",
 "after": "what you are after now, at most 6 words",
 "say": "one line to the child in plain words, at most 8 words: what to do, and with what",
 "press": the name of a button, or that name and "there", or "hands off", else null,
 "go": [[x, y], ...] or a direction or "same" (your last spots still hold) or "stay" (do it here, go nowhere),
 "end": [x, y] of the thing you are after in the end if it is in the picture, "same" if you pointed at it before and it still holds, else null,
 "note": "something to remember later: a place, a thing learned, a way that failed; else empty"}}"""


# ---- ways to reach a mind. Each has up(): it gets ready, ask(text, jpg) -> what it says, stop(), close(), and spent: words in (new, and read again from its memory), words out
class Line:
    """A helper program that stays up and is spoken to in lines of JSON, so nothing has to start for a question. It lives in an empty room, knows nothing of this session and may only answer."""

    def __init__(self, cmd, **more):
        self.room, self.n, self.spent, self.said = tempfile.mkdtemp(prefix="player_"), 0, Counter(), ""  # not in the work folder: its path names people
        env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC"))}
        self.p = subprocess.Popen(cmd, cwd=self.room, env=dict(env, **more), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.stop = self.p.kill

    def up(self):
        pass

    def put(self, **row):
        self.p.stdin.write(json.dumps(row) + "\n")
        self.p.stdin.flush()

    def rows(self):
        for l in self.p.stdout:
            if l.startswith("{"):
                yield json.loads(l)
        raise RuntimeError("the mind's program has ended")

    def call(self, method, **params):
        self.n += 1
        self.put(jsonrpc="2.0", id=self.n, method=method, params=params)
        for r in self.rows():
            if r.get("id") == self.n and "method" not in r:
                if "error" in r:
                    raise RuntimeError(f"{method}: {str(r['error'])[:300]}")
                return r["result"]
            self.hear(r)

    def hear(self, r):
        """Whatever it asks for on its own, a tool or a permission, it does not get"""
        if "id" in r and "method" in r:
            self.spent["asked for a tool"] += 1
            self.put(jsonrpc="2.0", id=r["id"], error=dict(code=-32000, message="Only answer."))

    def close(self):
        self.p.kill(), self.p.wait()
        shutil.rmtree(self.room, ignore_errors=True)


class Claude(Line):
    def __init__(self, model, think):
        super().__init__(["claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose", "--safe-mode", "--tools", "", "--strict-mcp-config", "--no-session-persistence", "--model", model, "--effort", "low" if think == "off" else think, "--system-prompt", PROMPT],
                         CLAUDE_CODE_DISABLE_ADVISOR_TOOL="1", CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1", **(dict(CLAUDE_CODE_DISABLE_THINKING="1") if think == "off" else {}))  # without the first a small mind may ask a stronger one

    def ask(self, text, jpg=None):
        self.put(type="user", message=dict(role="user", content=[dict(type="image", source=dict(type="base64", media_type="image/jpeg", data=jpg))] * bool(jpg) + [dict(type="text", text=text)]))
        r = next(r for r in self.rows() if r["type"] == "result")
        u = r.get("usage", {})
        self.spent.update(new=u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0), again=u.get("cache_read_input_tokens", 0), out=u.get("output_tokens", 0))
        self.spent["dollars"] = r.get("total_cost_usd") or 0.0  # it counts them up itself
        return r.get("result") or ""


class Codex(Line):
    OFF = ("shell_tool", "unified_exec", "multi_agent", "apps", "plugins", "memories", "goals", "image_generation", "browser_use", "computer_use", "hooks", "in_app_browser")

    def __init__(self, model, think):
        super().__init__(["codex", "app-server"])
        self.model, self.think = model, "low" if think == "off" else think

    def up(self):
        self.call("initialize", clientInfo=dict(name="player", title=None, version="1"), capabilities=dict(experimentalApi=True, requestAttestation=False))
        self.put(jsonrpc="2.0", method="initialized")
        self.id = self.call("thread/start", model=self.model, cwd=self.room, approvalPolicy="never", sandbox="read-only", ephemeral=True, baseInstructions=PROMPT, developerInstructions="",
                            config=dict({f"features.{k}": False for k in self.OFF}, model_reasoning_effort=self.think, web_search="disabled", include_environment_context=False, include_permissions_instructions=False, include_apps_instructions=False, project_doc_max_bytes=0))["thread"]["id"]

    def hear(self, r):
        super().hear(r)
        m, q = r.get("method"), r.get("params", {})
        if m == "item/completed" and q["item"]["type"] == "agentMessage":
            self.said = q["item"]["text"]
        elif m == "thread/tokenUsage/updated":
            u = q["tokenUsage"]["last"]
            self.spent.update(new=u["inputTokens"] - u["cachedInputTokens"], again=u["cachedInputTokens"], out=u["outputTokens"])
        self.over = m == "turn/completed"

    def ask(self, text, jpg=None):
        self.said, self.over, rows = "", False, self.rows()
        self.call("turn/start", threadId=self.id, effort=self.think, input=[dict(type="image", url=f"data:image/jpeg;base64,{jpg}")] * bool(jpg) + [dict(type="text", text=text, text_elements=[])])
        while not self.over:
            self.hear(next(rows))
        return self.said


class Agy(Line):
    def __init__(self, model, think):
        super().__init__(["agy", "acp", "--include-default-customizations=false"])
        self.model = f"{model}-{'low' if think == 'off' else think}"

    def up(self):
        self.call("initialize", protocolVersion=1, clientCapabilities={}, clientInfo=dict(name="player", version="1"))
        self.id, self.first = self.call("session/new", cwd=self.room, mcpServers=[])["sessionId"], PROMPT + "\nUse no tools, only answer.\n\n"
        self.call("session/set_model", sessionId=self.id, modelId=self.model)

    def hear(self, r):
        super().hear(r)
        u = r.get("params", {}).get("update", {})
        self.said += u["content"].get("text", "") if u.get("sessionUpdate") == "agent_message_chunk" else ""
        self.spent["used a tool"] += u.get("sessionUpdate") == "tool_call"

    def ask(self, text, jpg=None):
        self.said = ""
        u = self.call("session/prompt", sessionId=self.id, prompt=[dict(type="image", mimeType="image/jpeg", data=jpg)] * bool(jpg) + [dict(type="text", text=self.first + text)]).get("usage") or {}
        self.first = ""
        self.spent.update(new=u.get("inputTokens", 0), again=u.get("cachedReadTokens", 0), out=u.get("outputTokens", 0))
        return self.said


class Local:
    """A model behind any address that speaks as OpenAI's does (llama.cpp, vLLM, ollama): MIND_URL, MIND_MODEL, MIND_KEY. It keeps nothing: all that was said goes along each time, with the last three pictures only."""

    def __init__(self, model, think):
        self.url, self.model, self.think, self.spent, self.talk = os.environ.get("MIND_URL", "http://localhost:8000/v1"), os.environ.get("MIND_MODEL", model), think, Counter(), [dict(role="system", content=PROMPT)]

    def ask(self, text, jpg=None):
        for old in [m for m in self.talk if isinstance(m["content"], list)][:-2]:
            old["content"] = old["content"][-1]["text"]
        self.talk.append(dict(role="user", content=[dict(type="image_url", image_url=dict(url=f"data:image/jpeg;base64,{jpg}")), dict(type="text", text=text)] if jpg else text))
        body = dict(model=self.model, messages=self.talk, max_tokens=400 if self.think == "off" else 4000, chat_template_kwargs=dict(enable_thinking=self.think != "off"), **({} if self.think == "off" else dict(reasoning_effort=self.think)))
        r = json.load(urllib.request.urlopen(urllib.request.Request(self.url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('MIND_KEY', 'none')}"}), timeout=PATIENCE))
        self.talk.append(dict(role="assistant", content=r["choices"][0]["message"]["content"] or ""))
        self.spent.update(new=r.get("usage", {}).get("prompt_tokens", 0), out=r.get("usage", {}).get("completion_tokens", 0))
        return self.talk[-1]["content"]

    def close(self):
        pass

    up = stop = close


MINDS = dict(haiku=(Claude, "haiku"), sonnet=(Claude, "sonnet"), opus=(Claude, "opus"), astra=(Codex, "gpt-6.3-astra"), neon=(Agy, "gemini-4-neon"), local=(Local, "local"), home=(Home, "ours"))  # home: taught in the practice games (yard/home.py); HOME_MIND: what it learned, HOME_CARD: where it runs


# ---- what goes to and fro
def in_time(talk, do, patience=PATIENCE):
    """Do that with this talk. If it takes too long the talk's program is stopped, which is the same as broken"""
    bell = threading.Timer(patience, talk.stop)
    bell.start()
    try:
        return do()
    finally:
        bell.cancel()


def begin(name, think):
    """A new talk with this mind, awake and with its instructions laid ready"""
    kind, model = MINDS[name]
    talk = kind(model, think)
    try:
        in_time(talk, lambda: (talk.up(), talk.ask("The game is about to begin. Answer only {} now.")), 60)
    except Exception:  # whatever it is that broke
        talk.close()
        raise
    return talk


def picture(rgb):
    """The sheet as a mind gets it: a jpg in letters"""
    return base64.b64encode(cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()).decode()


def opening(book):
    """The booklet, the same words the body gets"""
    return f"The game: {book.get('title', '')}. Its booklet: {book.get('manual', '')}\nThe buttons: {'; '.join(f'{k.upper()}: {v}' for k, v in book.get('buttons', {}).items())}\nThe child knows this too.\n\n"


def understood(text):
    """What a mind said -> sees, after, say, note as text; press as (a button's name, whether only there) or None; go and end as ("at", (right, down)) shares of the picture, ("way", radians to the right, body heights), "same", "stay", or None: no place; go is a list of them, to be gone to one after the other. None if it cannot be read"""
    try:
        d = json.loads(re.search(r"\{.*\}", text, re.S)[0])
    except (TypeError, ValueError):
        return None

    def place(p):
        if isinstance(p, list) and len(p) == 2 and all(isinstance(x, (int, float)) for x in p):
            return "at", (min(0.999, max(0.0, p[0] / WIDE)), min(0.999, max(0.0, p[1] / HIGH)))
        p = " ".join(re.findall(r"[a-z]+", p.lower())) if isinstance(p, str) else p
        return ("way", SIDES.index(p) * math.pi / 4, FAR) if p in SIDES else None if p in ("none", "null", None) else p if p == "stay" else "same"

    def way(p):
        """Several places one after the other, or what stands for them"""
        if isinstance(p, list) and p and all(isinstance(x, (list, str)) for x in p):
            legs = [q for x in p[:6] if isinstance(q := place(x), tuple)]
            return legs or "same"
        return [q] if isinstance(q := place(p), tuple) else q

    press = re.findall(r"[a-z_]+", str(d.get("press") or "").lower())
    return dict({k: str(d.get(k) or "").strip() for k in ("sees", "after", "say", "note")}, press=(press[0], "there" in press) if press and press[0] in PAD[4:] else None, quiet=press[:2] == ["hands", "off"], go=way(d.get("go")), end=place(d.get("end") if d.get("end") != "stay" else None))


class Mind(threading.Thread):
    """One mind beside one body, in a thread of its own. show() gives it the newest picture and returns at once; got() has the answers that count by now. As soon as one is in, the next question goes out with the newest picture.
    An answer counts only when as much game time has gone by as the thought took on the clock, and only then does the mind look up again: so it is as late as it would be, also in a game that runs slower than the clock."""

    def __init__(self, name, think="low"):
        super().__init__(daemon=True)
        self.who, self.book, self.now, self.answers, self.notes, self.last, self.due, self.over = (name, think), {}, None, [], [], "", 0, False
        self.new, self.spent, self.ready = threading.Condition(), Counter(), threading.Event()
        self.start()

    def show(self, sheet, t, report):
        """sheet: what is to be seen at tick t of the game (yard/sheet.py); it comes back with the answer. report: what the body feels, in words"""
        with self.new:
            self.now = sheet, t, report, time.perf_counter()
            self.new.notify()

    def got(self, t):
        """The answers that count from tick t on"""
        with self.new:
            out, self.answers = [a for a in self.answers if a["due"] <= t], [a for a in self.answers if a["due"] > t]
            self.now = None if out else self.now  # what the body told until now was of the order before these
        return out

    def _look(self):
        """The newest picture, but not before the last answer has become an order: else the body would tell of the spot before it"""
        with self.new:
            while not self.over and (self.answers or self.now is None or self.now[1] < self.due):
                self.new.wait(1.0)
            return self.now

    def _fresh(self, spare):
        """A new talk. If its program does not come up it is tried again and again: the body plays on alone meanwhile"""
        while not self.over:
            try:
                return spare.pop() if spare else begin(*self.who)
            except Exception:
                self.spent["did not come up"] += 1
                time.sleep(3)

    def run(self):
        spare, warm = [], None
        talk, told = self._fresh(spare), 0
        self.ready.set()
        while (now := self._look()) and not self.over:
            sheet, t, report, when = now
            text = (opening(self.book) if told == 0 else "") + (f"You have been at it for {t / 10:.0f} s already. Your notes so far: {' / '.join(self.notes) or 'none'}. Your last answer: {self.last}\n\n" if told == 0 and self.last else "") + f"[{t / 10:.0f} s] {report}"
            jpg = picture(sheet.picture())
            try:
                raw = in_time(talk, lambda: talk.ask(text, jpg))
            except Exception as e:  # its program, the line to it, an answer that is no answer: a new talk, from the notes
                raw, told = f"broke: {str(e)[:200]}", SHEET
            took, a = time.perf_counter() - when, understood(raw)
            with self.new:
                self.due = t + max(math.ceil(10 * took), 0 if a else 20)  # who only refuses is not asked ten times a second
                self.answers.append(dict(a or {}, fine=a is not None, t=t, sheet=sheet, took=round(took, 2), due=self.due, asked=text, raw=raw, jpg=jpg))
            if a:
                self.last = re.sub(r"\s+", " ", raw)
                self.notes += [a["note"]] * bool(a["note"] and a["note"] not in self.notes)
                del self.notes[:-NOTES]
            told += 1
            if told == SHEET - 4 and not spare:  # the next talk is made ready beside this one
                warm = threading.Thread(target=lambda: spare.append(self._fresh([])), daemon=True)
                warm.start()
            if told >= SHEET:
                self.spent += talk.spent
                talk.close()
                talk, told = self._fresh(spare), 0
        if warm:  # nothing is left behind
            warm.join()
        for x in [talk, *spare]:
            if x:
                self.spent += x.spent
                x.close()

    def close(self):
        with self.new:
            self.over = True
            self.new.notify()
