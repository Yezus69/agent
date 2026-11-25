import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

OFF = ("apps", "browser_use", "computer_use", "in_app_browser", "image_generation", "plugins", "multi_agent", "goals")
QUIET = "You are System 2 of a game-playing agent. Answer only with the requested JSON. Never run commands, never read or write files."


def binary():
    return shutil.which("codex") or str(Path.home() / ".local" / "bin" / "codex")


def parse(text):
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        m = re.search(r"[\[{].*[\]}]", text, re.S)
        try:
            return json.loads(m.group()) if m else None
        except ValueError:
            return None


class S2:
    def __init__(self, model="gpt-6.2-astra", effort="low", log=None, max_weekly=90, instructions=QUIET, workers=12, timeout=40.0, base=None, tier=None, limit=0, cool=120.0, budget=0):
        self.model, self.effort, self.log, self.max_weekly, self.instructions, self.timeout, self.base, self.tier = model, effort, log, max_weekly, instructions, timeout, base, tier
        self.limit, self.sems, self.cool, self.until, self.recent = limit, {}, cool, {}, {}
        self.lock, self.boot, self.closed = threading.Lock(), threading.Lock(), False
        self.dir = Path(tempfile.mkdtemp(prefix="s2_"))
        self.count, self.fails, self.streak, self.restarts, self.secs, self.weekly, self.capped = 0, 0, 0, 0, [], None, False
        self.budget, self.tokens, self.flying = int(budget), 0, 0
        self.pool = ThreadPoolExecutor(workers)
        self.start()
        self.meter()

    def start(self):
        cmd = [binary(), "app-server", "-c", 'web_search="disabled"', "-c", 'approval_policy="never"', "-c", 'sandbox_mode="read-only"', "-c", "notify=[]"]
        for f in OFF:
            cmd += ["--disable", f]
        env = dict(os.environ, CODEX_SQLITE_HOME=os.environ.get("CODEX_SQLITE_HOME", str(Path.home() / ".codex-s2-sqlite")), RUST_LOG=os.environ.get("RUST_LOG", "error"))
        for f in sorted(Path(env["CODEX_SQLITE_HOME"]).glob("logs_*.sqlite*")) if sum(f.stat().st_size for f in Path(env["CODEX_SQLITE_HOME"]).glob("logs_*.sqlite*")) > 2 ** 31 else ():
            try:
                f.unlink()
            except OSError:
                pass
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", bufsize=1, env=env, start_new_session=True)
        self.n, self.calls, self.turns, self.usage, self.tools = 0, {}, {}, {}, {}
        threading.Thread(target=self.read, args=(self.p, self.calls, self.turns), daemon=True).start()
        self.rpc("initialize", {"clientInfo": {"name": "couch-s2", "version": "1"}}).result(60)
        self.send({"jsonrpc": "2.0", "method": "initialized"})

    def restart(self):
        with self.boot:
            if self.streak < 5 or self.closed:
                return
            self.close(False)
            self.restarts, self.streak = self.restarts + 1, 0
            self.start()

    def send(self, o):
        with self.lock:
            self.p.stdin.write(json.dumps(o) + "\n")
            self.p.stdin.flush()

    def rpc(self, method, params):
        f = Future()
        with self.lock:
            self.n += 1
            i = self.n
            self.calls[i] = f
        self.send({"jsonrpc": "2.0", "id": i, "method": method, "params": params})
        return f

    def read(self, p, calls, turns):
        for line in p.stdout:
            try:
                o = json.loads(line)
            except ValueError:
                continue
            m, pr = o.get("method"), o.get("params") or {}
            if m is None and o.get("id") in calls:
                calls.pop(o["id"]).set_result(o)
            elif m is not None and "id" in o:
                try:
                    self.send({"jsonrpc": "2.0", "id": o["id"], "result": {"decision": "decline"}})
                except Exception:
                    pass
            elif m == "item/completed" and pr.get("threadId") in turns and (pr.get("item") or {}).get("type") == "agentMessage":
                turns[pr["threadId"]][1].append(pr["item"].get("text", ""))
            elif m == "item/completed" and pr.get("threadId") in turns and (pr.get("item") or {}).get("type") not in ("reasoning", "userMessage", None):
                self.tools.setdefault(pr["threadId"], []).append(pr["item"]["type"])
            elif m == "thread/tokenUsage/updated" and pr.get("threadId") in turns:
                self.usage[pr["threadId"]] = (pr.get("tokenUsage") or {}).get("last")
            elif m == "turn/completed" and pr.get("threadId") in turns:
                f, out = turns[pr["threadId"]]
                if not f.done():
                    f.set_result(out[-1] if out else None)
        for f in list(calls.values()):
            if not f.done():
                f.set_exception(RuntimeError("s2 server exited"))
        for f, _ in list(turns.values()):
            if not f.done():
                f.set_exception(RuntimeError("s2 server exited"))

    def spent(self):
        return bool(self.budget) and self.tokens + 25000 * (self.flying + 1) > self.budget

    def meter(self):
        try:
            r = self.rpc("account/rateLimits/read", {}).result(30)["result"]["rateLimits"]
            self.weekly = max((w or {}).get("usedPercent", 0) for w in (r.get("primary"), r.get("secondary")))
        except Exception:
            self.weekly = None
        return self.weekly

    def thread(self, instructions=None, model=None, cwd=None):
        p = {"model": model or self.model, "ephemeral": True, "approvalPolicy": "never", "sandbox": "read-only", "cwd": str(cwd or self.dir), "developerInstructions": instructions or self.instructions}
        p |= ({"baseInstructions": self.base} if self.base else {}) | ({"serviceTier": self.tier} if self.tier else {})
        r = self.rpc("thread/start", p).result(20)
        return r["result"]["thread"]["id"]

    def image(self, frame, scale=2):
        p = self.dir / f"{uuid.uuid4().hex}.jpg"
        f = frame if scale == 1 else cv2.resize(frame, (frame.shape[1] * scale, frame.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(p), np.ascontiguousarray(f[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 92])
        return p

    def ask(self, text, frames=(), thread=None, schema=None, effort=None, key=None, scale=2, model=None, cap=None, timeout=None):
        return self.pool.submit(self.encoded, text, list(frames), scale, thread, schema, effort, key, model, cap, timeout)

    def encoded(self, text, frames, scale, *rest):
        return self.call(text, [self.image(x, scale) if isinstance(x, np.ndarray) else Path(x) for x in frames], *rest)

    def cooling(self, model=None):
        return time.time() < self.until.get(model or self.model, 0.0)

    def call(self, text, paths, thread, schema, effort, key, model=None, cap=None, timeout=None):
        t0, tid, turn, ans, status, lane, used, tools, fly = time.time(), None, None, None, "error", model or self.model, None, [], 0
        sem = self.sems.setdefault(lane, threading.Semaphore(self.limit)) if self.limit else None
        if sem is not None:
            sem.acquire()
        try:
            if self.count and self.count % 100 == 0:
                self.meter()
            if (self.weekly or 0) >= (self.max_weekly if cap is None else cap):
                self.capped = True
                raise RuntimeError(f"codex weekly {self.weekly}% >= {self.max_weekly if cap is None else cap}%")
            if self.spent():
                self.capped = True
                raise RuntimeError(f"codex weekly: this run's budget of {self.budget} tokens is spent")
            self.flying, fly = self.flying + 1, 1
            tid = thread or self.thread(model=model)
            f = Future()
            self.turns[tid] = (f, [])
            params = {"threadId": tid, "input": [{"type": "text", "text": text, "text_elements": []}] + [{"type": "localImage", "path": str(p.resolve())} for p in paths], "effort": effort or self.effort} | ({"serviceTier": self.tier} if self.tier else {})
            if schema:
                params["outputSchema"] = schema
            r = self.rpc("turn/start", params).result(20)
            if "error" in r:
                raise RuntimeError(str(r["error"])[:200])
            turn = ((r.get("result") or {}).get("turn") or {}).get("id")
            raw = f.result(timeout or self.timeout)
            ans, status = parse(raw), "completed"
        except Exception as e:
            status = f"error: {type(e).__name__} {str(e)[:120]}"
        finally:
            self.flying -= fly
            if sem is not None:
                sem.release()
            for p in paths:
                if p.parent == self.dir:
                    p.unlink(missing_ok=True)
            if tid is not None:
                self.turns.pop(tid, None)
                used = self.usage.pop(tid, None)
                self.tokens += int((used or {}).get("totalTokens") or 0)
                tools = self.tools.pop(tid, [])
                if turn is not None and status != "completed":
                    try:
                        self.rpc("turn/interrupt", {"threadId": tid, "turnId": turn})
                    except Exception:
                        pass
                if not thread:
                    try:
                        self.rpc("thread/unsubscribe", {"threadId": tid})
                    except Exception:
                        pass
        dt = time.time() - t0
        self.count += 1
        self.fails += ans is None
        self.streak = 0 if status == "completed" else self.streak + ("TimeoutError" not in status and "codex weekly" not in status)
        self.recent[lane] = (self.recent.get(lane, []) + ["TimeoutError" in status])[-8:]
        if sum(self.recent[lane]) >= 4:
            self.until[lane], self.recent[lane] = time.time() + self.cool, []
        self.secs.append(dt)
        if self.log:
            with open(self.log, "a") as fh:
                fh.write(json.dumps({"key": key, "secs": round(dt, 2), "status": status, "answer": ans} | ({"tokens": used} if used else {}) | ({"tools": tools} if tools else {})) + "\n")
        if self.streak >= 5:
            try:
                self.restart()
            except Exception:
                pass
        return ans

    def stats(self):
        s = np.array(self.secs[-500:]) if self.secs else np.zeros(1)
        return {"s2_calls": self.count, "s2_fails": self.fails, "s2_restarts": self.restarts, "s2_p50": round(float(np.median(s)), 2), "s2_p90": round(float(np.percentile(s, 90)), 2), "s2_weekly": self.weekly,
                "s2_capped": self.capped, "s2_tokens": self.tokens}

    def close(self, final=True):
        self.closed = final
        if self.p.poll() is None:
            os.killpg(self.p.pid, signal.SIGTERM)
            try:
                self.p.wait(5)
            except subprocess.TimeoutExpired:
                os.killpg(self.p.pid, signal.SIGKILL)
                self.p.wait(5)

class Relay:
    """S2's surface for a teacher that answers through files (11-25: Astra's weekly meter sat at its cap and Claude agents in a workflow answered the same
    questions). ask() writes the question, its schema and its images to DIR/asks/<key>/ and returns, already done, the answer in DIR/answers/<key>.json when
    that file exists and None when it does not: a first pass writes the asks, the agents answer each into answers/, a second pass reads them."""

    def __init__(self, folder, log=None, **_):
        self.dir, self.log, self.tokens, self.weekly = Path(folder), log, 0, None
        for d in ("asks", "answers"):
            (self.dir / d).mkdir(parents=True, exist_ok=True)

    def ask(self, text, frames=(), schema=None, key=None, **_):
        name, done = re.sub(r"[^A-Za-z0-9_.-]", "_", str(key)), Future()
        got = self.dir / "answers" / f"{name}.json"
        if got.exists():
            done.set_result(parse(got.read_text()))
            if self.log:
                with open(self.log, "a") as fh:
                    fh.write(json.dumps({"key": key, "status": "relay", "answer": done.result()}) + "\n")
            return done
        d = self.dir / "asks" / name
        d.mkdir(parents=True, exist_ok=True)
        paths = []
        for i, x in enumerate(frames):
            out = d / f"{i}.jpg"
            if isinstance(x, np.ndarray):
                cv2.imwrite(str(out), np.ascontiguousarray(x[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 92])
            else:
                shutil.copyfile(x, out)
            paths.append(str(out.resolve()))
        (d / "ask.json").write_text(json.dumps({"key": key, "text": text, "schema": schema, "images": paths, "answer_to": str(got.resolve())}, indent=1))
        done.set_result(None)
        return done

    def meter(self):
        return None

    def stats(self):
        return {"relay_tokens": self.tokens}

    def close(self, final=True):
        pass
