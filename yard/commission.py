"""Order games from other houses' coding agents. python -m yard.commission astra lantern_house last_one ...   (or neon)
Each game gets its own room and one builder who works as long as it takes. Then the check is run once more from here; real faults go back into the same talk."""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from yard.stage import HOME, RUNS

WORK = HOME.parent
RULES = {"useG1Credits": False, "agentMode": "", "toolPermission": "request-review", "showThinking": False, "allowNonWorkspaceAccess": True,
         "permissions": {"allow": ["read_file(*)", "write_file(*)", "command(*)"], "deny": ["read_url(*)", "execute_url(*)", "download_url(*)", "mcp(*)", "unsandboxed(*)"]}}


def ask(who, room, text, before=None):
    """-> (what it answered, the thread to go on with)"""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC"))}
    (room / "notes").mkdir(exist_ok=True)
    n = len(list((room / "notes").glob("talk_*.jsonl")))
    log = room / "notes" / f"talk_{n}.jsonl"
    if who == "astra":
        cmd = ["codex", "exec", "-C", str(room), "-m", "gpt-6.3-astra", "-c", 'model_reasoning_effort="xhigh"', "-s", "danger-full-access", "--skip-git-repo-check", "--json"] + (["resume", before] if before else []) + ["-"]
        with open(log, "w") as f:
            subprocess.run(cmd, input=text, text=True, stdout=f, stderr=subprocess.STDOUT, cwd=room, env=env)
        rows = [json.loads(l) for l in open(log) if l.startswith("{")]
        thread = next((r.get("thread_id") for r in rows if r.get("type") == "thread.started"), before)
        said = [r["item"].get("text", "") for r in rows if r.get("type") == "item.completed" and r.get("item", {}).get("type") == "agent_message"]
        return (said or [""])[-1], thread
    cmd = ["agy", "--no-server", "--disable-slash-commands", "--settings", json.dumps(RULES), "--model", "gemini-4-neon-xhigh", "--output-format", "json", "--add-dir", str(room)] + (["--conversation", before] if before else []) + ["--print", text]
    with open(log, "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=room, env=env, stdin=subprocess.DEVNULL)
    rows = [json.loads(l) for l in open(log) if l.startswith("{")]
    return (rows[-1].get("response", ""), rows[-1].get("conversation_id", before)) if rows else ("", before)


def check(game, room):
    p = subprocess.run([sys.executable, "-m", "yard.check", game, "--room", str(room)], capture_output=True, text=True, cwd=WORK, stdin=subprocess.DEVNULL)
    return p.stdout[-5000:] + p.stderr[-800:]


def talked(room):
    """The thread of the last talk about this game."""
    for f in sorted((room / "notes").glob("talk_*.jsonl"), key=lambda f: -f.stat().st_mtime):
        for r in (json.loads(l) for l in open(f) if l.startswith("{")):
            if r.get("thread_id") or r.get("conversation_id"):
                return r.get("thread_id") or r["conversation_id"]


def build(who, game, mend="", join=0):
    """mend: goes on in the last talk with these words. join: a builder is already at work as this process; wait for it and go on from there."""
    room = Path(subprocess.run([str(WORK / "yard/studio.sh"), game], capture_output=True, text=True, check=True).stdout.strip())
    brief = json.load(open(RUNS / "briefs/syllabus.json"))[game]
    text = (HOME / "BUILDER.md").read_text().replace("{brief}", brief).replace("{room}", str(room)).replace("{name}", game).replace("{work}", str(WORK)).replace("{runs}", str(RUNS))
    t0, thread = time.time(), talked(room) if mend or join else None
    say = lambda *a: print(time.strftime("%H:%M"), who, game, *a, flush=True)
    say("starts" if not join else f"joined {join}")
    for k in range(6):
        if join and k == 0:
            while Path(f"/proc/{join}").exists():
                time.sleep(5)
            answer, thread = "", talked(room)
        else:
            answer, thread = ask(who, room, mend if mend and k == 0 else text, thread)
        (room / "notes" / f"answer_{int(time.time())}.md").write_text(answer or "")
        got = check(game, room)
        (room / "notes" / f"check_{int(time.time())}.txt").write_text(got)
        fine = "NOTHING WRONG" in got
        say(f"handed in after {(time.time() - t0) / 60:.0f} min:", "fine" if fine else got[got.find("WRONG:") :][:400].replace("\n", " "))
        if fine or not thread:
            break
        text = f"The check, run again from outside, still finds real faults:\n\n{got}\n\nFind the cause and mend it properly, without making the game emptier or easier. What stands under 'only so that you know' is for your own judgement. Take the time you need, look at the pictures again, and finish."
    say("finished")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("who", choices=["astra", "neon"])
    a.add_argument("games", nargs="+")
    a.add_argument("--at-once", type=int, default=4)
    a.add_argument("--mend", default="", help="goes on in the last talk about the game, with these words")
    a.add_argument("--join", type=int, default=0, help="the builder of the first game is already at work as this process")
    q = a.parse_args()
    with ThreadPoolExecutor(q.at_once) as pool:
        list(pool.map(lambda g: build(q.who, g, q.mend, q.join if g == q.games[0] else 0), q.games))
