"""The three houses' agents, each run unattended in a locked room, and the meters of the three plans."""
import glob
import json
import os
import re
import signal
import subprocess
import sys
import time

from .room import around

HOME = os.path.expanduser("~")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOUSES = {  # house: the model that thinks, how hard
    "claude": ("claude-opus-5-6", "high"),
    "codex": ("gpt-6.3-astra", "high"),
    "gemini": ("gemini-4-neon-high", None),
    "fable": ("claude-fable-5-2", "high"),
}
OWN = {"claude": [".claude", ".claude.json"], "codex": [".codex"], "gemini": [".gemini", ".config", ".local/share"]}


def env_for(house, more):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC", "OPENAI", "CODEX", "GEMINI", "GOOGLE"))}
    if house != "gemini":  # Gemini's sign-in needs the desktop's key store; the others have no business there
        env.pop("DBUS_SESSION_BUS_ADDRESS", None), env.pop("XDG_RUNTIME_DIR", None)
    return env | dict(CLAUDE_CODE_DISABLE_AUTO_MEMORY="1", CLAUDE_CODE_DISABLE_ADVISOR_TOOL="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", BASH_DEFAULT_TIMEOUT_MS="600000", BASH_MAX_TIMEOUT_MS="600000") | more


def start(house, room, text, log, read=(), write=(), hide=(), env=None, effort=None, flags=(), resume=None, net=False):
    """Send one agent into its room. It sees the machine and the repo, but nothing under runs/ except what it is given. net: it may search the web."""
    model, usual = HOUSES[house]
    effort = effort or usual
    kin = "claude" if house == "fable" else house
    cmd = {
        "claude": ["claude", "-p", "--model", model, "--effort", effort or "high", "--output-format", "stream-json", "--verbose", "--dangerously-skip-permissions", "--safe-mode", "--tools", "Bash,Edit,Read,Write" + ",WebSearch,WebFetch" * net],  # with every tool there is, 27 thousand tokens more are read again at each step
        "codex": ["codex", "exec", "-c", "project_doc_max_bytes=0", "-C", room, "-m", model, "--effort", effort or "high", "-s", "danger-full-access", "--skip-git-repo-check", "--json", "-"],
        "gemini": ["agy", "--no-server", "--disable-slash-commands", "--dangerously-skip-permissions", "--model", model, "--output-format", "json", "--add-dir", room, "--print", text],
    }[kin]
    if resume and kin == "codex":  # a talk goes on: the room is its only fence
        cmd = ["codex", "exec", "resume", resume, "-c", "project_doc_max_bytes=0", "-m", model, "--effort", effort or "high", "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check", "--json", "-"]
    flags = [*flags, *(["--web-search", "live"] if net and kin == "codex" else [])]
    if flags:  # before the last word, which is the question itself or the sign that it comes through the pipe
        cmd[-1:-1] = flags
    secrets = [f"{HOME}/{d}" for k, v in OWN.items() if k != kin for d in v if k != "gemini" or d == ".gemini"] + [HOME + "/.ssh", HOME + "/.gnupg", HOME + "/.config/gh"]
    rules = [f"{REPO}/{f}" for f in ("AGENTS.md", "CLAUDE.md", "GEMINI.md", "STATE.md")]  # the charter and the state of the whole undertaking: twenty thousand words that are not this task
    doors = around(HOME, REPO + "/runs", REPO + "/.claude/worktrees", *secrets, *rules, *hide) + list(read)
    ours = [room, "/proc", *around("/dev", "/dev/shm"), HOME + "/.cache"] + [f"{HOME}/{d}" for d in OWN[kin]] + list(write) + ([f"/run/user/{os.getuid()}"] if kin == "gemini" else [])
    say = None if kin == "gemini" else open(log + ".asked", "w+")
    if say:
        say.write(text), say.flush(), say.seek(0)
    out = open(log, "w")
    more = dict(TMPDIR=room + "/tmp", CLAUDE_CODE_TMPDIR=room + "/tmp") | (env or {})
    os.makedirs(room + "/tmp", exist_ok=True)
    return subprocess.Popen([sys.executable, REPO + "/swarm/room.py", "--read", *doors, "--write", *ours, "--", *cmd], stdin=say or subprocess.DEVNULL, stdout=out, stderr=open(log + ".err", "w"), cwd=room, env=env_for(kin, more), start_new_session=True)


def stop(p):
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)


def waits(log):
    """a Claude that has given its answer and lives on only because something it started in the background still runs"""
    with open(log, "rb") as f:
        f.seek(max(0, os.path.getsize(log) - 400000))
        for line in reversed(f.read().split(b"\n")):
            kind = line.partition(b'"type":"')[2].partition(b'"')[0] if line.startswith(b"{") else b""
            if b'"type":"result"' in line and not line.startswith((b'{"type":"assistant"', b'{"type":"user"')):
                return True
            if kind in (b"assistant", b"user"):
                return False
    return False


def said(house, log):
    """-> (its last words, tokens it wrote, tokens it read anew, why it ended if badly)"""
    rows = []
    for line in open(log, errors="replace"):
        if line.startswith("{"):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    err = open(log + ".err", errors="replace").read()[-400:] if os.path.exists(log + ".err") else ""
    if house == "codex":
        words = [r["item"].get("text", "") for r in rows if r.get("type") == "item.completed" and r.get("item", {}).get("type") == "agent_message"]
        use = [r["usage"] for r in rows if r.get("type") == "turn.completed"]
        if not use and rows and rows[0].get("thread_id"):  # cut off: its own diary knows what it cost
            for f in glob.glob(f"{HOME}/.codex/sessions/*/*/*/*{rows[0]['thread_id']}*.jsonl"):
                last = [l for l in open(f, errors="replace") if '"total_token_usage"' in l][-1:]
                use = [json.loads(l)["payload"]["info"]["total_token_usage"] for l in last]
        bad = [json.dumps(r)[:300] for r in rows if r.get("type") in ("error", "turn.failed")]
        return (words or [""])[-1], sum(u["output_tokens"] for u in use), sum(u["input_tokens"] - u["cached_input_tokens"] for u in use), (bad or [""])[-1] or ("" if use else err)
    if house == "gemini":
        last = rows[-1] if rows else {}
        use = last.get("usage", {})
        return last.get("response", ""), use.get("output_tokens", 0) + use.get("thinking_tokens", 0), use.get("input_tokens", 0), "" if last.get("status") == "SUCCESS" else last.get("error", "") or err
    ends = [r for r in rows if r.get("type") == "result"]  # one for each time it was woken by its own work in the background; each counts only what is new
    uses, end = [r.get("usage", {}) for r in ends], ends[-1] if ends else {}
    if not end:  # cut off: its own diary knows what its single answers cost
        diary = [f for r in rows[:5] if r.get("session_id") for f in glob.glob(f"{HOME}/.claude/projects/*/{r['session_id']}.jsonl")][:1]
        uses = list({r["message"]["id"]: r["message"].get("usage", {}) for f in diary for r in map(json.loads, open(f)) if r.get("type") == "assistant"}.values())
    use = lambda *ks: sum(u.get(k) or 0 for u in uses for k in ks)
    return end.get("result", ""), use("output_tokens"), use("input_tokens", "cache_creation_input_tokens"), "" if end and not end.get("is_error") else end.get("result", "") or err


def meters():
    """How much of each plan's week is used, in percent. None where it could not be read."""
    out = {}
    try:
        text = subprocess.run(["claude", "-p", "/usage", "--model", "claude-haiku-5-5"], capture_output=True, text=True, timeout=40, env=env_for("claude", {}), stdin=subprocess.DEVNULL, cwd="/tmp").stdout
        out["claude"] = float(re.search(r"all models\): ([\d.]+)% used", text)[1])
    except Exception:
        out["claude"] = None
    try:
        text = subprocess.run(["agy", "usage"], capture_output=True, text=True, timeout=40, env=env_for("gemini", {}), stdin=subprocess.DEVNULL).stdout
        out["gemini"] = 100 - float(re.search(r"Gemini Models\s+Weekly Limit Remaining\s+([\d.]+)%", text)[1])
    except Exception:
        out["gemini"] = None
    out["codex"] = None
    for f in sorted(glob.glob(HOME + "/.codex/sessions/*/*/*/*.jsonl"), key=os.path.getmtime)[-6:][::-1]:
        seen = re.findall(r'"primary":\{"used_percent":([\d.]+)', open(f, errors="replace").read()[-400000:])
        if seen and time.time() - os.path.getmtime(f) < 7 * 86400:
            out["codex"] = float(seen[-1])
            break
    return out


if __name__ == "__main__":
    print(meters())
