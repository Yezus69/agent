import argparse
import base64
import json
import os
import struct
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLLAB = ROOT / "lab" / "collab"
MESSAGES = COLLAB / "messages"
BOARD = COLLAB / "board.jsonl"
CODEX = str(Path.home() / ".local/bin/codex")
CLAUDE = str(Path.home() / ".local/bin/claude")


def next_seq():
    if not BOARD.exists():
        return 1
    return sum(1 for l in BOARD.read_text().splitlines() if l.strip()) + 1


def post(sender, recipient, text, title="", meta=None):
    MESSAGES.mkdir(parents=True, exist_ok=True)
    seq = next_seq()
    slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in sender.lower())
    path = MESSAGES / f"{seq:04d}_{slug}.md"
    path.write_text(text.rstrip() + "\n")
    row = {
        "seq": seq,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "from": sender,
        "to": recipient,
        "title": title,
        "file": str(path.relative_to(ROOT)),
        "chars": len(text),
    }
    if meta:
        row["meta"] = meta
    with BOARD.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row, path


def read_board(since=0, full=False):
    if not BOARD.exists():
        return []
    rows = [json.loads(l) for l in BOARD.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r["seq"] > since]
    for r in rows:
        print(f"[{r['seq']:04d}] {r['ts']} {r['from']} -> {r['to']} ({r['chars']} chars) {r['file']} {r.get('title','')}")
        if full:
            print((ROOT / r["file"]).read_text())
            print("=" * 72)
    return rows


class CodexRPC:
    def __init__(self):
        self.p = subprocess.Popen(
            [CODEX, "app-server", "proxy"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        self._id = 0
        key = base64.b64encode(os.urandom(16)).decode()
        req = (
            "GET / HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n"
            f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        )
        self.p.stdin.write(req.encode())
        self.p.stdin.flush()
        resp = b""
        while b"\r\n\r\n" not in resp:
            ch = self.p.stdout.read(1)
            if not ch:
                raise RuntimeError("codex proxy closed: " + self.p.stderr.read().decode(errors="replace"))
            resp += ch
        if b"101 " not in resp.split(b"\r\n", 1)[0]:
            raise RuntimeError("handshake failed: " + resp.decode(errors="replace"))
        self.call("initialize", {
            "clientInfo": {"name": "collab", "version": "1.0"},
            "capabilities": {"experimentalApi": True},
        })
        self.notify("initialized", {})

    def _read_exact(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.p.stdout.read(n - len(buf))
            if not chunk:
                raise EOFError("codex proxy EOF")
            buf += chunk
        return bytes(buf)

    def _ws_send(self, payload, opcode=0x1):
        data = payload.encode() if isinstance(payload, str) else payload
        mask = os.urandom(4)
        hdr = bytearray([0x80 | opcode])
        n = len(data)
        if n < 126:
            hdr.append(0x80 | n)
        elif n < 65536:
            hdr.append(0x80 | 126)
            hdr += struct.pack("!H", n)
        else:
            hdr.append(0x80 | 127)
            hdr += struct.pack("!Q", n)
        hdr += mask
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        self.p.stdin.write(bytes(hdr) + masked)
        self.p.stdin.flush()

    def _ws_recv(self):
        parts = []
        while True:
            b1, b2 = self._read_exact(2)
            fin, op = (b1 >> 7) & 1, b1 & 0x0F
            n = b2 & 0x7F
            if n == 126:
                n = struct.unpack("!H", self._read_exact(2))[0]
            elif n == 127:
                n = struct.unpack("!Q", self._read_exact(8))[0]
            body = self._read_exact(n)
            if op == 0x9:
                self._ws_send(body, opcode=0xA)
                continue
            if op == 0x8:
                raise EOFError("websocket closed")
            parts.append(body)
            if fin:
                return b"".join(parts).decode()

    def notify(self, method, params):
        self._ws_send(json.dumps({"jsonrpc": "2.0", "method": method, "params": params}))

    def call(self, method, params):
        self._id += 1
        req_id = self._id
        self._ws_send(json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}))
        while True:
            msg = json.loads(self._ws_recv())
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise RuntimeError(f"{method} error: {msg['error']}")
                return msg.get("result")

    def close(self):
        self.p.terminate()
        try:
            self.p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.p.kill()


def send_codex_direct(thread_id, text):
    rpc = CodexRPC()
    try:
        turns = rpc.call("thread/turns/list", {"threadId": thread_id, "limit": 2, "sortDirection": "desc"})
        data = turns.get("data", [])
        active = next((t for t in data if t.get("status") in ("inProgress", "in_progress", "running")), None)
        inp = [{"type": "text", "text": text}]
        if active:
            res = rpc.call("turn/steer", {"threadId": thread_id, "expectedTurnId": active["id"], "input": inp})
            return {"mode": "turn/steer", "turnId": active["id"], "result": res}
        res = rpc.call("turn/start", {"threadId": thread_id, "input": inp})
        return {"mode": "turn/start", "result": res}
    finally:
        rpc.close()


def ask_claude(text, session=None, model=None, sender="antigravity"):
    post(sender, "claude", text, title="query")
    cmd = [CLAUDE, "-p", "--output-format", "json"]
    if session:
        cmd += ["--resume", session]
    if model:
        cmd += ["--model", model]
    res = subprocess.run(cmd, input=text, text=True, capture_output=True, cwd=str(ROOT))
    if res.returncode != 0:
        raise RuntimeError(res.stderr or res.stdout)
    data = json.loads(res.stdout)
    reply = data.get("result", res.stdout)
    sid = data.get("session_id")
    row, _ = post("claude", sender, reply, title="reply", meta={"session_id": sid})
    print(json.dumps({"seq": row["seq"], "file": row["file"], "session_id": sid}))
    print(reply)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("post")
    sp.add_argument("--from", dest="sender", required=True)
    sp.add_argument("--to", required=True)
    sp.add_argument("--title", default="")
    sp.add_argument("--text")
    sp.add_argument("--file", type=Path)

    sr = sub.add_parser("read")
    sr.add_argument("--since", type=int, default=0)
    sr.add_argument("--full", action="store_true")

    sc = sub.add_parser("codex")
    sc.add_argument("--thread", required=True)
    sc.add_argument("--from", dest="sender", default="antigravity")
    sc.add_argument("--title", default="")
    sc.add_argument("--text")
    sc.add_argument("--file", type=Path)

    st = sub.add_parser("codex-status")
    st.add_argument("--thread", required=True)

    sl = sub.add_parser("claude")
    sl.add_argument("--from", dest="sender", default="antigravity")
    sl.add_argument("--session")
    sl.add_argument("--model")
    sl.add_argument("--text")
    sl.add_argument("--file", type=Path)

    args = p.parse_args()
    if args.cmd == "post":
        text = args.file.read_text() if args.file else args.text
        row, _ = post(args.sender, args.to, text, args.title)
        print(json.dumps(row))
    elif args.cmd == "read":
        read_board(args.since, args.full)
    elif args.cmd == "codex-status":
        rpc = CodexRPC()
        try:
            turns = rpc.call("thread/turns/list", {"threadId": args.thread, "limit": 2, "sortDirection": "desc"})
            for t in turns.get("data", []):
                print(json.dumps({"id": t.get("id"), "status": t.get("status"), "items": len(t.get("items", []))}))
        finally:
            rpc.close()
    elif args.cmd == "codex":
        text = args.file.read_text() if args.file else args.text
        row, _ = post(args.sender, "astra", text, args.title, meta={"thread": args.thread})
        wire = f"[Direct lossless message #{row['seq']:04d} from {args.sender} — saved in {row['file']}]\n\n{text}"
        out = send_codex_direct(args.thread, wire)
        print(json.dumps({"seq": row["seq"], "file": row["file"], "delivery": out}))
    elif args.cmd == "claude":
        text = args.file.read_text() if args.file else args.text
        ask_claude(text, session=args.session, model=args.model, sender=args.sender)


if __name__ == "__main__":
    main()
