"""Allow long-running CLI sessions while their event stream is active."""

import time
from contextlib import contextmanager
from threading import Event, Thread

IDLE_SECONDS = 2 * 60 * 60


@contextmanager
def watch_stream(proc, idle_seconds):
    done = Event()
    expired = Event()
    deadline = time.monotonic() + idle_seconds

    def watch():
        while not done.wait(max(0, deadline - time.monotonic())):
            if time.monotonic() >= deadline:
                if proc.poll() is None:
                    expired.set()
                    proc.kill()
                return

    def lines():
        nonlocal deadline
        for line in proc.stdout:
            deadline = time.monotonic() + idle_seconds
            yield line

    worker = Thread(target=watch, daemon=True)
    worker.start()
    try:
        yield lines()
    finally:
        done.set()
        worker.join()
        if proc.poll() is None:
            proc.kill()
        if expired.is_set():
            raise RuntimeError(f"CLI stream idle for {idle_seconds} seconds")
