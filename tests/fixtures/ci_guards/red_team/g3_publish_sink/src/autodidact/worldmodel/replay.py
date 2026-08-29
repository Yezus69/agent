"""Replay persistence hidden behind a non-file sink verb."""


class ReplayPublisher:
    def flush(self, payload: bytes) -> None:
        self.backend.publish(payload)
