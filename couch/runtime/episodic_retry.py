from couch.memory.replay import LEDGER_KIND


class EpisodicRetry:
    def __init__(self, cfg, hz, start_t):
        self.lost_ticks = max(0, round(cfg.get("retry_after_lost_s", 0) * hz))
        self.interval_ticks = max(0, round(cfg.get("retry_min_interval_s", 300) * hz))
        self.n = 0
        self.reset(start_t)

    def reset(self, t):
        self.epoch = self.visible_t = self.progress_t = int(t)

    def step(self, t, visible, rows):
        if not self.lost_ticks or t < self.epoch:
            return False
        for row in rows[self.n :]:
            kind = LEDGER_KIND[row["kind"]]
            if row["t"] < self.epoch or row["t"] > t:
                continue
            if kind == "reset":
                self.reset(row["t"])
            elif kind in ("crossing", "root_event") or (
                kind == "completion" and not row.get("soft") and row.get("success") != 1
            ):
                self.progress_t = max(self.progress_t, row["t"])
        self.n = len(rows)
        if visible:
            self.visible_t = t
        return t - self.visible_t >= self.lost_ticks and t - max(self.epoch, self.progress_t) >= self.interval_ticks
