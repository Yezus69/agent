import numpy as np

from couch.teacher.guards import SUCCESS

COUNTER, NODE, PLACE, STATE, MENU, TEACHER = range(6)
assert SUCCESS == "counter node_reached place_transition state_change menu_cleared teacher_verify".split()


def pre_region(hist, exclude):
    out = []
    for n in reversed(hist):
        if n >= 0 and n != exclude and n not in out:
            out.append(int(n))
    a = np.full(32, -1, np.int32)
    a[: min(len(out), 32)] = out[:32]
    return a


class Necessary:
    def __init__(self, cfg, hz, hud, tracker):
        L, pt = cfg["ledger"], cfg["ledger"]["place_transition"]
        self.hud, self.tracker = hud, tracker
        self.area_min, self.look, self.min_hops = (
            pt["target_area_min"],
            pt["lookback_s"] * hz,
            pt["min_hops_from_start"],
        )
        self.node_ticks, self.node_min_hops = L["node_reached_ticks"], L["node_reached_min_hops_at_start"]
        self.state_ticks, self.menu_ticks = L["state_change_ticks"], L["menu_cleared_ticks"]
        self.ctrl_clear = cfg["runtime"]["controllability"]["clear_thresh"]
        self.start(None, 0, -1, -1)

    def start(self, success, t, node, hops_at_start):
        self.s, self.t0, self.node0, self.hops0 = success, t, node, hops_at_start
        self.n_at = self.n_changed = self.n_ctrl = 0
        self.new = self.edge = False
        self.prev_nc = None

    def __call__(self, t, cur, new_node, nocontrol, ctrl, hops):
        self.new |= bool(new_node)
        s = self.s
        if s is None:
            return False
        st = s["type"]
        if st == COUNTER:
            return s.get("elem") is not None and self.hud.deltas(int(s["elem"]), self.t0, t) >= int(s["k"] or 0)
        if st == NODE:
            self.n_at = self.n_at + 1 if cur >= 0 and hops(cur, int(s["node"])) == 0 else 0
            return self.hops0 >= self.node_min_hops and self.n_at >= self.node_ticks
        if st == PLACE:
            far = cur >= 0 and self.node0 >= 0 and hops(self.node0, cur) >= self.min_hops
            return self.tracker.area_hist[0, -self.look :].max() >= self.area_min and (self.new or far)
        if st == STATE:
            self.n_changed = self.n_changed + 1 if self.tracker.changed[0] else 0
            return self.n_changed >= self.state_ticks
        if st == MENU:
            if nocontrol:
                self.edge = False
            elif self.prev_nc == 1:
                self.edge, self.n_ctrl = True, 0
            self.prev_nc = int(nocontrol)
            self.n_ctrl = self.n_ctrl + 1 if self.edge and ctrl > self.ctrl_clear else 0
            return self.edge and self.n_ctrl >= self.menu_ticks
        return False
