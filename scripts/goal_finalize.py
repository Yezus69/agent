import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.goals import Selector
from goal_replay import atomic

p = argparse.ArgumentParser()
p.add_argument('source', type=Path)
p.add_argument('destination', type=Path)
a = p.parse_args()
s = torch.load(a.source, map_location='cpu', weights_only=False)
g = Selector(learn=True)
g.restore(s['goal_control']['selector'])
while g.update(force=True):
    pass
s['goal_control']['selector'] = g.state()
a.destination.parent.mkdir(parents=True, exist_ok=True)
atomic(a.destination, s)
print({'rows': len(g.rows), 'fitted': g.seen, 'pending': len(g.pending)})
