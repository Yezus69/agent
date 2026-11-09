import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import precursor_jump as J


def test_a_sudden_rise_of_the_sense_inside_one_life_is_an_event_and_a_slow_rise_or_one_across_lives_is_not():
    tk = np.arange(10000)
    phi = np.full(10000, 0.05)
    phi[4000:] = 0.6
    lid = np.zeros(10000, int)
    assert J.events(phi, tk, lid, span=600, smooth=1) == [4000]
    slow = np.clip(0.05 + np.arange(10000) / 10000.0, 0, 1)
    assert J.events(slow, tk, lid, span=600, smooth=1) == []
    lid2 = np.where(tk >= 4000, 1, 0)
    assert J.events(phi, tk, lid2, span=600, smooth=1) == []
    phi2 = phi.copy()
    phi2[6000:7000] = 0.05
    assert J.events(phi2, tk, lid, span=600, smooth=1, gap=5000) == [4000]
    assert J.events(phi2, tk, lid, span=600, smooth=1, gap=1000) == [4000, 7000]
