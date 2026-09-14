import numpy as np

from couch.runtime.teacher_loop import coherence
from couch.teacher.guards import target


def test_pointing_gate_rejects_template_dominated_by_background():
    features = np.zeros((8, 128), np.float32)
    features[:, 0], features[0, 0] = 1, 100
    features[1:4, :2] = [0, 1]
    box = [0, 0, 500, 1000]
    template = target(dict(box_2d=box), features, 0, 2, 4)["tgt_feat"]
    assert template[0] > 30 * template[1]
    result = coherence(features, box, 2, 4)
    assert result["n_in"] == 4 and result["cos_out"] > 0.99 and not result["passed"]


def test_pointing_gate_and_tracker_exclude_upper_box_edge():
    features = np.eye(2, 128, dtype=np.float32).repeat(4, axis=0)
    box = [0, 0, 250, 1000]
    assert not target(dict(box_2d=box), features, 0, 2, 4)["valid"]
    assert coherence(features, box, 2, 4) == dict(n_in=0, cos_in=0.0, cos_out=0.0, passed=False)
