import pytest

from scripts.prerequisites import approval


def test_prerequisite_approval():
    assert not any(approval({}).values())
    side = dict(anchor_started=False, anchor_measured=False, anchor_n=0)
    side.update(anchor_kl=None, anchor_baseline_kl=None, anchor_rise=None)
    assert approval(side) == dict(bootstrap_approval=True, measured_approval=False)
    assert not any(approval(dict(side, anchor_started=True)).values())
    side.update(anchor_started=True, anchor_measured=True, anchor_n=256, anchor_ok=True)
    side.update(anchor_kl=0.101, anchor_baseline_kl=0.1, anchor_rise=0.001)
    assert approval(side) == dict(bootstrap_approval=False, measured_approval=True)
    assert not any(approval(dict(side, anchor_ok=False)).values())
    del side["anchor_started"]
    assert not any(approval(side).values())


@pytest.mark.parametrize("field", ["anchor_n", "anchor_kl", "anchor_baseline_kl", "anchor_rise", "anchor_ok"])
@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), "bad", [], {}])
def test_prerequisite_approval_rejects_malformed(field, value):
    side = dict(anchor_started=True, anchor_measured=True, anchor_n=256, anchor_ok=True)
    side.update(anchor_kl=0.101, anchor_baseline_kl=0.1, anchor_rise=0.001)
    side.pop(field)
    assert not any(approval(side).values())
    side[field] = value
    assert not any(approval(side).values())
