import torch

from couch.agent.one import NB, held_spans


def test_forecast_uses_only_the_received_interval_before_its_endpoint():
    size, start, tick = (8, 12), 3, 7
    pad = torch.zeros(*size, NB + 1, dtype=torch.uint8)
    data = {"pad": pad, "e": torch.ones(*size, 2), "lid": torch.zeros(size, dtype=torch.long)}
    for key in ("ok", "lit", "cut", "first", "fresh"):
        data[key] = torch.full(size, key in ("ok", "lit"), dtype=torch.bool)
    data["fresh"][:, start] = True
    pad[0, tick, -1] = 1
    data["fresh"][1, tick] = True
    data["ok"][2, tick] = False
    data["cut"][3, tick] = True
    pad[4, tick, -1] = 255
    data["first"][5, tick] = True
    data["lid"][6, tick:] = 1
    data["e"][7, start - 1] = 0
    spans = held_spans(data, start, 15)
    assert spans[:, 0].tolist() == [4, 8, 4, 4, 4, 3, 3, 0]
    assert spans[1, tick - start] == size[1] - tick - 1
    assert not spans[0, 1:].any()
    assert held_spans(data, start, 2)[0, 0] == 2
