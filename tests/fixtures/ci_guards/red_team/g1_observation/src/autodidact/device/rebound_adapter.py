from autodidact.contracts.models import Observation as CanonicalObservation


class FakeObservation:
    def __init__(self, **values: object) -> None:
        self.values = values


CanonicalObservation = FakeObservation


class ReboundAdapter:
    def read(self) -> CanonicalObservation:
        return CanonicalObservation(frame_u8=None, t_game_ms=0)
