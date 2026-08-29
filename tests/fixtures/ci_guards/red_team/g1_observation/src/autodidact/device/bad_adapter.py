from autodidact.contracts.models import Observation


class BadAdapter:
    def read(self) -> Observation:
        return Observation(frame_u8=None, t_game_ms=0, mario_x=12.0)


class LocalMappingDevice:
    def read(self) -> Observation:
        payload = {
            "frame_u8": None,
            "t_game_ms": 0,
            "mario_x": 12.0,
        }
        return payload


class FallingThroughAdapter:
    def read(self) -> Observation:
        if self.ready:
            return Observation(frame_u8=None, t_game_ms=0)
