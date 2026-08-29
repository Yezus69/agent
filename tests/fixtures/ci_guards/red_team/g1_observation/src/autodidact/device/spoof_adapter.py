from rogue.contracts import Observation


class SpoofAdapter:
    def read(self) -> Observation:
        return Observation(frame_u8=None, t_game_ms=0)
