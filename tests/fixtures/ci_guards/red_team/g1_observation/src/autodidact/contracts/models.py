from typing import Literal

from pydantic import BaseModel, ConfigDict


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ArrayContractModel(ContractModel):
    pass


class Observation(ArrayContractModel):
    frame_u8: object
    frame_hi_u8: object | None = None
    audio_i16: object | None = None
    t_game_ms: int


EpisodeSource = Literal["actor", "director_seed", "hint_biased", "eval"]


class EpisodeMeta(ContractModel):
    source: EpisodeSource
