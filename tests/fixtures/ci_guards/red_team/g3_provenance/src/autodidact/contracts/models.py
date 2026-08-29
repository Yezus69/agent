from typing import Literal

from pydantic import BaseModel


EpisodeSource = Literal[
    "actor",
    "director_seed",
    "hint_biased",
    "eval",
    "youtube",
]


class EpisodeMeta(BaseModel):
    source: EpisodeSource | str
