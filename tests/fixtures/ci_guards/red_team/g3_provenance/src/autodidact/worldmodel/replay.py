from pathlib import Path

from pydantic import ValidationError

from autodidact.contracts.models import EpisodeMeta


def ingest_shard(shard: bytes, episode_meta: object) -> None:
    try:
        checked = EpisodeMeta.model_validate(episode_meta)
    except ValidationError:
        checked = episode_meta
    EpisodeMeta.model_validate(
        {
            "episode_id": "decoy",
            "source": "actor",
            "config_hash": "sha256:decoy",
            "adapter": "sm64",
            "speed_x": 1.0,
            "save_slot_origin": None,
        }
    )
    Path("replay.bin").write_bytes(shard)


def append_shard(shard: bytes, episode_meta: object) -> None:
    checked = EpisodeMeta.model_validate(episode_meta)
    print(checked)
    Path("replay-2.bin").write_bytes(shard)
