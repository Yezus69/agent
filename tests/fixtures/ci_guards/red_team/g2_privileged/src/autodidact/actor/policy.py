from sm64rl.env.telemetry import parse_telem_v1


def act(payload: bytes) -> object:
    return parse_telem_v1(payload)
