"""Compute the exact XXH64 digest used for native environment seeds."""

from __future__ import annotations

import struct


_MASK64 = (1 << 64) - 1
_XXH64_PRIME1 = 11_400_714_785_074_694_791
_XXH64_PRIME2 = 14_029_467_366_897_019_727
_XXH64_PRIME3 = 1_609_587_929_392_839_161
_XXH64_PRIME4 = 9_650_029_242_287_828_579
_XXH64_PRIME5 = 2_870_177_450_012_600_261


def _rotl64(value: int, count: int) -> int:
    return ((value << count) | (value >> (64 - count))) & _MASK64


def _xxh64_round(accumulator: int, lane: int) -> int:
    accumulator = (accumulator + lane * _XXH64_PRIME2) & _MASK64
    accumulator = _rotl64(accumulator, 31)
    return (accumulator * _XXH64_PRIME1) & _MASK64


def _xxh64_merge(accumulator: int, lane: int) -> int:
    accumulator ^= _xxh64_round(0, lane)
    return (accumulator * _XXH64_PRIME1 + _XXH64_PRIME4) & _MASK64


def xxhash64(payload: bytes, *, seed: int = 0) -> int:
    """Return the reference XXH64 digest for explicit bytes."""

    if not isinstance(payload, bytes):
        raise TypeError("xxhash64 payload must be bytes")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("xxhash64 seed must be an int")
    if not 0 <= seed <= _MASK64:
        raise ValueError("xxhash64 seed must be in [0, 2**64 - 1]")

    length = len(payload)
    offset = 0
    if length >= 32:
        v1 = (seed + _XXH64_PRIME1 + _XXH64_PRIME2) & _MASK64
        v2 = (seed + _XXH64_PRIME2) & _MASK64
        v3 = seed
        v4 = (seed - _XXH64_PRIME1) & _MASK64
        limit = length - 32
        while offset <= limit:
            v1 = _xxh64_round(v1, struct.unpack_from("<Q", payload, offset)[0])
            offset += 8
            v2 = _xxh64_round(v2, struct.unpack_from("<Q", payload, offset)[0])
            offset += 8
            v3 = _xxh64_round(v3, struct.unpack_from("<Q", payload, offset)[0])
            offset += 8
            v4 = _xxh64_round(v4, struct.unpack_from("<Q", payload, offset)[0])
            offset += 8
        digest = (
            _rotl64(v1, 1)
            + _rotl64(v2, 7)
            + _rotl64(v3, 12)
            + _rotl64(v4, 18)
        ) & _MASK64
        digest = _xxh64_merge(digest, v1)
        digest = _xxh64_merge(digest, v2)
        digest = _xxh64_merge(digest, v3)
        digest = _xxh64_merge(digest, v4)
    else:
        digest = (seed + _XXH64_PRIME5) & _MASK64

    digest = (digest + length) & _MASK64
    while offset + 8 <= length:
        lane = struct.unpack_from("<Q", payload, offset)[0]
        lane = _xxh64_round(0, lane)
        digest ^= lane
        digest = (
            _rotl64(digest, 27) * _XXH64_PRIME1 + _XXH64_PRIME4
        ) & _MASK64
        offset += 8
    if offset + 4 <= length:
        lane32 = struct.unpack_from("<I", payload, offset)[0]
        digest ^= (lane32 * _XXH64_PRIME1) & _MASK64
        digest = (
            _rotl64(digest, 23) * _XXH64_PRIME2 + _XXH64_PRIME3
        ) & _MASK64
        offset += 4
    while offset < length:
        digest ^= (payload[offset] * _XXH64_PRIME5) & _MASK64
        digest = (_rotl64(digest, 11) * _XXH64_PRIME1) & _MASK64
        offset += 1

    digest ^= digest >> 33
    digest = (digest * _XXH64_PRIME2) & _MASK64
    digest ^= digest >> 29
    digest = (digest * _XXH64_PRIME3) & _MASK64
    digest ^= digest >> 32
    return digest & _MASK64


__all__ = ["xxhash64"]
